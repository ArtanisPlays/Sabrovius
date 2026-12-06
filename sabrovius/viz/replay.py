"""Record Sabrovius matches and export self-contained interactive HTML5 Canvas replays."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import jax
import jax.numpy as jnp
import numpy as np

from sabrovius.env.core import (
    ACTION_DIMS,
    OBS_DIM,
    SabroviusEnv,
)
from sabrovius.train.network import (
    ActorCriticRNN,
    ScannedRNN,
    sample_actions_and_log_prob,
)


def _frame_from_state(state) -> Dict[str, Any]:
    """Convert an EnvState to a JSON-serializable replay frame dict."""
    s = jax.device_get(state)
    return {
        "step": int(s.step),
        "pos": np.round(np.asarray(s.pos), 3).tolist(),
        "theta": np.round(np.asarray(s.theta), 3).tolist(),
        "hp": np.round(np.asarray(s.hp), 1).tolist(),
        "alive": [bool(x) for x in np.asarray(s.alive)],
        "team": [int(x) for x in np.asarray(s.team)],
        "ammo": [int(x) for x in np.asarray(s.ammo)],
        "reloading": [bool(x > 0) for x in np.asarray(s.reload_timer)],
        "stance": [int(x) for x in np.asarray(s.stance)],
        "plant_prog": [int(x) for x in np.asarray(s.plant_progress)],
        "defuse_prog": [int(x) for x in np.asarray(s.defuse_progress)],
        "shot_fired": [bool(x) for x in np.asarray(s.shot_fired)],
        "shot_end": np.round(np.asarray(s.shot_end), 3).tolist(),
        "shot_hit": [bool(x) for x in np.asarray(s.shot_hit)],
        "footstep": [bool(x) for x in np.asarray(s.footstep_emitted)],
        "spike_state": int(s.spike_state),
        "spike_pos": np.round(np.asarray(s.spike_pos), 3).tolist(),
        "spike_carrier": int(s.spike_carrier),
        "spike_timer": int(s.spike_timer),
        "spike_audio_active": bool(s.spike_audio_active),
        "spike_audio_pos": np.round(np.asarray(s.spike_audio_pos), 3).tolist(),
        "winner": int(s.winner),
        "kills": [int(x) for x in np.asarray(s.kills)],
    }


def record_episode(
    env: SabroviusEnv,
    params: Optional[Any] = None,
    hidden_dim: int = 192,
    seed: int = 0,
    deterministic: bool = False,
) -> Dict[str, Any]:
    """Roll out a single episode (trained policy or random) and return replay payload."""
    rng = jax.random.PRNGKey(seed)
    rng, k_reset = jax.random.split(rng)
    obs, state = env.reset(k_reset)

    network = ActorCriticRNN(action_dims=ACTION_DIMS, hidden_dim=hidden_dim)
    hstate = ScannedRNN.initialize_carry(env.num_agents, hidden_dim)

    @jax.jit
    def policy_step(p, h, o, k):
        obs_in = o[None, :, :]  # (1, N, OBS_DIM)
        done_in = jnp.zeros((1, env.num_agents), dtype=jnp.bool_)
        h_next, logits, _ = network.apply(p, h, (obs_in, done_in))
        logits = jax.tree_util.tree_map(lambda x: x[0], logits)
        act, _ = sample_actions_and_log_prob(k, logits, deterministic=deterministic)
        return h_next, act

    step_fn = jax.jit(env.step_env)

    frames: List[Dict[str, Any]] = [_frame_from_state(state)]
    total_rewards = np.zeros((env.num_agents,), dtype=np.float32)

    for _ in range(env.config.max_steps + env.config.spike_fuse_ticks + 10):
        rng, k_act, k_step = jax.random.split(rng, 3)
        if params is None:
            keys = jax.random.split(k_act, len(ACTION_DIMS))
            actions = jnp.stack(
                [
                    jax.random.randint(k, (env.num_agents,), 0, dim, dtype=jnp.int32)
                    for k, dim in zip(keys, ACTION_DIMS)
                ],
                axis=-1,
            )
        else:
            hstate, actions = policy_step(params, hstate, obs, k_act)

        obs, state, rewards, done, _ = step_fn(k_step, state, actions)
        total_rewards += np.asarray(jax.device_get(rewards))
        frames.append(_frame_from_state(state))
        if bool(jax.device_get(done)):
            break

    return {
        "meta": {
            "map_name": env.map.name,
            "mode": env.config.mode,
            "team_size": env.config.team_size,
            "width": env.map.width,
            "height": env.map.height,
            "grid": np.asarray(jax.device_get(env.map.grid)).tolist(),
            "fov_deg": env.config.fov_deg,
            "vision_range": env.config.vision_range,
            "agent_radius": env.config.agent_radius,
            "footstep_hear_radius": env.config.footstep_hear_radius,
            "plant_ticks": env.config.plant_ticks,
            "defuse_ticks": env.config.defuse_ticks,
            "max_steps": env.config.max_steps,
            "spike_fuse_ticks": env.config.spike_fuse_ticks,
            "total_rewards": np.round(total_rewards, 3).tolist(),
        },
        "frames": frames,
    }


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Sabrovius Tactical Replay</title>
<style>
  :root {
    --bg: #0c1018;
    --panel: #141b28;
    --border: #243045;
    --text: #e6edf7;
    --muted: #8b9bb4;
    --atk: #ff5566;
    --def: #38bdf8;
    --spike: #fbbf24;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 20px;
    background: var(--bg);
    color: var(--text);
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 14px;
  }
  .header {
    width: 100%;
    max-width: 980px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 18px;
  }
  .title { font-weight: 700; font-size: 18px; letter-spacing: 0.5px; }
  .badge {
    font-size: 12px;
    padding: 4px 10px;
    border-radius: 999px;
    background: #1e293b;
    color: var(--muted);
    font-family: ui-monospace, monospace;
  }
  .stage-wrap {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 12px;
    width: 100%;
    max-width: 980px;
  }
  canvas {
    border-radius: 8px;
    background: #0a0e16;
    max-width: 100%;
    height: auto;
  }
  .controls {
    width: 100%;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 12px;
    font-size: 13px;
  }
  button {
    background: #2563eb;
    color: white;
    border: none;
    border-radius: 6px;
    padding: 7px 14px;
    cursor: pointer;
    font-weight: 600;
  }
  button:hover { background: #1d4ed8; }
  button.secondary { background: #1f2937; color: var(--text); border: 1px solid var(--border); }
  input[type="range"] { flex: 1; min-width: 180px; accent-color: #38bdf8; }
  label { display: flex; align-items: center; gap: 6px; color: var(--muted); cursor: pointer; }
  select {
    background: #1f2937;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 8px;
  }
  .hud {
    width: 100%;
    display: flex;
    justify-content: space-between;
    font-family: ui-monospace, monospace;
    font-size: 13px;
    color: var(--muted);
  }
  .atk { color: var(--atk); font-weight: 700; }
  .def { color: var(--def); font-weight: 700; }
  .spk { color: var(--spike); font-weight: 700; }
</style>
</head>
<body>
  <div class="header">
    <div>
      <span class="title">SABROVIUS</span>
      <span class="badge" id="metaBadge"></span>
    </div>
    <div id="statusBadge" class="badge">LIVE</div>
  </div>

  <div class="stage-wrap">
    <div class="hud">
      <div id="hudLeft"></div>
      <div id="hudCenter"></div>
      <div id="hudRight"></div>
    </div>
    <canvas id="canvas"></canvas>
    <div class="controls">
      <button id="playBtn">Pause</button>
      <button id="stepBackBtn" class="secondary">&lt; Step</button>
      <button id="stepFwdBtn" class="secondary">Step &gt;</button>
      <input type="range" id="scrubber" min="0" value="0" />
      <select id="speedSel">
        <option value="0.25">0.25x</option>
        <option value="0.5">0.5x</option>
        <option value="1" selected>1x</option>
        <option value="2">2x</option>
        <option value="4">4x</option>
      </select>
      <label><input type="checkbox" id="toggleFov" checked /> FoV Cones</label>
      <label><input type="checkbox" id="toggleAudio" checked /> Sound Rings</label>
    </div>
  </div>

<script>
const REPLAY = __REPLAY_JSON__;
const meta = REPLAY.meta;
const frames = REPLAY.frames;
const TILE = Math.max(24, Math.min(44, Math.floor(880 / meta.width)));

const canvas = document.getElementById("canvas");
canvas.width = meta.width * TILE;
canvas.height = meta.height * TILE;
const ctx = canvas.getContext("2d");

document.getElementById("metaBadge").textContent =
  `${meta.team_size}v${meta.team_size} | ${meta.map_name} | ${meta.mode} | ${frames.length} ticks`;

const scrubber = document.getElementById("scrubber");
scrubber.max = Math.max(0, frames.length - 1);

let frameIdx = 0;
let playing = true;
let speed = 1.0;
let lastTs = 0;
let accum = 0;

const SPIKE_NAMES = ["INACTIVE", "CARRIED", "DROPPED", "PLANTED", "DEFUSED", "DETONATED"];

function drawFrame(idx) {
  const f = frames[idx];
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // 1. Draw tiles
  for (let y = 0; y < meta.height; y++) {
    for (let x = 0; x < meta.width; x++) {
      const t = meta.grid[y][x];
      if (t === 1) {
        ctx.fillStyle = "#263248";
        ctx.fillRect(x * TILE, y * TILE, TILE, TILE);
        ctx.strokeStyle = "#334462";
        ctx.lineWidth = 1;
        ctx.strokeRect(x * TILE + 0.5, y * TILE + 0.5, TILE - 1, TILE - 1);
      } else {
        ctx.fillStyle = (x + y) % 2 === 0 ? "#0f1522" : "#111827";
        ctx.fillRect(x * TILE, y * TILE, TILE, TILE);
        if (t === 2 || t === 3) {
          ctx.fillStyle = t === 2 ? "rgba(251,191,36,0.18)" : "rgba(245,158,11,0.18)";
          ctx.fillRect(x * TILE, y * TILE, TILE, TILE);
          ctx.strokeStyle = "rgba(251,191,36,0.45)";
          ctx.strokeRect(x * TILE + 1, y * TILE + 1, TILE - 2, TILE - 2);
        }
      }
    }
  }

  // Site labels
  const showFov = document.getElementById("toggleFov").checked;
  const showAudio = document.getElementById("toggleAudio").checked;
  const halfFov = (meta.fov_deg * Math.PI / 180) * 0.5;
  const n = f.pos.length;

  // 2. FoV cones
  if (showFov) {
    for (let i = 0; i < n; i++) {
      if (!f.alive[i]) continue;
      const [px, py] = f.pos[i];
      const th = f.theta[i];
      const r = Math.min(meta.vision_range, 8.5) * TILE;
      ctx.beginPath();
      ctx.moveTo(px * TILE, py * TILE);
      ctx.arc(px * TILE, py * TILE, r, th - halfFov, th + halfFov);
      ctx.closePath();
      ctx.fillStyle = f.team[i] === 0 ? "rgba(255,85,102,0.10)" : "rgba(56,189,248,0.10)";
      ctx.fill();
    }
  }

  // 3. Sound rings (footsteps + gunshots + spike audio)
  if (showAudio) {
    for (let i = 0; i < n; i++) {
      if (!f.alive[i]) continue;
      const [px, py] = f.pos[i];
      if (f.footstep[i]) {
        ctx.beginPath();
        ctx.arc(px * TILE, py * TILE, TILE * 1.15, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(148,163,184,0.45)";
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
      if (f.shot_fired[i]) {
        ctx.beginPath();
        ctx.arc(px * TILE, py * TILE, TILE * 2.2, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(251,191,36,0.55)";
        ctx.lineWidth = 2;
        ctx.stroke();
      }
    }
    if (f.spike_audio_active) {
      const [sx, sy] = f.spike_audio_pos;
      ctx.beginPath();
      ctx.arc(sx * TILE, sy * TILE, TILE * 2.4, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(251,191,36,0.75)";
      ctx.setLineDash([5, 5]);
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  // 4. Spike marker (dropped or planted)
  if (f.spike_state === 2 || f.spike_state === 3) {
    const [sx, sy] = f.spike_pos;
    ctx.save();
    ctx.translate(sx * TILE, sy * TILE);
    ctx.rotate(Math.PI / 4);
    ctx.fillStyle = f.spike_state === 3 ? "#f59e0b" : "#fde047";
    ctx.fillRect(-7, -7, 14, 14);
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(-7, -7, 14, 14);
    ctx.restore();
  }

  // 5. Bullet tracers
  for (let i = 0; i < n; i++) {
    if (!f.shot_fired[i]) continue;
    const [ox, oy] = f.pos[i];
    const [ex, ey] = f.shot_end[i];
    ctx.beginPath();
    ctx.moveTo(ox * TILE, oy * TILE);
    ctx.lineTo(ex * TILE, ey * TILE);
    ctx.strokeStyle = f.shot_hit[i] ? "#fde047" : "rgba(255,255,255,0.75)";
    ctx.lineWidth = f.shot_hit[i] ? 3.2 : 1.8;
    ctx.stroke();
  }

  // 6. Agents
  for (let i = 0; i < n; i++) {
    const [px, py] = f.pos[i];
    const cx = px * TILE, cy = py * TILE;
    const r = meta.agent_radius * TILE;
    const isAtk = f.team[i] === 0;
    const baseCol = isAtk ? "#ff5566" : "#38bdf8";

    if (!f.alive[i]) {
      ctx.strokeStyle = "rgba(148,163,184,0.45)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cx - 5, cy - 5); ctx.lineTo(cx + 5, cy + 5);
      ctx.moveTo(cx + 5, cy - 5); ctx.lineTo(cx - 5, cy + 5);
      ctx.stroke();
      continue;
    }

    // Body
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fillStyle = baseCol;
    ctx.fill();
    ctx.strokeStyle = f.stance[i] === 1 ? "#a7f3d0" : "#ffffff";
    ctx.lineWidth = f.spike_carrier === i ? 3 : 1.5;
    ctx.stroke();

    // Gun barrel / aim direction
    const th = f.theta[i];
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx + Math.cos(th) * (r * 1.65), cy + Math.sin(th) * (r * 1.65));
    ctx.strokeStyle = "#f8fafc";
    ctx.lineWidth = 2.5;
    ctx.stroke();

    // Spike carrier indicator
    if (f.spike_state === 1 && f.spike_carrier === i) {
      ctx.fillStyle = "#fbbf24";
      ctx.beginPath();
      ctx.arc(cx, cy, 4, 0, Math.PI * 2);
      ctx.fill();
    }

    // Plant / defuse progress ring
    const pRatio = f.plant_prog[i] / Math.max(meta.plant_ticks, 1);
    const dRatio = f.defuse_prog[i] / Math.max(meta.defuse_ticks, 1);
    const prog = Math.max(pRatio, dRatio);
    if (prog > 0) {
      ctx.beginPath();
      ctx.arc(cx, cy, r + 5, -Math.PI / 2, -Math.PI / 2 + prog * Math.PI * 2);
      ctx.strokeStyle = pRatio > 0 ? "#fbbf24" : "#34d399";
      ctx.lineWidth = 3;
      ctx.stroke();
    }

    // HP bar above agent
    const bw = Math.max(22, r * 2.2);
    const hpFrac = Math.max(0, f.hp[i] / 100);
    ctx.fillStyle = "rgba(0,0,0,0.65)";
    ctx.fillRect(cx - bw / 2, cy - r - 9, bw, 4);
    ctx.fillStyle = hpFrac > 0.5 ? "#22c55e" : hpFrac > 0.25 ? "#f59e0b" : "#ef4444";
    ctx.fillRect(cx - bw / 2, cy - r - 9, bw * hpFrac, 4);
  }

  // 7. HUD text
  const atkAlive = f.alive.filter((a, i) => a && f.team[i] === 0).length;
  const defAlive = f.alive.filter((a, i) => a && f.team[i] === 1).length;
  const timeLeft = Math.max(0, (meta.max_steps - f.step) / 10).toFixed(1);
  document.getElementById("hudLeft").innerHTML =
    `<span class="atk">ATK Alive: ${atkAlive}/${meta.team_size}</span> &nbsp;|&nbsp; <span class="def">DEF Alive: ${defAlive}/${meta.team_size}</span>`;
  let centerHtml = `Tick ${f.step} (${timeLeft}s)`;
  if (meta.mode === "spike") {
    const sName = SPIKE_NAMES[f.spike_state] || "UNKNOWN";
    const fuse = f.spike_state === 3 ? ` ${(f.spike_timer / 10).toFixed(1)}s` : "";
    centerHtml += ` &nbsp;|&nbsp; <span class="spk">SPIKE: ${sName}${fuse}</span>`;
  }
  document.getElementById("hudCenter").innerHTML = centerHtml;
  const totalKills = f.kills.reduce((a, b) => a + b, 0);
  document.getElementById("hudRight").textContent = `Total Kills: ${totalKills}`;

  const statusBadge = document.getElementById("statusBadge");
  if (f.winner === 0) {
    statusBadge.textContent = "ATK WINS";
    statusBadge.style.color = "#ff5566";
  } else if (f.winner === 1) {
    statusBadge.textContent = "DEF WINS";
    statusBadge.style.color = "#38bdf8";
  } else if (idx === frames.length - 1) {
    statusBadge.textContent = "DRAW / END";
    statusBadge.style.color = "#fbbf24";
  } else {
    statusBadge.textContent = "LIVE";
    statusBadge.style.color = "#8b9bb4";
  }
  scrubber.value = idx;
}

document.getElementById("playBtn").onclick = () => {
  playing = !playing;
  document.getElementById("playBtn").textContent = playing ? "Pause" : "Play";
};
document.getElementById("stepBackBtn").onclick = () => {
  playing = false;
  document.getElementById("playBtn").textContent = "Play";
  frameIdx = Math.max(0, frameIdx - 1);
  drawFrame(frameIdx);
};
document.getElementById("stepFwdBtn").onclick = () => {
  playing = false;
  document.getElementById("playBtn").textContent = "Play";
  frameIdx = Math.min(frames.length - 1, frameIdx + 1);
  drawFrame(frameIdx);
};
scrubber.oninput = (e) => {
  playing = false;
  document.getElementById("playBtn").textContent = "Play";
  frameIdx = parseInt(e.target.value, 10);
  drawFrame(frameIdx);
};
document.getElementById("speedSel").onchange = (e) => {
  speed = parseFloat(e.target.value);
};
document.getElementById("toggleFov").onchange = () => drawFrame(frameIdx);
document.getElementById("toggleAudio").onchange = () => drawFrame(frameIdx);

function loop(ts) {
  if (!lastTs) lastTs = ts;
  const dt = (ts - lastTs) / 1000;
  lastTs = ts;
  if (playing) {
    accum += dt * 10 * speed; // 10 Hz base simulation rate
    if (accum >= 1) {
      const steps = Math.floor(accum);
      accum -= steps;
      frameIdx = (frameIdx + steps) % frames.length;
      drawFrame(frameIdx);
    }
  }
  requestAnimationFrame(loop);
}

drawFrame(0);
requestAnimationFrame(loop);
</script>
</body>
</html>
"""


def export_html_replay(replay_data: Dict[str, Any], out_path: str | Path) -> Path:
    """Write a self-contained interactive HTML5 Canvas replay file."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(replay_data, separators=(",", ":"))
    html = _HTML_TEMPLATE.replace("__REPLAY_JSON__", payload)
    path.write_text(html, encoding="utf-8")
    return path

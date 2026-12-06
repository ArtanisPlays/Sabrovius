# Sabrovius

**Sabrovius** is a pure-JAX 2D tactical shooter Multi-Agent Reinforcement Learning (MARL) environment inspired by Valorant and Counter-Strike, engineered to scale from local smoke tests to multi-core Google Cloud / Colab TPUs via `jax.jit`, `jax.vmap`, `jax.lax.scan`, and `jax.pmap`.

## Roadmap & Curriculum

The observation vector (`225` floats) and factorized Multi-Discrete action space `(3, 3, 5, 4, 2)` are **shape-invariant across 1v1, 2v2, and 5v5**, allowing policy weights to transfer directly from one stage to the next:

1. **Stage 1 — 1v1 Duel (`duel_1v1`)**: Symmetric arena; agents learn movement, corner peeking, Cone FoV aiming, sound reaction, counter-strafing accuracy, and hitscan combat.
2. **Stage 2 — 2v2 Spike (`spike_2v2`)**: Compact asymmetric ATK vs DEF map with Site A; warm-started from Stage 1 weights + historical opponent pool (Fictitious Self-Play) to learn planting, defusing, trading, and retakes.
3. **Stage 3 — 5v5 Tactical (`tactical_5v5`)**: Full 3-lane, 2-site (Site A / Mid / Site B) tactical map; warm-started from Stage 2 weights for team coordination on TPU.

## Core Mechanics

- **Cone FoV Vision:** 33 exact DDA wall + analytical circle raycasts across a 100° forward cone (`distance, wall, ally, enemy, spike`).
- **Directional Hearing:** 8-sector egocentric audio compass detecting footsteps, reloads, gunshots, and spike plant/defuse/beeps with distance attenuation.
- **Stealth & Counter-Strafing:** Toggle between `run` (fast, audible footsteps, wider moving spread) and `walk` (silent, tighter accuracy).
- **Hitscan Combat & Reload:** Magazine capacity, fire-rate cooldown, spread scaling with movement speed, and reload timers.
- **Spike State Machine:** Carrier spawning, drop-on-death, teammate pickup, stationary planting on Site A/B, fuse countdown, and defender defusal.
- **Interactive Replay Viewer:** Exports self-contained HTML5 Canvas replays with FoV cones, sound ripples, bullet tracers, and playback controls.

## Quickstart (Local Smoke Test)

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -e ".[dev]"
pytest

# Fast local 1v1 smoke test + interactive HTML replay
python -m sabrovius.train.run --preset smoke --export-replay
```

Open `runs/smoke_1v1/replay_1v1.html` in any browser to watch the match.

## Running on Google Colab / Cloud TPU

On a TPU runtime (e.g., Colab v2-8 / Cloud TPU v3-8 or v4-8):

```bash
git clone https://github.com/ArtanisPlays/Sabrovius.git
cd Sabrovius
pip install -e ".[tpu]"
python -c "import jax; print(jax.devices())"
```

The trainer automatically detects all TPU cores via `jax.local_devices()` and switches to multi-device `jax.pmap`:

```bash
# Stage 1: 1v1 Duel (20M env steps)
python -m sabrovius.train.run --preset 1v1 --export-replay

# Stage 2: 2v2 Spike (warm-start from Stage 1 + historical opponent pool)
python -m sabrovius.train.run --preset 2v2 \
  --init-checkpoint runs/stage1_1v1/sabrovius_1v1_latest.msgpack \
  --export-replay

# Stage 3: 5v5 Tactical (warm-start from Stage 2)
python -m sabrovius.train.run --preset 5v5 \
  --init-checkpoint runs/stage2_2v2/sabrovius_2v2_latest.msgpack \
  --export-replay
```

## Project Layout

```text
sabrovius/
  env/
    maps.py       # ASCII tactical maps (duel_1v1, spike_2v2, tactical_5v5)
    raycast.py    # Pure-JAX DDA raycasting, ray-circle hits, wall sliding
    core.py       # Pure-JAX SabroviusEnv (vision, hearing, combat, spike)
  train/
    network.py    # Flax ActorCriticRNN (LayerNorm MLP + GRU + Multi-Discrete)
    ppo_rnn.py    # Pure-JAX PPO-GRU self-play + opponent pool + TPU pmap
    run.py        # CLI runner with smoke / 1v1 / 2v2 / 5v5 presets
  viz/
    replay.py     # Episode recorder & self-contained HTML5 Canvas replay viewer
tests/
  test_env.py     # Geometry, vision, hearing, combat, spike & vmap/jit tests
  test_train.py   # End-to-end 1v1 -> 2v2 transfer & replay export test
```

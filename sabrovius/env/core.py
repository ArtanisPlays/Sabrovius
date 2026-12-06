"""Pure-JAX 2D tactical shooter environment (Sabrovius).

Designed for TPU/GPU vectorization (`jax.vmap` + `jax.lax.scan` + `jax.jit`) with a
fixed-size egocentric observation space and factorized Multi-Discrete action space so
policy weights transfer directly across the 1v1 -> 2v2 -> 5v5 curriculum.
"""

from __future__ import annotations

import math
from typing import Any, Dict, NamedTuple, Tuple

import jax
import jax.numpy as jnp

from sabrovius.env.maps import MapData, get_map
from sabrovius.env.raycast import (
    cast_wall_ray_dda,
    cast_wall_rays,
    move_circle_with_walls,
    ray_circle_intersect,
)

# Team IDs
TEAM_ATK = 0
TEAM_DEF = 1

# Spike state enum
SPIKE_INACTIVE = 0
SPIKE_CARRIED = 1
SPIKE_DROPPED = 2
SPIKE_PLANTED = 3
SPIKE_DEFUSED = 4
SPIKE_DETONATED = 5

# Action space: (move_fwd_back, strafe_lr, turn, primary_action, stance)
#   move_fwd_back : 0=back, 1=none, 2=forward
#   strafe_lr     : 0=left, 1=none, 2=right
#   turn          : 0=hard_left, 1=soft_left, 2=none, 3=soft_right, 4=hard_right
#   primary       : 0=none, 1=shoot, 2=reload, 3=interact (plant/defuse)
#   stance        : 0=run (fast, audible), 1=walk (silent, tighter spread)
ACTION_DIMS: Tuple[int, ...] = (3, 3, 5, 4, 2)
NUM_ACTION_HEADS = len(ACTION_DIMS)

# Observation layout constants (invariant across 1v1, 2v2, 5v5!)
NUM_VISION_RAYS = 33
RAY_FEATURES = 5           # dist, is_wall, is_ally, is_enemy, is_spike
NUM_SELF_FEATURES = 20
NUM_AUDIO_BINS = 8
NUM_AUDIO_CHANNELS = 3     # footsteps/reloads, gunshots, spike/objective
NUM_RADAR_BINS = 8         # teammate direction compass
NUM_OBJECTIVE_BINS = 8     # site / spike direction compass

OBS_DIM = (
    NUM_VISION_RAYS * RAY_FEATURES
    + NUM_SELF_FEATURES
    + NUM_AUDIO_BINS * NUM_AUDIO_CHANNELS
    + NUM_RADAR_BINS
    + NUM_OBJECTIVE_BINS
)  # 165 + 20 + 24 + 8 + 8 = 225


class EnvConfig(NamedTuple):
    """Static environment hyperparameters."""

    team_size: int = 1
    mode: str = "deathmatch"          # "deathmatch" (1v1) or "spike" (2v2 / 5v5)
    map_name: str = "duel_1v1"

    # Timing (10 Hz simulation ticks)
    max_steps: int = 250              # 25 seconds for 1v1; larger for 2v2/5v5
    spike_fuse_ticks: int = 160       # 16 seconds after plant
    plant_ticks: int = 25             # 2.5 seconds stationary on site
    defuse_ticks: int = 35            # 3.5 seconds stationary near spike

    # Physics & Geometry
    agent_radius: float = 0.35
    spike_radius: float = 0.30
    pickup_radius: float = 0.75
    defuse_radius: float = 1.25
    run_speed: float = 0.32           # tiles / tick
    walk_speed: float = 0.16          # tiles / tick (silent!)
    soft_turn_deg: float = 6.0
    hard_turn_deg: float = 24.0

    # Vision (Cone FoV)
    fov_deg: float = 100.0
    vision_range: float = 20.0

    # Hearing (Directional audio)
    footstep_hear_radius: float = 8.0
    reload_hear_radius: float = 7.0
    gunshot_hear_radius: float = 22.0
    spike_hear_radius: float = 16.0

    # Combat (Hitscan)
    max_hp: float = 100.0
    max_ammo: int = 12
    bullet_damage: float = 34.0       # 3-shot kill
    bullet_range: float = 24.0
    fire_cooldown_ticks: int = 3
    reload_ticks: int = 18
    base_spread_deg: float = 1.2
    move_spread_deg: float = 7.5
    walk_spread_scale: float = 0.35   # Walking drastically reduces movement inaccuracy
    friendly_fire: bool = False

    # Rewards
    win_reward: float = 1.0
    loss_reward: float = -1.0
    draw_reward: float = -0.2
    damage_dealt_scale: float = 0.30
    damage_taken_scale: float = 0.15
    kill_reward: float = 0.35
    death_penalty: float = -0.20
    plant_reward: float = 0.45
    plant_team_reward: float = 0.15
    plant_progress_reward: float = 0.25   # Bounded high-water-mark shaping (0% -> 100%)
    defuse_reward: float = 0.50
    defuse_progress_reward: float = 0.30  # Bounded high-water-mark shaping (0% -> 100%)
    enemy_sight_bonus: float = 0.002      # Small curriculum nudge to face opponents
    step_penalty: float = -0.001          # Discourages camping/stalling


class EnvState(NamedTuple):
    """Pure-JAX immutable environment state (PyTree)."""

    pos: jnp.ndarray                 # (N, 2) float32  (x, y)
    vel: jnp.ndarray                 # (N, 2) float32  (vx, vy)
    theta: jnp.ndarray               # (N,) float32    heading in [-pi, pi]
    hp: jnp.ndarray                  # (N,) float32
    alive: jnp.ndarray               # (N,) bool
    team: jnp.ndarray                # (N,) int32      (0=ATK, 1=DEF)
    ammo: jnp.ndarray                # (N,) int32
    fire_cooldown: jnp.ndarray       # (N,) int32
    reload_timer: jnp.ndarray        # (N,) int32
    stance: jnp.ndarray              # (N,) int32      (0=run, 1=walk)
    plant_progress: jnp.ndarray      # (N,) int32
    defuse_progress: jnp.ndarray     # (N,) int32

    # Spike state
    spike_state: jnp.ndarray         # () int32
    spike_pos: jnp.ndarray           # (2,) float32
    spike_carrier: jnp.ndarray       # () int32 (-1 if none)
    spike_timer: jnp.ndarray         # () int32
    max_plant_prog: jnp.ndarray      # () int32 high-water mark (prevents tap-farming)
    max_defuse_prog: jnp.ndarray     # () int32 high-water mark (prevents tap-farming)

    # Last-tick combat / sound events (also used for replay visualization)
    shot_fired: jnp.ndarray          # (N,) bool
    shot_end: jnp.ndarray            # (N, 2) float32
    shot_hit: jnp.ndarray            # (N,) bool
    footstep_emitted: jnp.ndarray    # (N,) bool
    reload_started: jnp.ndarray      # (N,) bool
    spike_audio_pos: jnp.ndarray     # (2,) float32
    spike_audio_active: jnp.ndarray  # () bool

    # Episode bookkeeping
    step: jnp.ndarray                # () int32
    done: jnp.ndarray                # () bool
    winner: jnp.ndarray              # () int32 (-1=ongoing/draw, 0=ATK, 1=DEF)
    kills: jnp.ndarray               # (N,) int32


def _wrap_angle(angle: jnp.ndarray) -> jnp.ndarray:
    """Wrap angle(s) into [-pi, pi]."""
    return (angle + jnp.pi) % (2.0 * jnp.pi) - jnp.pi


def _encode_directional_bins(
    listener_pos: jnp.ndarray,
    listener_theta: jnp.ndarray,
    source_pos: jnp.ndarray,
    source_amp: jnp.ndarray,
    num_bins: int = 8,
) -> jnp.ndarray:
    """Project (M, 2) sound/radar sources with amplitudes (M,) into egocentric angular bins.

    Sector 0 is straight ahead [-pi/num_bins, +pi/num_bins], increasing clockwise/CCW.
    Returns (num_bins,) float32 in [0, 1].
    """
    dx = source_pos[:, 0] - listener_pos[0]
    dy = source_pos[:, 1] - listener_pos[1]
    rel = _wrap_angle(jnp.arctan2(dy, dx) - listener_theta)

    # Shift so [-pi/B, +pi/B) maps to bin 0
    bin_width = (2.0 * jnp.pi) / num_bins
    shifted = (rel + 0.5 * bin_width) % (2.0 * jnp.pi)
    bin_idx = jnp.floor(shifted / bin_width).astype(jnp.int32)
    bin_idx = jnp.clip(bin_idx, 0, num_bins - 1)

    one_hot = jax.nn.one_hot(bin_idx, num_bins, dtype=jnp.float32)  # (M, B)
    weighted = one_hot * source_amp[:, None]                        # (M, B)
    return jnp.clip(jnp.max(weighted, axis=0), 0.0, 1.0)


class SabroviusEnv:
    """Pure-JAX multi-agent 2D tactical shooter environment."""

    def __init__(self, config: EnvConfig | None = None, map_data: MapData | None = None):
        self.config = config or EnvConfig()
        self.map = map_data or get_map(self.config.map_name)
        self.num_agents = 2 * self.config.team_size
        self.obs_dim = OBS_DIM
        self.action_dims = ACTION_DIMS

        if self.config.mode not in ("deathmatch", "spike"):
            raise ValueError(f"Unsupported mode '{self.config.mode}'. Use 'deathmatch' or 'spike'.")
        if self.config.mode == "spike" and not self.map.has_sites:
            raise ValueError(f"Mode 'spike' requires a map with 'A' or 'B' sites (got '{self.map.name}').")

        # Precompute static ray angle offsets for Cone FoV
        fov_rad = math.radians(self.config.fov_deg)
        self._ray_offsets = jnp.linspace(
            -0.5 * fov_rad, 0.5 * fov_rad, NUM_VISION_RAYS, dtype=jnp.float32
        )
        self._turn_table = jnp.asarray(
            [
                -math.radians(self.config.hard_turn_deg),
                -math.radians(self.config.soft_turn_deg),
                0.0,
                math.radians(self.config.soft_turn_deg),
                math.radians(self.config.hard_turn_deg),
            ],
            dtype=jnp.float32,
        )

    def reset(self, key: jax.Array) -> Tuple[jnp.ndarray, EnvState]:
        """Reset the environment and return `(obs, state)`."""
        cfg = self.config
        n = self.num_agents
        ts = cfg.team_size

        k_atk, k_def, k_jitter, k_theta, k_carrier = jax.random.split(key, 5)

        # Sample spawn tiles (without replacement when enough spawns exist)
        num_atk_spawns = self.map.atk_spawns.shape[0]
        num_def_spawns = self.map.def_spawns.shape[0]

        atk_perm = jax.random.permutation(k_atk, num_atk_spawns)
        def_perm = jax.random.permutation(k_def, num_def_spawns)
        atk_idx = atk_perm[jnp.arange(ts) % num_atk_spawns]
        def_idx = def_perm[jnp.arange(ts) % num_def_spawns]

        atk_pos = self.map.atk_spawns[atk_idx]
        def_pos = self.map.def_spawns[def_idx]
        pos = jnp.concatenate([atk_pos, def_pos], axis=0)

        # Small random jitter inside spawn tile so agents don't memorize exact pixels
        jitter = jax.random.uniform(k_jitter, (n, 2), minval=-0.12, maxval=0.12)
        pos = pos + jitter

        # Face roughly toward map center with small random noise
        center = jnp.asarray([self.map.width * 0.5, self.map.height * 0.5], dtype=jnp.float32)
        to_center = jnp.arctan2(center[1] - pos[:, 1], center[0] - pos[:, 0])
        theta = _wrap_angle(
            to_center + jax.random.uniform(k_theta, (n,), minval=-0.35, maxval=0.35)
        )

        team = jnp.concatenate(
            [jnp.full((ts,), TEAM_ATK, dtype=jnp.int32), jnp.full((ts,), TEAM_DEF, dtype=jnp.int32)]
        )

        # Spike initialization
        if cfg.mode == "spike":
            carrier = jax.random.randint(k_carrier, (), 0, ts, dtype=jnp.int32)
            spike_state = jnp.int32(SPIKE_CARRIED)
            spike_pos = pos[carrier]
        else:
            carrier = jnp.int32(-1)
            spike_state = jnp.int32(SPIKE_INACTIVE)
            spike_pos = jnp.zeros((2,), dtype=jnp.float32)

        state = EnvState(
            pos=pos.astype(jnp.float32),
            vel=jnp.zeros((n, 2), dtype=jnp.float32),
            theta=theta.astype(jnp.float32),
            hp=jnp.full((n,), cfg.max_hp, dtype=jnp.float32),
            alive=jnp.ones((n,), dtype=jnp.bool_),
            team=team,
            ammo=jnp.full((n,), cfg.max_ammo, dtype=jnp.int32),
            fire_cooldown=jnp.zeros((n,), dtype=jnp.int32),
            reload_timer=jnp.zeros((n,), dtype=jnp.int32),
            stance=jnp.zeros((n,), dtype=jnp.int32),
            plant_progress=jnp.zeros((n,), dtype=jnp.int32),
            defuse_progress=jnp.zeros((n,), dtype=jnp.int32),
            spike_state=spike_state,
            spike_pos=spike_pos.astype(jnp.float32),
            spike_carrier=carrier,
            spike_timer=jnp.int32(0),
            max_plant_prog=jnp.int32(0),
            max_defuse_prog=jnp.int32(0),
            shot_fired=jnp.zeros((n,), dtype=jnp.bool_),
            shot_end=pos.astype(jnp.float32),
            shot_hit=jnp.zeros((n,), dtype=jnp.bool_),
            footstep_emitted=jnp.zeros((n,), dtype=jnp.bool_),
            reload_started=jnp.zeros((n,), dtype=jnp.bool_),
            spike_audio_pos=spike_pos.astype(jnp.float32),
            spike_audio_active=jnp.bool_(False),
            step=jnp.int32(0),
            done=jnp.bool_(False),
            winner=jnp.int32(-1),
            kills=jnp.zeros((n,), dtype=jnp.int32),
        )
        obs = self.get_obs(state)
        return obs, state

    def get_obs(self, state: EnvState) -> jnp.ndarray:
        """Compute fixed-size `(N, OBS_DIM)` egocentric observations for all agents."""
        obs, _ = self._compute_obs_and_sight(state)
        return obs

    def _compute_obs_and_sight(self, state: EnvState) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Compute `(obs, sees_enemy)` for all agents in one vectorized pass."""
        cfg = self.config
        n = self.num_agents
        agent_indices = jnp.arange(n, dtype=jnp.int32)
        spike_visible_world = (state.spike_state == SPIKE_DROPPED) | (
            state.spike_state == SPIKE_PLANTED
        )

        # Precompute per-source sound positions and amplitudes
        # 1) Footsteps & reloads
        step_amp = jnp.where(state.footstep_emitted & state.alive, jnp.float32(0.6), jnp.float32(0.0))
        reload_amp = jnp.where(state.reload_started & state.alive, jnp.float32(0.5), jnp.float32(0.0))
        # 2) Gunshots
        gun_amp = jnp.where(state.shot_fired & state.alive, jnp.float32(1.0), jnp.float32(0.0))

        def obs_for_agent(i: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
            px = state.pos[i, 0]
            py = state.pos[i, 1]
            th = state.theta[i]
            my_team = state.team[i]
            is_alive = state.alive[i]

            # --- 1. Cone FoV Raycasts (33 rays x 5 channels = 165) ---
            ray_angles = th + self._ray_offsets
            dirs_x = jnp.cos(ray_angles)  # (R,)
            dirs_y = jnp.sin(ray_angles)  # (R,)

            wall_d = cast_wall_rays(self.map.walls, px, py, dirs_x, dirs_y, cfg.vision_range)

            # Ray-circle intersection against all agents: (R, N)
            agent_d = ray_circle_intersect(
                px,
                py,
                dirs_x[:, None],
                dirs_y[:, None],
                state.pos[None, :, 0],
                state.pos[None, :, 1],
                cfg.agent_radius,
                cfg.vision_range,
            )
            not_self_alive = state.alive & (agent_indices != i)
            is_ally_mask = not_self_alive & (state.team == my_team)
            is_enemy_mask = not_self_alive & (state.team != my_team)

            inf_d = jnp.float32(cfg.vision_range + 1.0)
            ally_d = jnp.min(jnp.where(is_ally_mask[None, :], agent_d, inf_d), axis=1)
            enemy_d = jnp.min(jnp.where(is_enemy_mask[None, :], agent_d, inf_d), axis=1)

            spike_raw_d = ray_circle_intersect(
                px,
                py,
                dirs_x,
                dirs_y,
                state.spike_pos[0],
                state.spike_pos[1],
                cfg.spike_radius,
                cfg.vision_range,
            )
            spike_d = jnp.where(spike_visible_world, spike_raw_d, inf_d)

            min_d = jnp.minimum(jnp.minimum(wall_d, ally_d), jnp.minimum(enemy_d, spike_d))
            norm_d = jnp.clip(min_d / cfg.vision_range, 0.0, 1.0)

            eps = jnp.float32(1e-4)
            hit_enemy = (enemy_d <= min_d + eps) & (enemy_d < cfg.vision_range)
            hit_ally = (~hit_enemy) & (ally_d <= min_d + eps) & (ally_d < cfg.vision_range)
            hit_spike = (~hit_enemy) & (~hit_ally) & (spike_d <= min_d + eps) & (spike_d < cfg.vision_range)
            hit_wall = (~hit_enemy) & (~hit_ally) & (~hit_spike) & (wall_d < cfg.vision_range - eps)

            ray_feats = jnp.stack(
                [
                    norm_d,
                    hit_wall.astype(jnp.float32),
                    hit_ally.astype(jnp.float32),
                    hit_enemy.astype(jnp.float32),
                    hit_spike.astype(jnp.float32),
                ],
                axis=-1,
            ).reshape(-1)  # (165,)

            sees_enemy = jnp.any(hit_enemy) & is_alive

            # --- 2. Self & Global Scalar State (20) ---
            cos_t = jnp.cos(th)
            sin_t = jnp.sin(th)
            # Velocity projected into agent's forward / right basis
            vel_fwd = (state.vel[i, 0] * cos_t + state.vel[i, 1] * sin_t) / cfg.run_speed
            vel_right = (-state.vel[i, 0] * sin_t + state.vel[i, 1] * cos_t) / cfg.run_speed

            ix = jnp.clip(jnp.floor(px).astype(jnp.int32), 0, self.map.width - 1)
            iy = jnp.clip(jnp.floor(py).astype(jnp.int32), 0, self.map.height - 1)
            on_site = self.map.site_mask[iy, ix]

            has_spike = (state.spike_state == SPIKE_CARRIED) & (state.spike_carrier == i)
            interact_prog = jnp.maximum(
                state.plant_progress[i].astype(jnp.float32) / max(cfg.plant_ticks, 1),
                state.defuse_progress[i].astype(jnp.float32) / max(cfg.defuse_ticks, 1),
            )
            spike_planted = state.spike_state == SPIKE_PLANTED
            spike_time_left = jnp.where(
                spike_planted,
                state.spike_timer.astype(jnp.float32) / max(cfg.spike_fuse_ticks, 1),
                jnp.float32(0.0),
            )
            round_time_left = jnp.clip(
                1.0 - state.step.astype(jnp.float32) / max(cfg.max_steps, 1), 0.0, 1.0
            )
            alive_allies = jnp.sum(state.alive & (state.team == my_team)).astype(jnp.float32)
            alive_enemies = jnp.sum(state.alive & (state.team != my_team)).astype(jnp.float32)
            alive_diff = (alive_allies - alive_enemies) / float(cfg.team_size)

            fire_ready = (
                (state.fire_cooldown[i] == 0)
                & (state.reload_timer[i] == 0)
                & (state.ammo[i] > 0)
            )

            self_feats = jnp.array(
                [
                    is_alive.astype(jnp.float32),
                    state.hp[i] / cfg.max_hp,
                    state.ammo[i].astype(jnp.float32) / float(cfg.max_ammo),
                    (state.reload_timer[i] > 0).astype(jnp.float32),
                    fire_ready.astype(jnp.float32),
                    px / float(self.map.width),
                    py / float(self.map.height),
                    cos_t,
                    sin_t,
                    jnp.clip(vel_fwd, -1.5, 1.5),
                    jnp.clip(vel_right, -1.5, 1.5),
                    state.stance[i].astype(jnp.float32),
                    (my_team == TEAM_ATK).astype(jnp.float32),
                    has_spike.astype(jnp.float32),
                    on_site.astype(jnp.float32),
                    jnp.clip(interact_prog, 0.0, 1.0),
                    spike_planted.astype(jnp.float32),
                    spike_time_left,
                    round_time_left,
                    alive_diff,
                ],
                dtype=jnp.float32,
            )

            # --- 3. Directional Hearing Compass (8 x 3 = 24) ---
            dists_to_agents = jnp.linalg.norm(state.pos - state.pos[i][None, :], axis=-1)
            other_mask = (agent_indices != i).astype(jnp.float32)

            foot_atten = jnp.clip(1.0 - dists_to_agents / cfg.footstep_hear_radius, 0.0, 1.0)
            rel_atten = jnp.clip(1.0 - dists_to_agents / cfg.reload_hear_radius, 0.0, 1.0)
            quiet_src_amp = jnp.maximum(step_amp * foot_atten, reload_amp * rel_atten) * other_mask
            audio_foot = _encode_directional_bins(
                state.pos[i], th, state.pos, quiet_src_amp, NUM_AUDIO_BINS
            )

            gun_atten = jnp.clip(1.0 - dists_to_agents / cfg.gunshot_hear_radius, 0.0, 1.0)
            gun_src_amp = gun_amp * gun_atten * other_mask
            audio_gun = _encode_directional_bins(
                state.pos[i], th, state.pos, gun_src_amp, NUM_AUDIO_BINS
            )

            dist_to_spike_audio = jnp.linalg.norm(state.spike_audio_pos - state.pos[i])
            spike_atten = jnp.clip(1.0 - dist_to_spike_audio / cfg.spike_hear_radius, 0.0, 1.0)
            spike_src_amp = jnp.where(
                state.spike_audio_active, jnp.float32(0.9) * spike_atten, jnp.float32(0.0)
            )
            audio_spike = _encode_directional_bins(
                state.pos[i],
                th,
                state.spike_audio_pos[None, :],
                spike_src_amp[None],
                NUM_AUDIO_BINS,
            )
            audio_feats = jnp.concatenate([audio_foot, audio_gun, audio_spike], axis=0)

            # --- 4. Teammate Radar Compass (8) ---
            radar_range = float(max(self.map.width, self.map.height))
            ally_radar_amp = (
                jnp.clip(1.0 - dists_to_agents / radar_range, 0.1, 1.0)
                * is_ally_mask.astype(jnp.float32)
            )
            radar_feats = _encode_directional_bins(
                state.pos[i], th, state.pos, ally_radar_amp, NUM_RADAR_BINS
            )

            # --- 5. Objective / Site Compass (8) ---
            if cfg.mode == "spike":
                # Choose target: planted spike -> dropped spike (ATK only) -> nearest site
                site_dists = jnp.linalg.norm(self.map.site_centers - state.pos[i][None, :], axis=-1)
                nearest_site = self.map.site_centers[jnp.argmin(site_dists)]
                want_dropped = (state.spike_state == SPIKE_DROPPED) & (my_team == TEAM_ATK)
                obj_pos = jnp.where(
                    spike_planted | want_dropped, state.spike_pos, nearest_site
                )
                obj_dist = jnp.linalg.norm(obj_pos - state.pos[i])
                obj_amp = jnp.clip(1.0 - obj_dist / radar_range, 0.2, 1.0)
                obj_feats = _encode_directional_bins(
                    state.pos[i], th, obj_pos[None, :], obj_amp[None], NUM_OBJECTIVE_BINS
                )
            else:
                obj_feats = jnp.zeros((NUM_OBJECTIVE_BINS,), dtype=jnp.float32)

            full_obs = jnp.concatenate(
                [ray_feats, self_feats, audio_feats, radar_feats, obj_feats], axis=0
            )
            # Zero out observations for dead agents so padding/dead slots are clean
            full_obs = jnp.where(is_alive, full_obs, jnp.zeros_like(full_obs))
            return full_obs, sees_enemy

        return jax.vmap(obs_for_agent)(agent_indices)

    def step_env(
        self,
        key: jax.Array,
        state: EnvState,
        actions: jnp.ndarray,
    ) -> Tuple[jnp.ndarray, EnvState, jnp.ndarray, jnp.ndarray, Dict[str, Any]]:
        """Advance the simulation by one tick (without auto-reset)."""
        cfg = self.config
        n = self.num_agents
        agent_indices = jnp.arange(n, dtype=jnp.int32)
        actions = jnp.asarray(actions, dtype=jnp.int32)

        k_shoot, _ = jax.random.split(key, 2)

        alive_prev = state.alive
        move_fwd = (actions[:, 0] - 1).astype(jnp.float32)     # -1, 0, +1
        move_strafe = (actions[:, 1] - 1).astype(jnp.float32)  # -1, 0, +1
        turn_idx = jnp.clip(actions[:, 2], 0, 4)
        primary = actions[:, 3]                                # 0=none, 1=shoot, 2=reload, 3=interact
        stance = jnp.clip(actions[:, 4], 0, 1)                 # 0=run, 1=walk

        # --- 1. Turn ---
        d_theta = self._turn_table[turn_idx]
        theta_new = jnp.where(alive_prev, _wrap_angle(state.theta + d_theta), state.theta)

        # --- 2. Check Spike Plant / Defuse Channeling ---
        # Stationary interact on site / near planted spike channels plant or defuse.
        want_stationary = (actions[:, 0] == 1) & (actions[:, 1] == 1)
        want_interact = alive_prev & (primary == 3) & want_stationary

        ix_cur = jnp.clip(jnp.floor(state.pos[:, 0]).astype(jnp.int32), 0, self.map.width - 1)
        iy_cur = jnp.clip(jnp.floor(state.pos[:, 1]).astype(jnp.int32), 0, self.map.height - 1)
        on_site = self.map.site_mask[iy_cur, ix_cur]

        if cfg.mode == "spike":
            can_plant = (
                want_interact
                & (state.team == TEAM_ATK)
                & (state.spike_state == SPIKE_CARRIED)
                & (agent_indices == state.spike_carrier)
                & on_site
            )
            dist_to_spike = jnp.linalg.norm(state.pos - state.spike_pos[None, :], axis=-1)
            can_defuse = (
                want_interact
                & (state.team == TEAM_DEF)
                & (state.spike_state == SPIKE_PLANTED)
                & (dist_to_spike <= cfg.defuse_radius)
            )
        else:
            can_plant = jnp.zeros((n,), dtype=jnp.bool_)
            can_defuse = jnp.zeros((n,), dtype=jnp.bool_)

        is_channeling = can_plant | can_defuse

        # --- 3. Movement & Wall Sliding ---
        # Normalize diagonal movement so diagonals aren't sqrt(2) faster.
        raw_norm = jnp.sqrt(move_fwd * move_fwd + move_strafe * move_strafe)
        scale = jnp.where(raw_norm > 1e-5, 1.0 / raw_norm, 0.0)
        nf = move_fwd * scale
        ns = move_strafe * scale

        speed_mag = jnp.where(stance == 1, cfg.walk_speed, cfg.run_speed)
        speed_mag = jnp.where(alive_prev & (~is_channeling), speed_mag, 0.0)

        cos_t = jnp.cos(theta_new)
        sin_t = jnp.sin(theta_new)
        # Forward = (cos, sin), Strafe-right = (-sin, cos)
        dx = (nf * cos_t - ns * sin_t) * speed_mag
        dy = (nf * sin_t + ns * cos_t) * speed_mag

        new_x, new_y = jax.vmap(
            lambda x, y, d_x, d_y: move_circle_with_walls(
                self.map.walls, x, y, d_x, d_y, cfg.agent_radius
            )
        )(state.pos[:, 0], state.pos[:, 1], dx, dy)

        pos_new = jnp.where(
            alive_prev[:, None],
            jnp.stack([new_x, new_y], axis=-1),
            state.pos,
        )
        vel_new = jnp.where(alive_prev[:, None], pos_new - state.pos, jnp.zeros_like(state.vel))
        actual_speed = jnp.linalg.norm(vel_new, axis=-1)
        footstep_emitted = alive_prev & (stance == 0) & (actual_speed > 0.05)

        # --- 4. Cooldowns, Reloading & Hitscan Shooting ---
        fire_cd = jnp.maximum(state.fire_cooldown - 1, 0)
        reload_prev = state.reload_timer
        reload_t = jnp.maximum(reload_prev - 1, 0)
        finished_reload = (reload_prev == 1) & (reload_t == 0) & alive_prev
        ammo = jnp.where(finished_reload, jnp.int32(cfg.max_ammo), state.ammo)

        # Shooting eligibility
        can_shoot = (
            alive_prev
            & (primary == 1)
            & (ammo > 0)
            & (fire_cd == 0)
            & (reload_t == 0)
            & (~is_channeling)
        )

        # Movement-based weapon inaccuracy (counter-strafing / walking rewarded!)
        move_frac = jnp.clip(actual_speed / cfg.run_speed, 0.0, 1.0)
        stance_mult = jnp.where(stance == 1, cfg.walk_spread_scale, 1.0)
        spread_rad = math.radians(cfg.base_spread_deg) + (
            math.radians(cfg.move_spread_deg) * move_frac * stance_mult
        )
        shot_noise = jax.random.normal(k_shoot, (n,), dtype=jnp.float32) * spread_rad
        shot_angle = theta_new + shot_noise
        s_dx = jnp.cos(shot_angle)
        s_dy = jnp.sin(shot_angle)

        wall_hit_d = jax.vmap(
            lambda ox, oy, vx, vy: cast_wall_ray_dda(
                self.map.walls, ox, oy, vx, vy, cfg.bullet_range
            )
        )(pos_new[:, 0], pos_new[:, 1], s_dx, s_dy)

        # Pairwise shooter i -> target j ray-circle intersection: (N, N)
        target_d = ray_circle_intersect(
            pos_new[:, None, 0],
            pos_new[:, None, 1],
            s_dx[:, None],
            s_dy[:, None],
            pos_new[None, :, 0],
            pos_new[None, :, 1],
            cfg.agent_radius,
            cfg.bullet_range,
        )
        valid_target = alive_prev[None, :] & (agent_indices[:, None] != agent_indices[None, :])
        if not cfg.friendly_fire:
            valid_target = valid_target & (state.team[:, None] != state.team[None, :])

        inf_b = jnp.float32(cfg.bullet_range + 1.0)
        masked_target_d = jnp.where(valid_target, target_d, inf_b)
        nearest_target_idx = jnp.argmin(masked_target_d, axis=1)             # (N,)
        nearest_target_d = jnp.min(masked_target_d, axis=1)                  # (N,)

        hit_valid = can_shoot & (nearest_target_d < wall_hit_d) & (nearest_target_d <= cfg.bullet_range)
        actual_ray_d = jnp.where(hit_valid, nearest_target_d, wall_hit_d)
        shot_end = pos_new + jnp.stack([s_dx, s_dy], axis=-1) * actual_ray_d[:, None]
        shot_end = jnp.where(can_shoot[:, None], shot_end, pos_new)

        # Accumulate damage dealt & received
        hit_matrix = (
            jax.nn.one_hot(nearest_target_idx, n, dtype=jnp.float32)
            * hit_valid.astype(jnp.float32)[:, None]
        )  # (N_shooter, N_target)
        dmg_matrix = hit_matrix * jnp.float32(cfg.bullet_damage)
        dmg_received = jnp.sum(dmg_matrix, axis=0)                           # (N_target,)
        actual_dmg_received = jnp.minimum(state.hp, dmg_received)
        # Credit shooter proportionally to actual HP removed
        scale_dmg = jnp.where(
            dmg_received > 1e-5, actual_dmg_received / jnp.maximum(dmg_received, 1e-5), 0.0
        )
        dmg_dealt = jnp.sum(dmg_matrix * scale_dmg[None, :], axis=1)         # (N_shooter,)

        hp_new = jnp.where(alive_prev, jnp.maximum(state.hp - dmg_received, 0.0), 0.0)
        died_now = alive_prev & (hp_new <= 0.0)
        alive_new = alive_prev & (~died_now)

        # Credit kills to any shooter who hit a target that died this tick
        killer_hits = hit_matrix * died_now.astype(jnp.float32)[None, :]
        kills_this_tick = (jnp.sum(killer_hits, axis=1) > 0.0).astype(jnp.int32)
        kills_new = state.kills + kills_this_tick

        # Update ammo, cooldown, and reload start
        ammo = jnp.where(can_shoot, ammo - 1, ammo)
        fire_cd = jnp.where(can_shoot, jnp.int32(cfg.fire_cooldown_ticks), fire_cd)

        want_reload = (
            alive_new
            & (reload_t == 0)
            & (~is_channeling)
            & (((primary == 2) & (ammo < cfg.max_ammo)) | (ammo == 0))
        )
        reload_t = jnp.where(want_reload, jnp.int32(cfg.reload_ticks), reload_t)

        # --- 5. Spike Progression, Drop, Pickup, Plant, Defuse, Detonate ---
        plant_prog = jnp.where(can_plant & alive_new, state.plant_progress + 1, jnp.int32(0))
        defuse_prog = jnp.where(can_defuse & alive_new, state.defuse_progress + 1, jnp.int32(0))

        # High-water-mark progress delta (strictly bounded per round, impossible to tap-farm)
        cur_max_plant = jnp.max(plant_prog)
        plant_prog_gain = jnp.maximum(cur_max_plant - state.max_plant_prog, jnp.int32(0))
        max_plant_prog_new = jnp.maximum(state.max_plant_prog, cur_max_plant)

        cur_max_defuse = jnp.max(defuse_prog)
        defuse_prog_gain = jnp.maximum(cur_max_defuse - state.max_defuse_prog, jnp.int32(0))
        max_defuse_prog_new = jnp.maximum(state.max_defuse_prog, cur_max_defuse)

        spike_state = state.spike_state
        spike_pos = state.spike_pos
        spike_carrier = state.spike_carrier
        spike_timer = state.spike_timer

        planted_now = jnp.bool_(False)
        defused_now = jnp.bool_(False)
        planter_mask = jnp.zeros((n,), dtype=jnp.bool_)
        defuser_mask = jnp.zeros((n,), dtype=jnp.bool_)
        spike_audio_active = jnp.bool_(False)
        spike_audio_pos = spike_pos

        if cfg.mode == "spike":
            # Keep spike on carrier while alive; drop if carrier dies
            carrier_alive = (spike_carrier >= 0) & alive_new[jnp.maximum(spike_carrier, 0)]
            carrier_pos = pos_new[jnp.maximum(spike_carrier, 0)]

            dropped_now = (spike_state == SPIKE_CARRIED) & (~carrier_alive)
            spike_pos = jnp.where(spike_state == SPIKE_CARRIED, carrier_pos, spike_pos)
            spike_state = jnp.where(dropped_now, jnp.int32(SPIKE_DROPPED), spike_state)
            spike_carrier = jnp.where(dropped_now, jnp.int32(-1), spike_carrier)

            # Dropped spike pickup by closest alive attacker within pickup_radius
            dist_to_drop = jnp.linalg.norm(pos_new - spike_pos[None, :], axis=-1)
            can_pickup = (
                (spike_state == SPIKE_DROPPED)
                & alive_new
                & (state.team == TEAM_ATK)
                & (dist_to_drop <= cfg.pickup_radius)
            )
            pickup_dists = jnp.where(can_pickup, dist_to_drop, jnp.float32(1e6))
            picker_idx = jnp.argmin(pickup_dists)
            picked_up = jnp.any(can_pickup)
            spike_state = jnp.where(picked_up, jnp.int32(SPIKE_CARRIED), spike_state)
            spike_carrier = jnp.where(picked_up, picker_idx.astype(jnp.int32), spike_carrier)
            spike_pos = jnp.where(picked_up, pos_new[picker_idx], spike_pos)

            # Check plant completion
            planter_mask = plant_prog >= cfg.plant_ticks
            planted_now = jnp.any(planter_mask)
            planter_idx = jnp.argmax(planter_mask)
            spike_state = jnp.where(planted_now, jnp.int32(SPIKE_PLANTED), spike_state)
            spike_pos = jnp.where(planted_now, pos_new[planter_idx], spike_pos)
            spike_carrier = jnp.where(planted_now, jnp.int32(-1), spike_carrier)
            spike_timer = jnp.where(planted_now, jnp.int32(cfg.spike_fuse_ticks), spike_timer)
            plant_prog = jnp.where(planted_now, jnp.int32(0), plant_prog)

            # Tick planted spike fuse
            is_planted_now = spike_state == SPIKE_PLANTED
            spike_timer = jnp.where(is_planted_now & (~planted_now), spike_timer - 1, spike_timer)

            # Check defuse completion
            defuser_mask = defuse_prog >= cfg.defuse_ticks
            defused_now = jnp.any(defuser_mask) & is_planted_now
            spike_state = jnp.where(defused_now, jnp.int32(SPIKE_DEFUSED), spike_state)

            # Check detonation (only if not defused on same tick)
            detonated_now = (spike_state == SPIKE_PLANTED) & (spike_timer <= 0)
            spike_state = jnp.where(detonated_now, jnp.int32(SPIKE_DETONATED), spike_state)

            # Spike audio cues: planting, defusing, or periodic planted beep (every 10 ticks)
            any_planting = jnp.any(can_plant & alive_new)
            any_defusing = jnp.any(can_defuse & alive_new)
            beep_now = (spike_state == SPIKE_PLANTED) & ((state.step % 10) == 0)
            spike_audio_active = any_planting | any_defusing | beep_now | planted_now
            spike_audio_pos = jnp.where(
                any_planting,
                pos_new[jnp.argmax(can_plant & alive_new)],
                jnp.where(
                    any_defusing,
                    pos_new[jnp.argmax(can_defuse & alive_new)],
                    spike_pos,
                ),
            )

        # --- 6. Round Termination & Winner ---
        step_new = state.step + 1
        atk_alive = jnp.any(alive_new & (state.team == TEAM_ATK))
        def_alive = jnp.any(alive_new & (state.team == TEAM_DEF))
        time_up = step_new >= cfg.max_steps

        if cfg.mode == "deathmatch":
            atk_wins = atk_alive & (~def_alive)
            def_wins = def_alive & (~atk_alive)
            mutual_elim = (~atk_alive) & (~def_alive)
            done_new = atk_wins | def_wins | mutual_elim | time_up
            winner = jnp.where(
                atk_wins,
                jnp.int32(TEAM_ATK),
                jnp.where(def_wins, jnp.int32(TEAM_DEF), jnp.int32(-1)),
            )
        else:
            is_planted = spike_state == SPIKE_PLANTED
            atk_wins = (
                (spike_state == SPIKE_DETONATED)
                | (atk_alive & (~def_alive))
                | ((~def_alive) & is_planted)
            )
            def_wins = (
                (spike_state == SPIKE_DEFUSED)
                | ((~atk_alive) & (~is_planted) & (~atk_wins))
                | (time_up & (~is_planted) & (~atk_wins))
            )
            done_new = atk_wins | def_wins
            winner = jnp.where(
                atk_wins,
                jnp.int32(TEAM_ATK),
                jnp.where(def_wins, jnp.int32(TEAM_DEF), jnp.int32(-1)),
            )

        next_state = EnvState(
            pos=pos_new,
            vel=vel_new,
            theta=theta_new,
            hp=hp_new,
            alive=alive_new,
            team=state.team,
            ammo=ammo,
            fire_cooldown=fire_cd,
            reload_timer=reload_t,
            stance=stance,
            plant_progress=plant_prog,
            defuse_progress=defuse_prog,
            spike_state=spike_state,
            spike_pos=spike_pos,
            spike_carrier=spike_carrier,
            spike_timer=spike_timer,
            max_plant_prog=max_plant_prog_new,
            max_defuse_prog=max_defuse_prog_new,
            shot_fired=can_shoot,
            shot_end=shot_end,
            shot_hit=hit_valid,
            footstep_emitted=footstep_emitted,
            reload_started=want_reload,
            spike_audio_pos=spike_audio_pos,
            spike_audio_active=spike_audio_active,
            step=step_new,
            done=done_new,
            winner=winner,
            kills=kills_new,
        )

        obs, sees_enemy = self._compute_obs_and_sight(next_state)

        # --- 7. Rewards ---
        rewards = jnp.zeros((n,), dtype=jnp.float32)

        # Combat shaping
        rewards = rewards + cfg.damage_dealt_scale * (dmg_dealt / cfg.max_hp)
        rewards = rewards - cfg.damage_taken_scale * (actual_dmg_received / cfg.max_hp)
        rewards = rewards + cfg.kill_reward * kills_this_tick.astype(jnp.float32)
        rewards = rewards + cfg.death_penalty * died_now.astype(jnp.float32)

        # Sight nudge & anti-stalling step penalty (for alive agents only)
        rewards = rewards + jnp.where(sees_enemy, cfg.enemy_sight_bonus, 0.0)
        rewards = rewards + jnp.where(alive_prev, cfg.step_penalty, 0.0)

        # Objective rewards
        if cfg.mode == "spike":
            # Non-exploitable high-water-mark progress shaping for planter / defuser
            plant_step_bonus = cfg.plant_progress_reward * (
                plant_prog_gain.astype(jnp.float32) / float(max(cfg.plant_ticks, 1))
            )
            defuse_step_bonus = cfg.defuse_progress_reward * (
                defuse_prog_gain.astype(jnp.float32) / float(max(cfg.defuse_ticks, 1))
            )
            rewards = rewards + jnp.where(can_plant & alive_new, plant_step_bonus, 0.0)
            rewards = rewards + jnp.where(can_defuse & alive_new, defuse_step_bonus, 0.0)

            rewards = rewards + jnp.where(planter_mask, cfg.plant_reward, 0.0)
            atk_other_plant = planted_now & (state.team == TEAM_ATK) & (~planter_mask)
            rewards = rewards + jnp.where(atk_other_plant, cfg.plant_team_reward, 0.0)
            rewards = rewards + jnp.where(defuser_mask & defused_now, cfg.defuse_reward, 0.0)

        # Terminal round win / loss / draw
        is_winner = done_new & (winner >= 0) & (state.team == winner)
        is_loser = done_new & (winner >= 0) & (state.team != winner)
        is_draw = done_new & (winner < 0)
        rewards = rewards + jnp.where(is_winner, cfg.win_reward, 0.0)
        rewards = rewards + jnp.where(is_loser, cfg.loss_reward, 0.0)
        rewards = rewards + jnp.where(is_draw, cfg.draw_reward, 0.0)

        info = {
            "winner": winner,
            "atk_win": (done_new & (winner == TEAM_ATK)).astype(jnp.float32),
            "def_win": (done_new & (winner == TEAM_DEF)).astype(jnp.float32),
            "draw": (done_new & (winner < 0)).astype(jnp.float32),
            "total_kills": jnp.sum(kills_this_tick).astype(jnp.float32),
            "total_damage": jnp.sum(dmg_dealt).astype(jnp.float32),
            "spike_planted": planted_now.astype(jnp.float32),
            "spike_defused": defused_now.astype(jnp.float32),
            "episode_length": step_new.astype(jnp.float32),
        }

        return obs, next_state, rewards, done_new, info

    def step(
        self,
        key: jax.Array,
        state: EnvState,
        actions: jnp.ndarray,
    ) -> Tuple[jnp.ndarray, EnvState, jnp.ndarray, jnp.ndarray, Dict[str, Any]]:
        """Auto-resetting step suitable for vectorized `jax.lax.scan` RL rollouts."""
        k_step, k_reset = jax.random.split(key)
        obs_step, state_step, rewards, done, info = self.step_env(k_step, state, actions)
        obs_reset, state_reset = self.reset(k_reset)

        obs = jnp.where(done, obs_reset, obs_step)
        next_state = jax.tree_util.tree_map(
            lambda r, s: jnp.where(done, r, s), state_reset, state_step
        )
        return obs, next_state, rewards, done, info


def make_env(stage: str = "1v1", **overrides: Any) -> SabroviusEnv:
    """Create a pre-configured SabroviusEnv for curriculum stage '1v1', '2v2', or '5v5'."""
    presets: Dict[str, Dict[str, Any]] = {
        "1v1": dict(
            team_size=1,
            mode="deathmatch",
            map_name="duel_1v1",
            max_steps=250,
            step_penalty=-0.001,
            enemy_sight_bonus=0.002,
        ),
        "2v2": dict(
            team_size=2,
            mode="spike",
            map_name="spike_2v2",
            max_steps=400,
            spike_fuse_ticks=160,
            plant_ticks=25,
            defuse_ticks=35,
            step_penalty=-0.0004,
            enemy_sight_bonus=0.0005,
        ),
        "5v5": dict(
            team_size=5,
            mode="spike",
            map_name="tactical_5v5",
            max_steps=600,
            spike_fuse_ticks=200,
            plant_ticks=30,
            defuse_ticks=40,
            step_penalty=-0.0002,
            enemy_sight_bonus=0.0005,
        ),
    }
    if stage not in presets:
        raise ValueError(f"Unknown stage '{stage}'. Choose from {sorted(presets.keys())}.")
    params = {**presets[stage], **overrides}
    return SabroviusEnv(EnvConfig(**params))

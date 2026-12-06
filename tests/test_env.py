"""Unit tests for Sabrovius pure-JAX 2D environment mechanics."""

import math

import jax
import jax.numpy as jnp
import pytest

from sabrovius.env.core import (
    ACTION_DIMS,
    OBS_DIM,
    SPIKE_CARRIED,
    SPIKE_DEFUSED,
    SPIKE_DETONATED,
    SPIKE_DROPPED,
    SPIKE_PLANTED,
    TEAM_ATK,
    TEAM_DEF,
    EnvConfig,
    SabroviusEnv,
    make_env,
)
from sabrovius.env.maps import MAPS, get_map
from sabrovius.env.raycast import cast_wall_ray_dda, ray_circle_intersect


@pytest.mark.parametrize("map_name", list(MAPS.keys()))
def test_all_maps_parse_cleanly(map_name):
    m = get_map(map_name)
    assert m.grid.shape == (m.height, m.width)
    assert m.atk_spawns.shape[0] >= 1
    assert m.def_spawns.shape[0] >= 1


def test_dda_raycast_exact_distance():
    # 5x5 room with border walls; open interior is x in [1, 4], y in [1, 4]
    walls = jnp.ones((5, 5), dtype=jnp.bool_)
    walls = walls.at[1:4, 1:4].set(False)

    # Origin (2.5, 2.5) pointing +x hits wall at x = 4.0 -> distance 1.5
    d_east = cast_wall_ray_dda(walls, jnp.float32(2.5), jnp.float32(2.5), jnp.float32(1.0), jnp.float32(0.0), 10.0)
    assert float(d_east) == pytest.approx(1.5, abs=1e-4)

    # Pointing -y hits wall at y = 1.0 -> distance 1.5
    d_north = cast_wall_ray_dda(walls, jnp.float32(2.5), jnp.float32(2.5), jnp.float32(0.0), jnp.float32(-1.0), 10.0)
    assert float(d_north) == pytest.approx(1.5, abs=1e-4)

    # 45-degree diagonal hits corner at (4.0, 4.0) -> distance 1.5 * sqrt(2)
    inv_s2 = jnp.float32(1.0 / math.sqrt(2.0))
    d_diag = cast_wall_ray_dda(walls, jnp.float32(2.5), jnp.float32(2.5), inv_s2, inv_s2, 10.0)
    assert float(d_diag) == pytest.approx(1.5 * math.sqrt(2.0), abs=1e-3)


def test_ray_circle_intersect():
    d = ray_circle_intersect(
        jnp.float32(0.0),
        jnp.float32(0.0),
        jnp.float32(1.0),
        jnp.float32(0.0),
        jnp.float32(5.0),
        jnp.float32(0.0),
        radius=0.5,
        max_dist=10.0,
    )
    assert float(d) == pytest.approx(4.5, abs=1e-4)

    miss = ray_circle_intersect(
        jnp.float32(0.0),
        jnp.float32(0.0),
        jnp.float32(0.0),
        jnp.float32(1.0),
        jnp.float32(5.0),
        jnp.float32(0.0),
        radius=0.5,
        max_dist=10.0,
    )
    assert float(miss) > 10.0


@pytest.mark.parametrize("stage,expected_agents", [("1v1", 2), ("2v2", 4), ("5v5", 10)])
def test_obs_shape_invariant_and_jit_vmap(stage, expected_agents):
    """Observation size MUST be identical across 1v1, 2v2, and 5v5 for curriculum transfer."""
    env = make_env(stage)
    assert env.num_agents == expected_agents

    batch = 8
    keys = jax.random.split(jax.random.PRNGKey(0), batch)
    obs, state = jax.jit(jax.vmap(env.reset))(keys)
    assert obs.shape == (batch, expected_agents, OBS_DIM)
    assert not bool(jnp.any(jnp.isnan(obs)))

    actions = jnp.ones((batch, expected_agents, len(ACTION_DIMS)), dtype=jnp.int32)
    step_keys = jax.random.split(jax.random.PRNGKey(1), batch)
    next_obs, next_state, rewards, done, info = jax.jit(jax.vmap(env.step))(
        step_keys, state, actions
    )
    assert next_obs.shape == (batch, expected_agents, OBS_DIM)
    assert rewards.shape == (batch, expected_agents)
    assert done.shape == (batch,)
    assert not bool(jnp.any(jnp.isnan(next_obs)))
    assert not bool(jnp.any(jnp.isnan(rewards)))


def test_hitscan_kill_and_footstep_hearing():
    """Verify stationary shooting deals damage/kills and running vs walking affects hearing."""
    env = SabroviusEnv(
        EnvConfig(
            team_size=1,
            mode="deathmatch",
            map_name="duel_1v1",
            base_spread_deg=0.0,
            move_spread_deg=0.0,
            fire_cooldown_ticks=0,
            bullet_damage=50.0,
        )
    )
    _, state = env.reset(jax.random.PRNGKey(7))
    # Place ATK at (3.5, 1.5) facing east (0 rad), DEF at (6.5, 1.5) facing west (pi rad)
    # Row y=1 in duel_1v1 is completely open floor!
    state = state._replace(
        pos=jnp.array([[3.5, 1.5], [6.5, 1.5]], dtype=jnp.float32),
        theta=jnp.array([0.0, math.pi], dtype=jnp.float32),
    )

    # Tick 1: ATK shoots, DEF walks forward silently (stance=1)
    actions = jnp.array(
        [
            [1, 1, 2, 1, 1],  # ATK: stay, shoot, walk
            [2, 1, 2, 0, 1],  # DEF: forward, no shoot, WALK (silent!)
        ],
        dtype=jnp.int32,
    )
    obs1, state1, rew1, done1, _ = env.step_env(jax.random.PRNGKey(8), state, actions)
    assert bool(state1.shot_fired[0])
    assert bool(state1.shot_hit[0])
    assert float(state1.hp[1]) == pytest.approx(50.0)
    assert not bool(state1.footstep_emitted[1])  # Walking is silent!
    assert not bool(done1)

    # DEF should hear ATK's gunshot straight ahead (gunshot channel starts at 165+20+8 = 193)
    gun_bins_def = obs1[1, 165 + 20 + 8 : 165 + 20 + 16]
    assert float(gun_bins_def[0]) > 0.5  # Sector 0 = straight ahead

    # Tick 2: ATK shoots again -> lethal kill -> ATK wins!
    actions2 = jnp.array(
        [
            [1, 1, 2, 1, 1],
            [2, 1, 2, 0, 0],  # DEF runs -> emits footstep
        ],
        dtype=jnp.int32,
    )
    _, state2, rew2, done2, _ = env.step_env(jax.random.PRNGKey(9), state1, actions2)
    assert bool(done2)
    assert int(state2.winner) == TEAM_ATK
    assert not bool(state2.alive[1])
    assert float(rew2[0]) > 1.0  # Win + kill + damage


def test_spike_plant_and_defuse_cycle():
    """Verify full 2v2 spike plant -> defuse win condition."""
    env = SabroviusEnv(
        EnvConfig(
            team_size=2,
            mode="spike",
            map_name="spike_2v2",
            plant_ticks=3,
            defuse_ticks=3,
            spike_fuse_ticks=20,
        )
    )
    _, state = env.reset(jax.random.PRNGKey(11))
    # Place ATK 0 (spike carrier) on Site A tile (4.5, 1.5); DEF 2 nearby at (5.0, 1.5)
    state = state._replace(
        pos=jnp.array([[4.5, 1.5], [3.5, 1.5], [5.0, 1.5], [16.5, 1.5]], dtype=jnp.float32),
        spike_state=jnp.int32(SPIKE_CARRIED),
        spike_carrier=jnp.int32(0),
        spike_pos=jnp.array([4.5, 1.5], dtype=jnp.float32),
    )

    # Plant for 3 ticks (stay + interact)
    plant_actions = jnp.array(
        [
            [1, 1, 2, 3, 0],  # ATK 0 plants
            [1, 1, 2, 0, 0],
            [1, 1, 2, 0, 0],
            [1, 1, 2, 0, 0],
        ],
        dtype=jnp.int32,
    )
    # Plant for 1 tick -> cancel -> plant again should NOT double-count progress reward!
    _, state_p1, rew_p1, _, _ = env.step_env(jax.random.PRNGKey(18), state, plant_actions)
    idle_actions = jnp.array([[1, 1, 2, 0, 0]] * 4, dtype=jnp.int32)
    _, state_cancel, _, _, _ = env.step_env(jax.random.PRNGKey(19), state_p1, idle_actions)
    _, state_retry, rew_retry, _, _ = env.step_env(jax.random.PRNGKey(20), state_cancel, plant_actions)
    assert float(rew_p1[0]) > 0.05          # First tick of progress earned shaping bonus
    assert float(rew_retry[0]) < 0.01       # Re-doing tick 1 earns NO duplicate shaping bonus

    # Complete remaining 2 ticks of plant
    state = state_retry
    for t in range(2):
        _, state, rew, done, info = env.step_env(jax.random.PRNGKey(21 + t), state, plant_actions)
    assert int(state.spike_state) == SPIKE_PLANTED
    assert float(info["spike_planted"]) == 1.0
    assert not bool(done)

    # DEF 2 defuses for 3 ticks
    defuse_actions = jnp.array(
        [
            [1, 1, 2, 0, 0],
            [1, 1, 2, 0, 0],
            [1, 1, 2, 3, 0],  # DEF 2 defuses
            [1, 1, 2, 0, 0],
        ],
        dtype=jnp.int32,
    )
    for t in range(3):
        _, state, rew, done, info = env.step_env(jax.random.PRNGKey(40 + t), state, defuse_actions)
    assert int(state.spike_state) == SPIKE_DEFUSED
    assert bool(done)
    assert int(state.winner) == TEAM_DEF
    assert float(info["spike_defused"]) == 1.0

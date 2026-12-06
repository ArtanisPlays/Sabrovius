"""Pure-JAX PPO + GRU Self-Play trainer for Sabrovius (CPU, GPU, and multi-core TPU).

Architecture highlights:
  - Entire rollout + GAE + PPO minibatch updates live inside `jax.jit` / `jax.pmap`.
  - Parameter sharing across all agents (ATK & DEF share one policy; team role is in obs).
  - Optional historical opponent pool (Fictitious Self-Play) with zero recompilation.
  - Warm-start support (`init_checkpoint`) to carry weights 1v1 -> 2v2 -> 5v5.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

import flax
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax

from sabrovius.env.core import (
    ACTION_DIMS,
    NUM_ACTION_HEADS,
    OBS_DIM,
    SabroviusEnv,
    make_env,
)
from sabrovius.train.network import (
    ActorCriticRNN,
    ScannedRNN,
    evaluate_actions,
    load_checkpoint,
    sample_actions_and_log_prob,
    save_checkpoint,
)


@dataclass
class TrainConfig:
    """Hyperparameters for PPO-GRU self-play training."""

    stage: str = "1v1"
    total_timesteps: int = 2_000_000   # Total environment steps (across all parallel envs)
    num_envs: int = 64                 # Must be divisible by jax.local_device_count()
    num_steps: int = 64                # Rollout horizon per PPO update
    updates_per_chunk: int = 10        # Number of JIT-scanned updates between Python logs

    # Network & Optimization
    hidden_dim: int = 192
    lr: float = 3e-4
    anneal_lr: bool = True
    num_epochs: int = 4
    num_minibatches: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.015
    max_grad_norm: float = 0.5

    # Historical opponent pool (Fictitious Self-Play)
    use_opponent_pool: bool = False
    pool_max_size: int = 16
    pool_env_fraction: float = 0.25    # Fraction of envs playing against historical snapshot
    pool_snapshot_every_chunks: int = 2

    # Checkpointing & Curriculum Warm-Start
    seed: int = 42
    init_checkpoint: Optional[str] = None
    save_dir: str = "runs/sabrovius"
    save_every_chunks: int = 5


class Transition(NamedTuple):
    prev_done: jnp.ndarray   # (B,) bool - reset RNN before encoding obs
    step_done: jnp.ndarray   # (B,) bool - episode ended after this step (GAE cutoff)
    obs: jnp.ndarray         # (B, OBS_DIM)
    action: jnp.ndarray      # (B, NUM_ACTION_HEADS) int32
    value: jnp.ndarray       # (B,)
    reward: jnp.ndarray      # (B,)
    log_prob: jnp.ndarray    # (B,)
    alive: jnp.ndarray       # (B,) bool - agent was alive when selecting action
    # Scalar per-env metrics summed across envs
    ep_count: jnp.ndarray    # ()
    atk_wins: jnp.ndarray    # ()
    def_wins: jnp.ndarray    # ()
    draws: jnp.ndarray       # ()
    kills: jnp.ndarray       # ()
    damage: jnp.ndarray      # ()
    plants: jnp.ndarray      # ()
    defuses: jnp.ndarray     # ()
    ep_len_sum: jnp.ndarray  # ()


def _build_chunk_runner(
    env: SabroviusEnv,
    network: ActorCriticRNN,
    cfg: TrainConfig,
    envs_per_dev: int,
    use_pmap: bool,
) -> Callable:
    """Compile a pure-JAX chunk runner executing `cfg.updates_per_chunk` PPO updates."""
    num_agents = env.num_agents
    batch_agents = envs_per_dev * num_agents
    num_minibatches = cfg.num_minibatches
    if batch_agents % num_minibatches != 0:
        raise ValueError(
            f"envs_per_dev * num_agents ({batch_agents}) must be divisible by "
            f"num_minibatches ({num_minibatches})."
        )
    mb_size = batch_agents // num_minibatches
    use_pool = cfg.use_opponent_pool

    def single_update(runner_state, _):
        (
            train_state,
            env_state,
            last_obs,
            last_done,
            hstate_main,
            hstate_opp,
            opp_params,
            opp_mask,
            rng,
        ) = runner_state

        init_hstate_main = hstate_main
        opp_mask_flat = opp_mask.reshape((batch_agents,))

        # --- 1. Rollout Collection (lax.scan over cfg.num_steps) ---
        def env_step_fn(carry, _):
            e_state, l_obs, l_done, h_main, h_opp, step_rng = carry
            step_rng, k_act, k_opp, k_env = jax.random.split(step_rng, 4)

            alive_before = e_state.alive.reshape((batch_agents,))
            obs_flat = l_obs.reshape((1, batch_agents, OBS_DIM))
            prev_done_flat = jnp.broadcast_to(l_done[:, None], (envs_per_dev, num_agents)).reshape(
                (1, batch_agents)
            )

            h_main_next, logits_main, value_main = network.apply(
                train_state.params, h_main, (obs_flat, prev_done_flat)
            )
            logits_main = jax.tree_util.tree_map(lambda x: x[0], logits_main)
            value_main = value_main[0]
            act_main, log_prob_main = sample_actions_and_log_prob(k_act, logits_main)

            if use_pool:
                h_opp_next, logits_opp, _ = network.apply(
                    opp_params, h_opp, (obs_flat, prev_done_flat)
                )
                logits_opp = jax.tree_util.tree_map(lambda x: x[0], logits_opp)
                act_opp, _ = sample_actions_and_log_prob(k_opp, logits_opp)
                actions_flat = jnp.where(opp_mask_flat[:, None], act_opp, act_main)
            else:
                h_opp_next = h_opp
                actions_flat = act_main

            actions_env = actions_flat.reshape((envs_per_dev, num_agents, NUM_ACTION_HEADS))
            env_keys = jax.random.split(k_env, envs_per_dev)
            next_obs, next_state, rewards, done_env, info = jax.vmap(env.step)(
                env_keys, e_state, actions_env
            )

            step_done_flat = jnp.broadcast_to(
                done_env[:, None], (envs_per_dev, num_agents)
            ).reshape((batch_agents,))

            done_f = done_env.astype(jnp.float32)
            transition = Transition(
                prev_done=prev_done_flat[0],
                step_done=step_done_flat,
                obs=obs_flat[0],
                action=actions_flat,
                value=value_main,
                reward=rewards.reshape((batch_agents,)),
                log_prob=log_prob_main,
                alive=alive_before,
                ep_count=jnp.sum(done_f),
                atk_wins=jnp.sum(info["atk_win"]),
                def_wins=jnp.sum(info["def_win"]),
                draws=jnp.sum(info["draw"]),
                kills=jnp.sum(info["total_kills"]),
                damage=jnp.sum(info["total_damage"]),
                plants=jnp.sum(info["spike_planted"]),
                defuses=jnp.sum(info["spike_defused"]),
                ep_len_sum=jnp.sum(info["episode_length"] * done_f),
            )
            next_carry = (next_state, next_obs, done_env, h_main_next, h_opp_next, step_rng)
            return next_carry, transition

        (
            env_state,
            last_obs,
            last_done,
            hstate_main,
            hstate_opp,
            rng,
        ), traj = jax.lax.scan(
            env_step_fn,
            (env_state, last_obs, last_done, hstate_main, hstate_opp, rng),
            None,
            length=cfg.num_steps,
        )

        # --- 2. GAE Advantage & Return Calculation ---
        last_obs_flat = last_obs.reshape((1, batch_agents, OBS_DIM))
        last_done_flat = jnp.broadcast_to(last_done[:, None], (envs_per_dev, num_agents)).reshape(
            (1, batch_agents)
        )
        _, _, last_val = network.apply(
            train_state.params, hstate_main, (last_obs_flat, last_done_flat)
        )
        last_val = last_val[0]

        def gae_step(carry, transition: Transition):
            gae, next_val = carry
            not_done = 1.0 - transition.step_done.astype(jnp.float32)
            delta = transition.reward + cfg.gamma * next_val * not_done - transition.value
            gae = delta + cfg.gamma * cfg.gae_lambda * not_done * gae
            return (gae, transition.value), gae

        _, advantages = jax.lax.scan(
            gae_step,
            (jnp.zeros((batch_agents,), dtype=jnp.float32), last_val),
            traj,
            reverse=True,
            unroll=8,
        )
        targets = advantages + traj.value

        # --- 3. PPO Minibatch Updates ---
        def ppo_epoch(epoch_carry, _):
            t_state, ep_rng = epoch_carry
            ep_rng, k_perm = jax.random.split(ep_rng)
            perm = jax.random.permutation(k_perm, batch_agents)

            # Reorder along batch dim B while preserving time dim T
            init_h_shuf = init_hstate_main[perm].reshape((num_minibatches, mb_size, cfg.hidden_dim))
            opp_m_shuf = opp_mask_flat[perm].reshape((num_minibatches, mb_size))
            adv_shuf = advantages[:, perm].reshape((cfg.num_steps, num_minibatches, mb_size))
            tgt_shuf = targets[:, perm].reshape((cfg.num_steps, num_minibatches, mb_size))
            adv_shuf = jnp.swapaxes(adv_shuf, 0, 1)  # (M, T, mb_size)
            tgt_shuf = jnp.swapaxes(tgt_shuf, 0, 1)

            def reshape_traj_field(arr):
                if arr.ndim == 1:
                    return arr  # scalar metric per step (unused in loss)
                # arr shape: (T, B, ...) -> (M, T, mb_size, ...)
                permuted = jnp.take(arr, perm, axis=1)
                new_shape = (cfg.num_steps, num_minibatches, mb_size) + arr.shape[2:]
                return jnp.swapaxes(permuted.reshape(new_shape), 0, 1)

            mb_obs = reshape_traj_field(traj.obs)
            mb_prev_done = reshape_traj_field(traj.prev_done)
            mb_action = reshape_traj_field(traj.action)
            mb_old_val = reshape_traj_field(traj.value)
            mb_old_lp = reshape_traj_field(traj.log_prob)
            mb_alive = reshape_traj_field(traj.alive)

            minibatches = (
                init_h_shuf,
                opp_m_shuf,
                mb_obs,
                mb_prev_done,
                mb_action,
                mb_old_val,
                mb_old_lp,
                mb_alive,
                adv_shuf,
                tgt_shuf,
            )

            def update_minibatch(cur_state: TrainState, mb):
                (
                    h0,
                    o_mask,
                    obs_mb,
                    pdone_mb,
                    act_mb,
                    old_val_mb,
                    old_lp_mb,
                    alive_mb,
                    adv_mb,
                    tgt_mb,
                ) = mb

                def loss_fn(params):
                    _, logits_mb, val_mb = network.apply(params, h0, (obs_mb, pdone_mb))
                    log_prob, entropy = evaluate_actions(logits_mb, act_mb)

                    train_agent_mask = (~o_mask)[None, :]  # (1, mb_size)
                    actor_mask = (train_agent_mask & alive_mb).astype(jnp.float32)
                    critic_mask = train_agent_mask.astype(jnp.float32)

                    actor_denom = jnp.maximum(jnp.sum(actor_mask), 1.0)
                    critic_denom = jnp.maximum(jnp.sum(critic_mask), 1.0)

                    # Masked advantage normalization
                    adv_mean = jnp.sum(adv_mb * actor_mask) / actor_denom
                    adv_var = jnp.sum(((adv_mb - adv_mean) ** 2) * actor_mask) / actor_denom
                    norm_adv = (adv_mb - adv_mean) / jnp.sqrt(adv_var + 1e-8)

                    # Clipped policy objective
                    log_ratio = jnp.clip(log_prob - old_lp_mb, -10.0, 10.0)
                    ratio = jnp.exp(log_ratio)
                    pg_loss1 = -norm_adv * ratio
                    pg_loss2 = -norm_adv * jnp.clip(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
                    pg_loss = jnp.sum(jnp.maximum(pg_loss1, pg_loss2) * actor_mask) / actor_denom

                    # Clipped value loss
                    val_clipped = old_val_mb + jnp.clip(
                        val_mb - old_val_mb, -cfg.clip_eps, cfg.clip_eps
                    )
                    vf_loss1 = (val_mb - tgt_mb) ** 2
                    vf_loss2 = (val_clipped - tgt_mb) ** 2
                    vf_loss = 0.5 * jnp.sum(jnp.maximum(vf_loss1, vf_loss2) * critic_mask) / critic_denom

                    ent_mean = jnp.sum(entropy * actor_mask) / actor_denom
                    total_loss = pg_loss + cfg.vf_coef * vf_loss - cfg.ent_coef * ent_mean
                    return total_loss, (pg_loss, vf_loss, ent_mean)

                (_, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(cur_state.params)
                if use_pmap:
                    grads = jax.lax.pmean(grads, axis_name="devices")
                    aux = jax.lax.pmean(aux, axis_name="devices")
                cur_state = cur_state.apply_gradients(grads=grads)
                return cur_state, aux

            t_state, losses = jax.lax.scan(update_minibatch, t_state, minibatches)
            return (t_state, ep_rng), losses

        (train_state, rng), losses = jax.lax.scan(
            ppo_epoch, (train_state, rng), None, length=cfg.num_epochs
        )
        pg_loss, vf_loss, ent_mean = jax.tree_util.tree_map(jnp.mean, losses)

        metrics = {
            "ep_count": jnp.sum(traj.ep_count),
            "atk_wins": jnp.sum(traj.atk_wins),
            "def_wins": jnp.sum(traj.def_wins),
            "draws": jnp.sum(traj.draws),
            "kills": jnp.sum(traj.kills),
            "damage": jnp.sum(traj.damage),
            "plants": jnp.sum(traj.plants),
            "defuses": jnp.sum(traj.defuses),
            "ep_len_sum": jnp.sum(traj.ep_len_sum),
            "mean_reward": jnp.mean(traj.reward),
            "pg_loss": pg_loss,
            "vf_loss": vf_loss,
            "entropy": ent_mean,
        }

        next_runner_state = (
            train_state,
            env_state,
            last_obs,
            last_done,
            hstate_main,
            hstate_opp,
            opp_params,
            opp_mask,
            rng,
        )
        return next_runner_state, metrics

    def run_chunk(runner_state):
        runner_state, chunk_metrics = jax.lax.scan(
            single_update, runner_state, None, length=cfg.updates_per_chunk
        )
        summed = {
            k: jnp.sum(chunk_metrics[k])
            for k in (
                "ep_count",
                "atk_wins",
                "def_wins",
                "draws",
                "kills",
                "damage",
                "plants",
                "defuses",
                "ep_len_sum",
            )
        }
        averaged = {
            k: jnp.mean(chunk_metrics[k])
            for k in ("mean_reward", "pg_loss", "vf_loss", "entropy")
        }
        out_metrics = {**summed, **averaged}
        if use_pmap:
            summed_sync = jax.lax.psum(summed, axis_name="devices")
            averaged_sync = jax.lax.pmean(averaged, axis_name="devices")
            out_metrics = {**summed_sync, **averaged_sync}
        return runner_state, out_metrics

    if use_pmap:
        return jax.pmap(run_chunk, axis_name="devices")
    return jax.jit(run_chunk)


def _sample_opp_mask(
    rng_np: np.random.Generator,
    envs_per_dev: int,
    team_size: int,
    use_pool: bool,
    pool_env_fraction: float,
) -> np.ndarray:
    """Create a (envs_per_dev, 2*team_size) bool mask assigning historical opponents."""
    mask = np.zeros((envs_per_dev, 2 * team_size), dtype=bool)
    if not use_pool or pool_env_fraction <= 0.0:
        return mask
    num_pool_envs = max(1, int(round(envs_per_dev * pool_env_fraction)))
    num_pool_envs = min(num_pool_envs, envs_per_dev)
    # In half of pool envs, opponent plays DEF; in the other half, opponent plays ATK.
    for e in range(num_pool_envs):
        if rng_np.random() < 0.5:
            mask[e, team_size:] = True
        else:
            mask[e, :team_size] = True
    return mask


def train_sabrovius(
    cfg: TrainConfig,
    env: SabroviusEnv | None = None,
    verbose: bool = True,
) -> Tuple[Any, List[Dict[str, float]]]:
    """Run PPO-GRU self-play training and return `(trained_params, history)`."""
    env = env or make_env(cfg.stage)
    devices = jax.local_devices()
    num_devices = len(devices)
    use_pmap = num_devices > 1

    if cfg.num_envs % num_devices != 0:
        raise ValueError(
            f"num_envs ({cfg.num_envs}) must be divisible by local_device_count ({num_devices})."
        )
    envs_per_dev = cfg.num_envs // num_devices
    num_agents = env.num_agents
    batch_agents = envs_per_dev * num_agents

    steps_per_update = cfg.num_envs * cfg.num_steps
    total_updates = max(1, cfg.total_timesteps // steps_per_update)
    num_chunks = max(1, (total_updates + cfg.updates_per_chunk - 1) // cfg.updates_per_chunk)
    actual_updates = num_chunks * cfg.updates_per_chunk

    network = ActorCriticRNN(action_dims=ACTION_DIMS, hidden_dim=cfg.hidden_dim)

    rng = jax.random.PRNGKey(cfg.seed)
    rng, k_init = jax.random.split(rng)
    init_obs = jnp.zeros((1, batch_agents, OBS_DIM), dtype=jnp.float32)
    init_done = jnp.zeros((1, batch_agents), dtype=jnp.bool_)
    init_h = ScannedRNN.initialize_carry(batch_agents, cfg.hidden_dim)
    params = network.init(k_init, init_h, (init_obs, init_done))

    # Optional curriculum warm-start (e.g., 1v1 -> 2v2 -> 5v5)
    if cfg.init_checkpoint is not None:
        params = load_checkpoint(cfg.init_checkpoint, params)
        if verbose:
            print(f"[Sabrovius] Loaded warm-start weights from: {cfg.init_checkpoint}")

    total_grad_steps = actual_updates * cfg.num_epochs * cfg.num_minibatches
    if cfg.anneal_lr:
        schedule = optax.linear_schedule(
            init_value=cfg.lr, end_value=cfg.lr * 0.05, transition_steps=max(total_grad_steps, 1)
        )
    else:
        schedule = cfg.lr

    tx = optax.chain(
        optax.clip_by_global_norm(cfg.max_grad_norm),
        optax.adam(learning_rate=schedule, eps=1e-5),
    )
    train_state = TrainState.create(apply_fn=network.apply, params=params, tx=tx)

    # Initialize vectorized environments
    rng, k_env_reset = jax.random.split(rng)
    reset_keys = jax.random.split(k_env_reset, cfg.num_envs)
    if use_pmap:
        reset_keys_dev = reset_keys.reshape((num_devices, envs_per_dev, 2))
        last_obs, env_state = jax.pmap(jax.vmap(env.reset))(reset_keys_dev)
        last_done = jnp.zeros((num_devices, envs_per_dev), dtype=jnp.bool_)
        hstate_main = jnp.zeros((num_devices, batch_agents, cfg.hidden_dim), dtype=jnp.float32)
        hstate_opp = jnp.zeros((num_devices, batch_agents, cfg.hidden_dim), dtype=jnp.float32)
        train_state = flax.jax_utils.replicate(train_state)
        opp_params = flax.jax_utils.replicate(params)
        rng_run = jax.random.split(rng, num_devices)
    else:
        last_obs, env_state = jax.vmap(env.reset)(reset_keys)
        last_done = jnp.zeros((envs_per_dev,), dtype=jnp.bool_)
        hstate_main = ScannedRNN.initialize_carry(batch_agents, cfg.hidden_dim)
        hstate_opp = ScannedRNN.initialize_carry(batch_agents, cfg.hidden_dim)
        opp_params = params
        rng_run = rng

    np_rng = np.random.default_rng(cfg.seed)
    pool: List[Any] = [jax.device_get(params)]

    def make_opp_mask_array():
        if use_pmap:
            masks = np.stack(
                [
                    _sample_opp_mask(
                        np_rng,
                        envs_per_dev,
                        env.config.team_size,
                        cfg.use_opponent_pool,
                        cfg.pool_env_fraction,
                    )
                    for _ in range(num_devices)
                ],
                axis=0,
            )
            return jnp.asarray(masks)
        return jnp.asarray(
            _sample_opp_mask(
                np_rng,
                envs_per_dev,
                env.config.team_size,
                cfg.use_opponent_pool,
                cfg.pool_env_fraction,
            )
        )

    opp_mask = make_opp_mask_array()
    runner_state = (
        train_state,
        env_state,
        last_obs,
        last_done,
        hstate_main,
        hstate_opp,
        opp_params,
        opp_mask,
        rng_run,
    )

    chunk_fn = _build_chunk_runner(env, network, cfg, envs_per_dev, use_pmap=use_pmap)
    save_dir = Path(cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(
            f"[Sabrovius] Stage={cfg.stage} | Map={env.map.name} | Agents={num_agents} | "
            f"Devices={num_devices} ({devices[0].platform}) | Envs={cfg.num_envs} | "
            f"TargetSteps={actual_updates * steps_per_update:,}"
        )

    history: List[Dict[str, float]] = []
    steps_per_chunk = cfg.updates_per_chunk * steps_per_update
    t_start = time.perf_counter()

    for chunk_idx in range(1, num_chunks + 1):
        t_chunk = time.perf_counter()
        runner_state, raw_metrics = chunk_fn(runner_state)
        jax.block_until_ready(raw_metrics)
        dt = max(time.perf_counter() - t_chunk, 1e-6)

        m = jax.device_get(raw_metrics)
        if use_pmap:
            m = {k: float(v[0]) for k, v in m.items()}
        else:
            m = {k: float(v) for k, v in m.items()}

        eps = max(m["ep_count"], 1.0)
        total_env_steps = chunk_idx * steps_per_chunk
        sps = steps_per_chunk / dt

        row = {
            "chunk": float(chunk_idx),
            "env_steps": float(total_env_steps),
            "sps": float(sps),
            "episodes": m["ep_count"],
            "atk_win_rate": m["atk_wins"] / eps,
            "def_win_rate": m["def_wins"] / eps,
            "draw_rate": m["draws"] / eps,
            "kills_per_ep": m["kills"] / eps,
            "dmg_per_ep": m["damage"] / eps,
            "plants_per_ep": m["plants"] / eps,
            "defuses_per_ep": m["defuses"] / eps,
            "mean_ep_len": m["ep_len_sum"] / eps,
            "mean_reward": m["mean_reward"],
            "pg_loss": m["pg_loss"],
            "vf_loss": m["vf_loss"],
            "entropy": m["entropy"],
        }
        history.append(row)

        if verbose:
            extra = ""
            if env.config.mode == "spike":
                extra = f" | plant={row['plants_per_ep']:.2f} defuse={row['defuses_per_ep']:.2f}"
            print(
                f"chunk {chunk_idx:3d}/{num_chunks} | steps={total_env_steps:9,d} | "
                f"SPS={sps:8.0f} | eps={int(m['ep_count']):4d} | "
                f"ATK={row['atk_win_rate']:.2f} DEF={row['def_win_rate']:.2f} "
                f"DRW={row['draw_rate']:.2f} | K/ep={row['kills_per_ep']:.2f} "
                f"len={row['mean_ep_len']:.1f}{extra} | ent={row['entropy']:.2f}"
            )

        # Update historical opponent pool & swap frozen opponent
        cur_params = (
            flax.jax_utils.unreplicate(runner_state[0].params)
            if use_pmap
            else runner_state[0].params
        )
        if cfg.use_opponent_pool and (chunk_idx % cfg.pool_snapshot_every_chunks == 0):
            pool.append(jax.device_get(cur_params))
            if len(pool) > cfg.pool_max_size:
                pool.pop(0)
            chosen = pool[int(np_rng.integers(0, len(pool)))]
            new_opp_params = flax.jax_utils.replicate(chosen) if use_pmap else chosen
            new_opp_mask = make_opp_mask_array()
            runner_state = (
                runner_state[0],
                runner_state[1],
                runner_state[2],
                runner_state[3],
                runner_state[4],
                runner_state[5],
                new_opp_params,
                new_opp_mask,
                runner_state[8],
            )

        # Periodic checkpoint
        if (chunk_idx % cfg.save_every_chunks == 0) or (chunk_idx == num_chunks):
            ckpt_path = save_dir / f"sabrovius_{cfg.stage}_latest.msgpack"
            save_checkpoint(
                ckpt_path,
                cur_params,
                metadata={
                    "config": asdict(cfg),
                    "env_steps": total_env_steps,
                    "metrics": row,
                },
            )

    final_params = (
        flax.jax_utils.unreplicate(runner_state[0].params)
        if use_pmap
        else runner_state[0].params
    )
    elapsed = time.perf_counter() - t_start
    if verbose:
        print(
            f"[Sabrovius] Finished {actual_updates * steps_per_update:,} env steps in "
            f"{elapsed:.1f}s (avg {(actual_updates * steps_per_update) / max(elapsed, 1e-6):.0f} SPS)."
        )
    return final_params, history

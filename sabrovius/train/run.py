"""CLI entry point for Sabrovius curriculum training (smoke / 1v1 / 2v2 / 5v5)."""

from __future__ import annotations

import argparse
from pathlib import Path

from sabrovius.env.core import make_env
from sabrovius.train.ppo_rnn import TrainConfig, train_sabrovius
from sabrovius.viz.replay import export_html_replay, record_episode

PRESETS = {
    "smoke": dict(
        stage="1v1",
        total_timesteps=16_384,
        num_envs=16,
        num_steps=64,
        updates_per_chunk=4,
        hidden_dim=128,
        num_epochs=2,
        num_minibatches=4,
        use_opponent_pool=False,
        save_dir="runs/smoke_1v1",
    ),
    "1v1": dict(
        stage="1v1",
        total_timesteps=20_000_000,
        num_envs=512,
        num_steps=64,
        updates_per_chunk=20,
        hidden_dim=192,
        num_epochs=4,
        num_minibatches=8,
        use_opponent_pool=False,
        save_dir="runs/stage1_1v1",
    ),
    "2v2": dict(
        stage="2v2",
        total_timesteps=40_000_000,
        num_envs=1024,
        num_steps=64,
        updates_per_chunk=20,
        hidden_dim=192,
        num_epochs=4,
        num_minibatches=8,
        use_opponent_pool=True,
        pool_env_fraction=0.25,
        save_dir="runs/stage2_2v2",
    ),
    "5v5": dict(
        stage="5v5",
        total_timesteps=100_000_000,
        num_envs=1024,
        num_steps=64,
        updates_per_chunk=20,
        hidden_dim=192,
        num_epochs=4,
        num_minibatches=8,
        use_opponent_pool=True,
        pool_env_fraction=0.25,
        save_dir="runs/stage3_5v5",
    ),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Sabrovius MARL agents with Pure-JAX PPO-GRU.")
    p.add_argument("--preset", choices=sorted(PRESETS.keys()), default="smoke")
    p.add_argument("--stage", choices=["1v1", "2v2", "5v5"], default=None)
    p.add_argument("--total-timesteps", type=int, default=None)
    p.add_argument("--num-envs", type=int, default=None)
    p.add_argument("--num-steps", type=int, default=None)
    p.add_argument("--updates-per-chunk", type=int, default=None)
    p.add_argument("--hidden-dim", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--init-checkpoint", type=str, default=None)
    p.add_argument("--save-dir", type=str, default=None)
    p.add_argument("--use-pool", action="store_true", default=None)
    p.add_argument(
        "--export-replay",
        action="store_true",
        help="Export an interactive HTML replay after training finishes.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg_kwargs = dict(PRESETS[args.preset])

    overrides = {
        "stage": args.stage,
        "total_timesteps": args.total_timesteps,
        "num_envs": args.num_envs,
        "num_steps": args.num_steps,
        "updates_per_chunk": args.updates_per_chunk,
        "hidden_dim": args.hidden_dim,
        "lr": args.lr,
        "seed": args.seed,
        "init_checkpoint": args.init_checkpoint,
        "save_dir": args.save_dir,
        "use_opponent_pool": args.use_pool,
    }
    for k, v in overrides.items():
        if v is not None:
            cfg_kwargs[k] = v

    cfg = TrainConfig(**cfg_kwargs)
    env = make_env(cfg.stage)
    params, _ = train_sabrovius(cfg, env=env, verbose=True)

    if args.export_replay:
        replay = record_episode(env, params=params, hidden_dim=cfg.hidden_dim, seed=cfg.seed)
        out = Path(cfg.save_dir) / f"replay_{cfg.stage}.html"
        export_html_replay(replay, out)
        print(f"[Sabrovius] Saved interactive replay to: {out}")


if __name__ == "__main__":
    main()

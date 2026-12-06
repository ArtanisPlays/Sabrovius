"""Smoke tests for PPO-GRU training, curriculum transfer (1v1 -> 2v2), and HTML replay."""

from pathlib import Path

from sabrovius.env.core import make_env
from sabrovius.train.ppo_rnn import TrainConfig, train_sabrovius
from sabrovius.viz.replay import export_html_replay, record_episode


def test_curriculum_transfer_1v1_to_2v2_and_replay(tmp_path: Path):
    """Train 1v1 briefly, save checkpoint, warm-start 2v2 with opponent pool, and export replay."""
    stage1_dir = tmp_path / "stage1"
    cfg1 = TrainConfig(
        stage="1v1",
        total_timesteps=512,
        num_envs=4,
        num_steps=16,
        updates_per_chunk=2,
        hidden_dim=64,
        num_epochs=1,
        num_minibatches=2,
        use_opponent_pool=False,
        save_dir=str(stage1_dir),
        save_every_chunks=1,
        seed=0,
    )
    params1, hist1 = train_sabrovius(cfg1, verbose=False)
    assert len(hist1) >= 1
    ckpt1 = stage1_dir / "sabrovius_1v1_latest.msgpack"
    assert ckpt1.exists()

    # Warm-start Stage 2 (2v2 spike mode + historical opponent pool) from 1v1 weights!
    stage2_dir = tmp_path / "stage2"
    cfg2 = TrainConfig(
        stage="2v2",
        total_timesteps=512,
        num_envs=4,
        num_steps=16,
        updates_per_chunk=2,
        hidden_dim=64,
        num_epochs=1,
        num_minibatches=2,
        use_opponent_pool=True,
        pool_env_fraction=0.5,
        pool_snapshot_every_chunks=1,
        init_checkpoint=str(ckpt1),
        save_dir=str(stage2_dir),
        save_every_chunks=1,
        seed=1,
    )
    params2, hist2 = train_sabrovius(cfg2, verbose=False)
    assert len(hist2) >= 1

    # Export interactive HTML replay for 2v2
    env2 = make_env("2v2", max_steps=40)
    replay = record_episode(env2, params=params2, hidden_dim=64, seed=2)
    assert len(replay["frames"]) >= 2
    html_path = export_html_replay(replay, tmp_path / "replay_2v2.html")
    assert html_path.exists()
    content = html_path.read_text(encoding="utf-8")
    assert "SABROVIUS" in content
    assert "__REPLAY_JSON__" not in content

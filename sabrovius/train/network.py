"""Flax Linen Actor-Critic GRU policy with factorized Multi-Discrete heads.

The input dimension (`OBS_DIM = 225`) and action heads (`ACTION_DIMS = (3, 3, 5, 4, 2)`)
are invariant across 1v1, 2v2, and 5v5, allowing direct weight transfer along the curriculum.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import flax.linen as nn
from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np

from sabrovius.env.core import ACTION_DIMS


class ScannedRNN(nn.Module):
    """GRU cell scanned over time `(T, B, F)` with per-step episode reset masking."""

    hidden_dim: int

    @nn.compact
    def __call__(
        self, carry: jnp.ndarray, x: Tuple[jnp.ndarray, jnp.ndarray]
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Run GRU over time.

        Args:
            carry: (B, hidden_dim) initial hidden state.
            x: tuple of `(ins, resets)` with shapes `(T, B, F)` and `(T, B)`.

        Returns:
            `(final_carry, outputs)` where `outputs` has shape `(T, B, hidden_dim)`.
        """
        ins, resets = x

        def step_fn(cell, h, step_in):
            obs_emb, reset_flag = step_in
            h = jnp.where(reset_flag[:, None], jnp.zeros_like(h), h)
            new_h, y = cell(h, obs_emb)
            return new_h, y

        scan_gru = nn.scan(
            step_fn,
            variable_broadcast="params",
            split_rngs={"params": False},
            in_axes=0,
            out_axes=0,
        )
        gru_cell = nn.GRUCell(features=self.hidden_dim)
        return scan_gru(gru_cell, carry, (ins, resets))

    @staticmethod
    def initialize_carry(batch_size: int, hidden_dim: int) -> jnp.ndarray:
        return jnp.zeros((batch_size, hidden_dim), dtype=jnp.float32)


class ActorCriticRNN(nn.Module):
    """Recurrent Actor-Critic policy with factorized Multi-Discrete action heads."""

    action_dims: Sequence[int] = ACTION_DIMS
    hidden_dim: int = 192

    @nn.compact
    def __call__(
        self,
        hidden: jnp.ndarray,
        x: Tuple[jnp.ndarray, jnp.ndarray],
    ) -> Tuple[jnp.ndarray, Tuple[jnp.ndarray, ...], jnp.ndarray]:
        """Forward pass over `(T, B, obs_dim)`.

        Args:
            hidden: (B, hidden_dim) recurrent carry.
            x: `(obs, dones)` with shapes `(T, B, obs_dim)` and `(T, B)` bool.

        Returns:
            `(new_hidden, logits_tuple, values)` where:
              - `new_hidden`: (B, hidden_dim)
              - `logits_tuple`: tuple of K tensors of shape `(T, B, dim_k)`
              - `values`: (T, B)
        """
        obs, dones = x
        ortho_init = nn.initializers.orthogonal(np.sqrt(2.0))
        small_init = nn.initializers.orthogonal(0.01)
        val_init = nn.initializers.orthogonal(1.0)

        # Observation encoder
        h = nn.Dense(self.hidden_dim, kernel_init=ortho_init)(obs)
        h = nn.LayerNorm()(h)
        h = nn.silu(h)
        h = nn.Dense(self.hidden_dim, kernel_init=ortho_init)(h)
        h = nn.LayerNorm()(h)
        h = nn.silu(h)

        # Temporal memory (GRU) for POMDP peeking, sound tracking, and rotations
        new_hidden, rnn_out = ScannedRNN(self.hidden_dim)(hidden, (h, dones))

        # Actor trunk + factorized heads
        actor_h = nn.Dense(self.hidden_dim, kernel_init=ortho_init)(rnn_out)
        actor_h = nn.silu(actor_h)
        logits_tuple = tuple(
            nn.Dense(dim, kernel_init=small_init, name=f"action_head_{idx}")(actor_h)
            for idx, dim in enumerate(self.action_dims)
        )

        # Critic trunk + scalar value head
        critic_h = nn.Dense(self.hidden_dim, kernel_init=ortho_init)(rnn_out)
        critic_h = nn.silu(critic_h)
        values = nn.Dense(1, kernel_init=val_init, name="value_head")(critic_h).squeeze(-1)

        return new_hidden, logits_tuple, values


def sample_actions_and_log_prob(
    key: jax.Array,
    logits_tuple: Tuple[jnp.ndarray, ...],
    deterministic: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Sample Multi-Discrete actions `(..., K)` and compute joint log-prob `(...)`."""
    keys = jax.random.split(key, len(logits_tuple))
    sampled = []
    total_log_prob = jnp.zeros(logits_tuple[0].shape[:-1], dtype=jnp.float32)

    for k, logits in zip(keys, logits_tuple):
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        if deterministic:
            act = jnp.argmax(logits, axis=-1).astype(jnp.int32)
        else:
            act = jax.random.categorical(k, logits, axis=-1).astype(jnp.int32)
        lp = jnp.take_along_axis(log_probs, act[..., None], axis=-1).squeeze(-1)
        sampled.append(act)
        total_log_prob = total_log_prob + lp

    actions = jnp.stack(sampled, axis=-1)
    return actions, total_log_prob


def evaluate_actions(
    logits_tuple: Tuple[jnp.ndarray, ...],
    actions: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute joint log-prob `(...)` and total entropy `(...)` for given actions `(..., K)`."""
    total_log_prob = jnp.zeros(actions.shape[:-1], dtype=jnp.float32)
    total_entropy = jnp.zeros(actions.shape[:-1], dtype=jnp.float32)

    for idx, logits in enumerate(logits_tuple):
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        probs = jnp.exp(log_probs)
        act = actions[..., idx]
        lp = jnp.take_along_axis(log_probs, act[..., None], axis=-1).squeeze(-1)
        ent = -jnp.sum(probs * log_probs, axis=-1)
        total_log_prob = total_log_prob + lp
        total_entropy = total_entropy + ent

    return total_log_prob, total_entropy


def save_checkpoint(
    path: str | Path,
    params: Any,
    metadata: Dict[str, Any] | None = None,
) -> Path:
    """Save Flax model parameters to a portable msgpack file + JSON metadata."""
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    # Move params to host before serializing
    host_params = jax.device_get(params)
    ckpt_path.write_bytes(serialization.to_bytes(host_params))

    if metadata is not None:
        meta_path = ckpt_path.with_suffix(ckpt_path.suffix + ".json")
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return ckpt_path


def load_checkpoint(path: str | Path, target_params: Any) -> Any:
    """Load Flax model parameters from a msgpack checkpoint into `target_params` structure."""
    ckpt_path = Path(path)
    raw = ckpt_path.read_bytes()
    return serialization.from_bytes(target_params, raw)

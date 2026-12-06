"""Pure-JAX 2D geometry: DDA wall raycasting, ray-circle hits, and circle-grid collision."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp


def cast_wall_ray_dda(
    walls: jnp.ndarray,
    ox: jnp.ndarray,
    oy: jnp.ndarray,
    dx: jnp.ndarray,
    dy: jnp.ndarray,
    max_dist: float,
) -> jnp.ndarray:
    """Cast a single unit-direction ray against a 2D boolean wall grid using exact DDA.

    Args:
        walls: (H, W) bool array where True indicates a solid wall tile.
        ox, oy: Scalar float32 ray origin in tile coordinates.
        dx, dy: Scalar float32 unit direction vector.
        max_dist: Maximum ray distance (Python float, determines static loop bound).

    Returns:
        Scalar float32 distance to the nearest wall hit, clamped to ``max_dist``.
    """
    h, w = walls.shape
    max_steps = int(math.ceil(max_dist * 1.5)) + 2

    ix0 = jnp.floor(ox).astype(jnp.int32)
    iy0 = jnp.floor(oy).astype(jnp.int32)

    eps = jnp.float32(1e-7)
    safe_abs_dx = jnp.maximum(jnp.abs(dx), eps)
    safe_abs_dy = jnp.maximum(jnp.abs(dy), eps)
    delta_x = jnp.float32(1.0) / safe_abs_dx
    delta_y = jnp.float32(1.0) / safe_abs_dy

    step_x = jnp.where(dx >= 0.0, jnp.int32(1), jnp.int32(-1))
    step_y = jnp.where(dy >= 0.0, jnp.int32(1), jnp.int32(-1))

    side_dist_x0 = jnp.where(
        dx >= 0.0,
        (ix0.astype(jnp.float32) + 1.0 - ox) * delta_x,
        (ox - ix0.astype(jnp.float32)) * delta_x,
    )
    side_dist_y0 = jnp.where(
        dy >= 0.0,
        (iy0.astype(jnp.float32) + 1.0 - oy) * delta_y,
        (oy - iy0.astype(jnp.float32)) * delta_y,
    )

    init_carry = (
        ix0,
        iy0,
        side_dist_x0,
        side_dist_y0,
        jnp.bool_(False),
        jnp.float32(max_dist),
    )

    def body_fn(_, carry):
        ix, iy, sdx, sdy, hit, dist = carry
        step_in_x = sdx <= sdy
        t_cross = jnp.where(step_in_x, sdx, sdy)
        ix_next = jnp.where(step_in_x, ix + step_x, ix)
        iy_next = jnp.where(step_in_x, iy, iy + step_y)
        sdx_next = jnp.where(step_in_x, sdx + delta_x, sdx)
        sdy_next = jnp.where(step_in_x, sdy, sdy + delta_y)

        oob = (ix_next < 0) | (ix_next >= w) | (iy_next < 0) | (iy_next >= h)
        cx = jnp.clip(ix_next, 0, w - 1)
        cy = jnp.clip(iy_next, 0, h - 1)
        is_wall = oob | walls[cy, cx]

        new_hit = (~hit) & (is_wall | (t_cross >= max_dist))
        hit_next = hit | new_hit
        dist_next = jnp.where(new_hit, jnp.minimum(t_cross, max_dist), dist)
        return (ix_next, iy_next, sdx_next, sdy_next, hit_next, dist_next)

    _, _, _, _, _, final_dist = jax.lax.fori_loop(0, max_steps, body_fn, init_carry)
    return jnp.clip(final_dist, 0.0, max_dist)


def cast_wall_rays(
    walls: jnp.ndarray,
    ox: jnp.ndarray,
    oy: jnp.ndarray,
    dirs_x: jnp.ndarray,
    dirs_y: jnp.ndarray,
    max_dist: float,
) -> jnp.ndarray:
    """Vectorized DDA wall raycast for a bundle of rays from a single origin.

    Args:
        walls: (H, W) bool array.
        ox, oy: Scalar origin.
        dirs_x, dirs_y: (R,) unit direction components.
        max_dist: Maximum ray range.

    Returns:
        (R,) float32 wall distances.
    """
    return jax.vmap(
        lambda dx, dy: cast_wall_ray_dda(walls, ox, oy, dx, dy, max_dist)
    )(dirs_x, dirs_y)


def ray_circle_intersect(
    ox: jnp.ndarray,
    oy: jnp.ndarray,
    dx: jnp.ndarray,
    dy: jnp.ndarray,
    cx: jnp.ndarray,
    cy: jnp.ndarray,
    radius: float,
    max_dist: float,
) -> jnp.ndarray:
    """Analytical ray-circle intersection supporting arbitrary broadcasting.

    Args:
        ox, oy: Ray origin(s).
        dx, dy: Unit ray direction(s).
        cx, cy: Circle center(s).
        radius: Circle radius.
        max_dist: Maximum hit distance.

    Returns:
        Distance to intersection, or ``max_dist + 1.0`` when missed.
    """
    oc_x = ox - cx
    oc_y = oy - cy
    b = oc_x * dx + oc_y * dy
    c = oc_x * oc_x + oc_y * oc_y - radius * radius
    disc = b * b - c
    sqrt_disc = jnp.sqrt(jnp.maximum(disc, 0.0))

    t1 = -b - sqrt_disc
    t2 = -b + sqrt_disc
    # If origin is outside the circle, t1 >= 0 is the entry point.
    # If origin is inside the circle, t1 < 0 and t2 >= 0 -> distance 0.
    t = jnp.where(t1 >= 0.0, t1, jnp.where(t2 >= 0.0, 0.0, -1.0))
    valid = (disc >= 0.0) & (t >= 0.0) & (t <= max_dist)
    return jnp.where(valid, t, jnp.float32(max_dist + 1.0))


def _push_out_of_walls_once(
    walls: jnp.ndarray,
    px: jnp.ndarray,
    py: jnp.ndarray,
    radius: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Push a circle out of any overlapping wall tiles in its 3x3 neighborhood."""
    h, w = walls.shape
    cx = jnp.floor(px).astype(jnp.int32)
    cy = jnp.floor(py).astype(jnp.int32)
    r_sq = jnp.float32(radius * radius)

    # Unroll 3x3 neighborhood statically for minimal XLA overhead.
    for dy_off in (-1, 0, 1):
        for dx_off in (-1, 0, 1):
            tx = cx + dx_off
            ty = cy + dy_off
            oob = (tx < 0) | (tx >= w) | (ty < 0) | (ty >= h)
            safe_tx = jnp.clip(tx, 0, w - 1)
            safe_ty = jnp.clip(ty, 0, h - 1)
            solid = oob | walls[safe_ty, safe_tx]

            min_x = tx.astype(jnp.float32)
            max_x = min_x + 1.0
            min_y = ty.astype(jnp.float32)
            max_y = min_y + 1.0

            closest_x = jnp.clip(px, min_x, max_x)
            closest_y = jnp.clip(py, min_y, max_y)
            diff_x = px - closest_x
            diff_y = py - closest_y
            dist_sq = diff_x * diff_x + diff_y * diff_y

            penetrating = solid & (dist_sq < r_sq)
            dist = jnp.sqrt(jnp.maximum(dist_sq, 1e-12))
            overlap = jnp.float32(radius) - dist

            # Handle degenerate case where center is inside tile center
            nx = jnp.where(dist_sq > 1e-10, diff_x / dist, jnp.float32(0.0))
            ny = jnp.where(dist_sq > 1e-10, diff_y / dist, jnp.float32(0.0))

            px = jnp.where(penetrating, px + nx * overlap, px)
            py = jnp.where(penetrating, py + ny * overlap, py)

    px = jnp.clip(px, radius, w - radius)
    py = jnp.clip(py, radius, h - radius)
    return px, py


def move_circle_with_walls(
    walls: jnp.ndarray,
    x: jnp.ndarray,
    y: jnp.ndarray,
    dx: jnp.ndarray,
    dy: jnp.ndarray,
    radius: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Move a circular agent by (dx, dy) with smooth wall sliding."""
    # Axis-separated tentative move + circle-AABB relaxation prevents corner snagging.
    px, py = _push_out_of_walls_once(walls, x + dx, y, radius)
    px, py = _push_out_of_walls_once(walls, px, py + dy, radius)
    px, py = _push_out_of_walls_once(walls, px, py, radius)
    return px, py

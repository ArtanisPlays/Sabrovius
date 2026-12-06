"""ASCII map definitions and JAX-ready map loader for Sabrovius.

Tile legend:
    '#' : Wall (solid obstacle, blocks movement, vision, and bullets)
    '.' : Open floor
    'A' : Bomb / Spike Site A
    'B' : Bomb / Spike Site B
    '1' : Attacker spawn (Team 0)
    '2' : Defender spawn (Team 1)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import jax.numpy as jnp
import numpy as np

TILE_EMPTY = 0
TILE_WALL = 1
TILE_SITE_A = 2
TILE_SITE_B = 3
TILE_ATK_SPAWN = 4
TILE_DEF_SPAWN = 5

CHAR_TO_TILE = {
    ".": TILE_EMPTY,
    "#": TILE_WALL,
    "A": TILE_SITE_A,
    "B": TILE_SITE_B,
    "1": TILE_ATK_SPAWN,
    "2": TILE_DEF_SPAWN,
}


@dataclass(frozen=True)
class MapData:
    """Static map arrays compiled once and closed over inside jitted env functions."""

    name: str
    ascii_rows: tuple[str, ...]
    grid: jnp.ndarray          # (H, W) int32
    walls: jnp.ndarray         # (H, W) bool
    site_mask: jnp.ndarray     # (H, W) bool
    atk_spawns: jnp.ndarray    # (K_atk, 2) float32  (x, y)
    def_spawns: jnp.ndarray    # (K_def, 2) float32  (x, y)
    site_centers: jnp.ndarray  # (S, 2) float32      (x, y)
    has_sites: bool
    height: int
    width: int


# Stage 1: Symmetric 1v1 duel arena (17 x 13)
# Features center pillar, side cover walls, and two flanking lanes.
DUEL_1V1_ASCII: List[str] = [
    "#################",
    "#...............#",
    "#..1...###...2..#",
    "#...............#",
    "#....##...##....#",
    "#...............#",
    "#..1...###...2..#",
    "#...............#",
    "#....##...##....#",
    "#...............#",
    "#..1...###...2..#",
    "#...............#",
    "#################",
]

# Stage 2: Compact 2v2 Attacker vs Defender single-site map (21 x 15)
# Attackers (bottom) can push A-Main (left) or Mid-Link (right) onto Site A (top-left).
SPIKE_2V2_ASCII: List[str] = [
    "#####################",
    "#..AAAA.....#...2.2.#",
    "#..AAAA.....#.......#",
    "#..A.#A.............#",
    "#..AAAA.....###.....#",
    "#...........#.......#",
    "#####...#####...###.#",
    "#.......#...........#",
    "#...##..#...##......#",
    "#.......#...........#",
    "#.......###...#######",
    "#...................#",
    "#..1.1..............#",
    "#....1..............#",
    "#####################",
]

# Stage 3: Full 5v5 two-site tactical map (31 x 23)
# Classic 3-lane layout: Site A (top-left), Mid (center), Site B (top-right).
TACTICAL_5V5_ASCII: List[str] = [
    "###############################",
    "#...........#..2.2..#.........#",
    "#..AAAA.....#..2.2..#...BBBB..#",
    "#..AAAA.....#...2...#...BBBB..#",
    "#..A.#A.................B#.B..#",
    "#..AAAA.....###...###...BBBB..#",
    "#...........#.......#.........#",
    "#####...#####.......#####...###",
    "#.......#...............#.....#",
    "#...##..#.....#####.....#..##.#",
    "#.......#...............#.....#",
    "#.......###...........###.....#",
    "#...........#.......#.........#",
    "#....###....#.......#...###...#",
    "#...........#.......#.........#",
    "###...#######.......#######...#",
    "#.............#...#...........#",
    "#....##.......#...#......##...#",
    "#.............................#",
    "#..........1..1..1............#",
    "#...........1...1.............#",
    "#.............................#",
    "###############################",
]

MAPS: Dict[str, List[str]] = {
    "duel_1v1": DUEL_1V1_ASCII,
    "spike_2v2": SPIKE_2V2_ASCII,
    "tactical_5v5": TACTICAL_5V5_ASCII,
}


def parse_ascii_map(name: str, rows: List[str]) -> MapData:
    """Convert an ASCII map list into JAX arrays."""
    if not rows:
        raise ValueError(f"Map '{name}' cannot be empty.")
    width = len(rows[0])
    height = len(rows)
    for idx, row in enumerate(rows):
        if len(row) != width:
            raise ValueError(
                f"Map '{name}' row {idx} has length {len(row)}, expected {width}."
            )

    grid_np = np.zeros((height, width), dtype=np.int32)
    atk_list = []
    def_list = []
    site_a_list = []
    site_b_list = []

    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch not in CHAR_TO_TILE:
                raise ValueError(f"Unknown map tile '{ch}' at ({x}, {y}) in map '{name}'.")
            tile = CHAR_TO_TILE[ch]
            grid_np[y, x] = tile
            cx, cy = x + 0.5, y + 0.5
            if tile == TILE_ATK_SPAWN:
                atk_list.append((cx, cy))
            elif tile == TILE_DEF_SPAWN:
                def_list.append((cx, cy))
            elif tile == TILE_SITE_A:
                site_a_list.append((cx, cy))
            elif tile == TILE_SITE_B:
                site_b_list.append((cx, cy))

    if not atk_list or not def_list:
        raise ValueError(f"Map '{name}' must have at least one '1' (ATK) and '2' (DEF) spawn.")

    sites = []
    if site_a_list:
        sites.append(np.mean(site_a_list, axis=0))
    if site_b_list:
        sites.append(np.mean(site_b_list, axis=0))
    has_sites = len(sites) > 0
    if not sites:
        sites.append(np.array([width * 0.5, height * 0.5], dtype=np.float32))

    grid = jnp.asarray(grid_np, dtype=jnp.int32)
    walls = grid == TILE_WALL
    site_mask = (grid == TILE_SITE_A) | (grid == TILE_SITE_B)

    return MapData(
        name=name,
        ascii_rows=tuple(rows),
        grid=grid,
        walls=walls,
        site_mask=site_mask,
        atk_spawns=jnp.asarray(atk_list, dtype=jnp.float32),
        def_spawns=jnp.asarray(def_list, dtype=jnp.float32),
        site_centers=jnp.asarray(sites, dtype=jnp.float32),
        has_sites=has_sites,
        height=height,
        width=width,
    )


def get_map(name: str) -> MapData:
    """Load one of the built-in Sabrovius maps by name."""
    if name not in MAPS:
        available = ", ".join(sorted(MAPS.keys()))
        raise KeyError(f"Unknown map '{name}'. Available maps: {available}")
    return parse_ascii_map(name, MAPS[name])

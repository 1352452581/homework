"""Reproducible A-F staircase geometry. Pure NumPy/trimesh, no simulator needed."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import trimesh


@dataclass(frozen=True)
class StairStage:
    phase: str
    steps: int
    height_min: float
    height_max: float
    tread: float
    direction: str  # up/down/both; both columns repeat the forced early direction.


STAGES = (
    *(StairStage("A", 1, lo, hi, 0.80, "up") for lo, hi in ((.05,.055),(.055,.06),(.06,.07))),
    *(StairStage("B", 1, lo, hi, 0.80, "up") for lo, hi in ((.07,.08),(.08,.09),(.09,.10))),
    *(StairStage("C", 1, lo, hi, 0.80, "down") for lo, hi in
      ((.05,.055),(.055,.06),(.06,.07),(.07,.08),(.08,.09),(.09,.10))),
    StairStage("D", 2, .045, .055, .80, "both"),
    StairStage("D", 2, .045, .055, .60, "both"),
    StairStage("E", 3, .045, .055, .60, "both"),
    StairStage("E", 4, .045, .055, .60, "both"),
    *(StairStage("F", 4, lo, hi, .60, "both") for lo, hi in
      ((.055,.065),(.065,.075),(.075,.085),(.085,.095),(.095,.105))),
    *(StairStage("F", 4, .095, .105, tread, "both") for tread in (.50,.40,.30,.25)),
)
FIRST_EDGE_X = 3.0
SPAWN_X = 1.5
PLATFORM_LENGTH = 2.0


def stage_geometry(level: int, column: int, seed: int = 42) -> dict:
    if not 0 <= level < len(STAGES) or column < 0:
        raise ValueError("Invalid stair stage or direction column")
    stage = STAGES[level]
    direction = ("up" if column % 2 == 0 else "down") if stage.direction == "both" else stage.direction
    # One height per flight: random between patches/stages, uniform risers within
    # that staircase. Stable across simulator random-number consumption and resumes.
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), level, column]))
    height = float(rng.uniform(stage.height_min, stage.height_max))
    last_edge = FIRST_EDGE_X + (stage.steps - 1) * stage.tread
    return {"level": level, "phase": stage.phase, "steps": stage.steps,
            "height": height, "tread": stage.tread, "direction": direction,
            "first_edge_x": FIRST_EDGE_X, "last_edge_x": last_edge,
            "spawn_x": SPAWN_X, "goal_x": last_edge + 1.0,
            "platform_end_x": last_edge + PLATFORM_LENGTH,
            "spawn_z": 0.0 if direction == "up" else stage.steps * height,
            "goal_z": stage.steps * height if direction == "up" else 0.0}


def staged_stair_mesh(difficulty: float, cfg):
    level = min(len(STAGES) - 1, max(0, math.floor(difficulty * len(STAGES))))
    g = stage_geometry(level, cfg.column, cfg.seed if cfg.seed is not None else 42)
    if cfg.size[0] < g["platform_end_x"] or cfg.size[1] < 2.0:
        raise ValueError("Stair patch cannot fit the flight and 2m landing platform")
    edges = [FIRST_EDGE_X + i * g["tread"] for i in range(g["steps"])]
    bounds = [0.0, *edges, cfg.size[0]]
    meshes = []
    for i, (left, right) in enumerate(zip(bounds, bounds[1:])):
        top = i * g["height"] if g["direction"] == "up" else (g["steps"] - i) * g["height"]
        bottom = -0.1
        center = ((left + right) / 2, cfg.size[1] / 2, (top + bottom) / 2)
        meshes.append(trimesh.creation.box((right-left, cfg.size[1], top-bottom),
                      trimesh.transformations.translation_matrix(center)))
    return meshes, np.array([SPAWN_X, cfg.size[1] / 2, g["spawn_z"]])

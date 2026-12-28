"""The building being monitored: where each site is and how its crack behaves.

This is the simulated ground truth. The rover and the measuring code never read
the growth laws; only the wall painter and the accuracy tests do.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

# Corridor geometry, metres. x runs along the corridor, y across it.
CORRIDOR_LENGTH = 6.0
WALL_Y = 0.65
PANEL_W = 0.42
PANEL_H = 0.30
PANEL_Z = 0.26  # panel centre above the floor
CAMERA_Z = 0.26
STANDOFF = 0.33  # inspection camera to wall

N_DAYS = 30
MEAN_TEMP_C = 18.0


def temperature(day: int) -> float:
    """Wall temperature for a day: a slow weather wave plus daily scatter."""
    rng = np.random.default_rng(9000 + day)
    return round(
        MEAN_TEMP_C + 5.0 * math.sin(2 * math.pi * day / 11.0) + rng.normal(0, 1.2), 1
    )


@dataclass(frozen=True)
class Site:
    """One inspected patch of wall."""

    index: int
    name: str
    x: float
    side: int  # +1 = wall at +y, -1 = wall at -y
    seed: int
    path: tuple[tuple[float, float], tuple[float, float]]  # crack ends, panel fractions
    width_mm: Callable[[int], float]  # peak opening on a day
    extent: Callable[[int], float]  # fraction of the full path that is open
    truth: str  # the verdict a structural engineer should reach

    @property
    def id(self) -> str:
        return f"S{self.index + 1}"

    @property
    def tag_ids(self) -> list[int]:
        """Four marker ids: top-left, top-right, bottom-right, bottom-left."""
        return [self.index * 4 + k for k in range(4)]


def _breathing(day: int) -> float:
    # Concrete shrinks when cold, so the crack opens as temperature drops.
    return 1.30 - 0.05 * (temperature(day) - MEAN_TEMP_C)


SITES: list[Site] = [
    Site(0, "Stair core", 1.2, +1, 11, ((0.30, 0.12), (0.62, 0.90)),
         lambda d: 0.70, lambda d: 0.85, "stable"),
    Site(1, "Doorway head", 2.8, +1, 22, ((0.22, 0.80), (0.80, 0.18)),
         lambda d: 1.00 + 0.045 * d, lambda d: min(1.0, 0.62 + 0.011 * d), "growing"),
    Site(2, "Column base", 4.4, +1, 33, ((0.24, 0.30), (0.78, 0.66)),
         _breathing, lambda d: 0.90, "breathing"),
    Site(3, "Slab edge", 4.4, -1, 44, ((0.25, 0.86), (0.66, 0.10)),
         lambda d: 0.80 + 0.0035 * d * d, lambda d: min(1.0, 0.60 + 0.013 * d),
         "accelerating"),
    Site(4, "Patched bay", 2.8, -1, 55, ((0.3, 0.3), (0.7, 0.7)),
         lambda d: 0.0, lambda d: 0.0, "no_crack"),
    Site(5, "Service duct", 1.2, -1, 66, ((0.24, 0.55), (0.80, 0.42)),
         lambda d: 0.0 if d < 12 else 0.50 + 0.05 * (d - 12),
         lambda d: 0.0 if d < 12 else min(1.0, 0.45 + 0.03 * (d - 12)), "growing"),
]

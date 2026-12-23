"""Synthetic city for an urban air vehicle: buildings, no-fly zones, slow zones, hospitals, chargers.

The airspace is a 3-D grid of `nx * ny` cells of `cell_m` metres and `nz` altitude layers of
`layer_m` metres. Layer k spans (k * layer_m, (k + 1) * layer_m]; a cell is blocked when the
building under it reaches into that layer, or when it lies inside a no-fly zone.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class City:
    heights: np.ndarray          # (nx, ny) building height in metres (0 = street / open)
    nofly: np.ndarray            # (nx, ny) bool, no-fly at every altitude
    slow: np.ndarray             # (nx, ny) bool, speed-restricted zone (higher energy per metre)
    hospitals: list[tuple[int, int]]
    chargers: list[tuple[int, int]]
    cell_m: float = 10.0
    layer_m: float = 30.0
    nz: int = 5
    seed: int = 0
    occ: np.ndarray = field(init=False)  # (nx, ny, nz) bool, True = blocked

    def __post_init__(self):
        tops = (np.arange(self.nz) + 1) * self.layer_m           # upper edge of each layer
        bottoms = np.arange(self.nz) * self.layer_m
        # a building blocks a layer if it is taller than the layer's bottom edge
        self.occ = (self.heights[..., None] > bottoms[None, None, :]) | self.nofly[..., None]
        self._tops = tops

    @property
    def shape(self):
        return self.occ.shape

    def free(self, p) -> bool:
        x, y, z = p
        nx, ny, nz = self.occ.shape
        return 0 <= x < nx and 0 <= y < ny and 0 <= z < nz and not self.occ[x, y, z]

    def altitude(self, z) -> float:
        """Altitude of the middle of layer z, in metres."""
        return (z + 0.5) * self.layer_m


def generate(seed: int = 0, n: int = 80, nz: int = 5, density: float = 0.35, nofly_zones: int = 3,
             tall_share: float = 0.15) -> City:
    """Manhattan-like city: blocks separated by streets, random building heights.

    `density` is the share of block cells covered by buildings; `tall_share` the share of
    buildings that are taller than the whole airspace (towers that must be flown around).
    """
    rng = np.random.default_rng(seed)
    heights = np.zeros((n, n))
    top = nz * 30.0
    block, street = 8, 2
    for bx in range(0, n, block + street):
        for by in range(0, n, block + street):
            # each block holds a few rectangular buildings
            for _ in range(rng.integers(1, 5)):
                if rng.random() > density * 2.2:
                    continue
                w, h = rng.integers(2, block + 1, size=2)
                x0 = bx + rng.integers(0, block - w + 1)
                y0 = by + rng.integers(0, block - h + 1)
                if rng.random() < tall_share:
                    ht = top + 50
                else:
                    ht = float(rng.gamma(2.0, 22.0)) + 10  # mostly low/mid rise, heavy tail
                heights[x0:x0 + w, y0:y0 + h] = np.maximum(heights[x0:x0 + w, y0:y0 + h], ht)
    heights[:, :2] = heights[:, -2:] = heights[:2, :] = heights[-2:, :] = 0  # open ring road

    yy, xx = np.mgrid[0:n, 0:n]
    nofly = np.zeros((n, n), bool)
    for _ in range(nofly_zones):
        cx, cy = rng.integers(n // 6, n - n // 6, size=2)
        r = rng.integers(4, 9)
        nofly |= (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    slow = np.zeros((n, n), bool)
    for _ in range(2):
        cx, cy = rng.integers(0, n, size=2)
        r = rng.integers(6, 12)
        slow |= (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r

    def pads(k):
        out = []
        while len(out) < k:
            x, y = (int(v) for v in rng.integers(2, n - 2, size=2))
            if heights[x, y] == 0 and not nofly[x, y]:
                out.append((x, y))
        return out

    return City(heights, nofly, slow, pads(3), pads(3), nz=nz, seed=seed)


def random_free_pad(city: City, rng, min_dist: float = 0) -> tuple[int, int, int]:
    """A street-level take-off/landing cell, returned at cruise layer 1 (30-60 m)."""
    nx, ny, _ = city.shape
    while True:
        x, y = (int(v) for v in rng.integers(2, nx - 2, size=2))
        if city.heights[x, y] == 0 and not city.nofly[x, y] and not city.occ[x, y, 1]:
            return (x, y, 1)


def mission_pair(city: City, seed: int, min_dist: float = 40) -> tuple[tuple, tuple]:
    rng = np.random.default_rng(10_000 + seed)
    while True:
        a, b = random_free_pad(city, rng), random_free_pad(city, rng)
        if np.hypot(a[0] - b[0], a[1] - b[1]) >= min_dist:
            return a, b

"""Hexagonal delivery zones for a simulated city.

The zones are a hexagonal grid in axial coordinates, the same geometry as an
H3 ring around a city centre. Each zone has up to six neighbours. Swapping in
real H3 cells (h3.grid_disk / h3.grid_ring) only changes how `zones` and
`neighbours` are built; the rest of the code works on the adjacency matrix.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

AXIAL_DIRECTIONS = [(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)]


def hex_distance(a: tuple[int, int], b: tuple[int, int]) -> int:
    dq, dr = a[0] - b[0], a[1] - b[1]
    return int((abs(dq) + abs(dr) + abs(dq + dr)) // 2)


@dataclass
class HexCity:
    zones: list[tuple[int, int]]   # axial (q, r) coordinates
    ring: np.ndarray               # distance from the centre zone
    adjacency: np.ndarray          # (Z, Z) 0/1 matrix of neighbouring zones
    district: np.ndarray           # district id per zone (larger clusters)

    @property
    def n_zones(self) -> int:
        return len(self.zones)

    @property
    def n_districts(self) -> int:
        return int(self.district.max()) + 1


def build_city(radius: int = 3) -> HexCity:
    """Build a hexagonal city: the centre zone plus `radius` rings around it.

    radius=3 gives 37 zones. Districts: the centre and its first ring form the
    downtown district; the outer zones are split into six sectors by angle.
    """
    zones = [
        (q, r)
        for q in range(-radius, radius + 1)
        for r in range(-radius, radius + 1)
        if hex_distance((q, r), (0, 0)) <= radius
    ]
    index = {z: i for i, z in enumerate(zones)}
    n = len(zones)

    adjacency = np.zeros((n, n), dtype=float)
    for i, (q, r) in enumerate(zones):
        for dq, dr in AXIAL_DIRECTIONS:
            j = index.get((q + dq, r + dr))
            if j is not None:
                adjacency[i, j] = 1.0

    ring = np.array([hex_distance(z, (0, 0)) for z in zones])

    # Cartesian position of each hex centre, for the angular sectors.
    x = np.array([np.sqrt(3) * (q + r / 2) for q, r in zones])
    y = np.array([1.5 * r for _, r in zones])
    angle = (np.degrees(np.arctan2(y, x)) + 360 + 30) % 360
    district = np.where(ring <= 1, 0, 1 + (angle // 60).astype(int))

    return HexCity(zones=zones, ring=ring, adjacency=adjacency, district=district)

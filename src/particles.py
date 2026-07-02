"""Unified particle container for all physics backends.

Positions, velocities, and masses live in contiguous NumPy arrays so solvers
can operate on them without copies.  ``copy()`` snapshots the state for frame
recording.
"""

from __future__ import annotations

import numpy as np


class Particles:
    """State container: N particles in 2-D with mass."""

    __slots__ = ("pos", "vel", "mass")

    def __init__(self, pos: np.ndarray, vel: np.ndarray, mass: np.ndarray):
        self.pos = np.asarray(pos, dtype=np.float64).reshape(-1, 2)
        self.vel = np.asarray(vel, dtype=np.float64).reshape(-1, 2)
        self.mass = np.asarray(mass, dtype=np.float64).ravel()
        if not (len(self.pos) == len(self.vel) == len(self.mass)):
            raise ValueError("pos, vel, mass must have the same length")

    @property
    def n(self) -> int:
        return len(self.mass)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.pos.min(axis=0), self.pos.max(axis=0)

    def copy(self) -> Particles:
        return Particles(self.pos.copy(), self.vel.copy(), self.mass.copy())

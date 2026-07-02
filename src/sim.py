"""Shared simulation loop.

The loop is the same for every physics backend::

    for each step:
        solver.step(particles)      # spatial → forces → integrate
        optionally record a snapshot

A ``Solver`` is any object with a ``step(particles)`` method.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from .particles import Particles


@runtime_checkable
class Solver(Protocol):
    def step(self, particles: Particles) -> None: ...


def simulate(
    particles: Particles,
    solver: Solver,
    steps: int,
    record_every: int = 0,
) -> list[Particles]:
    """Advance *steps* timesteps, returning recorded snapshots."""
    frames: list[Particles] = []
    if record_every:
        frames.append(particles.copy())
    for s in range(steps):
        solver.step(particles)
        if record_every and (s + 1) % record_every == 0:
            frames.append(particles.copy())
    return frames

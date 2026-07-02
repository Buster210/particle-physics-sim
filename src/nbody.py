"""Gravitational N-body solver with Barnes-Hut acceleration.

Exact O(N²) and approximate O(N log N) force evaluation, symplectic
leapfrog integration, and physical diagnostics (energy, momentum).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .particles import Particles
from .spatial import build_tree


# ── Parameters ───────────────────────────────────────────────────────────


@dataclass
class NBodyParams:
    G: float = 1.0
    theta: float = 0.5
    eps: float = 0.05
    dt: float = 0.05


# ── Force computation ────────────────────────────────────────────────────


def accel_exact(pos: np.ndarray, mass: np.ndarray, params: NBodyParams) -> np.ndarray:
    """Direct all-pairs O(N²) acceleration — the reference."""
    diff = pos[None, :, :] - pos[:, None, :]
    r2 = (diff * diff).sum(axis=-1) + params.eps**2
    np.fill_diagonal(r2, np.inf)
    inv = params.G * mass[None, :] / (r2 * np.sqrt(r2))
    return (diff * inv[..., None]).sum(axis=1)


def _pair_accel(pi, mj, eps2, G):
    dx, dy = pi
    r2 = dx * dx + dy * dy + eps2
    inv = G * mj / (r2 * np.sqrt(r2))
    return dx * inv, dy * inv


def _acc_on(i, node, pos, mass, theta, eps2, G):
    ax = ay = 0.0
    if node.children is None:
        for b in node.bodies:
            if b == i:
                continue
            dx, dy = _pair_accel(pos[i] - pos[b], mass[b], eps2, G)
            ax -= dx
            ay -= dy
        return ax, ay
    dx = node.com[0] - pos[i][0]
    dy = node.com[1] - pos[i][1]
    dist = np.sqrt(dx * dx + dy * dy + eps2)
    if node.size / dist < theta:
        r2 = dx * dx + dy * dy + eps2
        inv = G * node.mass / (r2 * np.sqrt(r2))
        return dx * inv, dy * inv
    for ch in node.children:
        if ch.mass > 0:
            cx, cy = _acc_on(i, ch, pos, mass, theta, eps2, G)
            ax += cx
            ay += cy
    return ax, ay


def accel_barnes_hut(
    pos: np.ndarray, mass: np.ndarray, params: NBodyParams
) -> np.ndarray:
    """Barnes-Hut O(N log N) acceleration."""
    tree = build_tree(pos, mass)
    eps2 = params.eps**2
    acc = np.zeros_like(pos)
    for i in range(len(pos)):
        acc[i] = _acc_on(i, tree, pos, mass, params.theta, eps2, params.G)
    return acc


# ── Integration ──────────────────────────────────────────────────────────


def _leapfrog_step(p: Particles, accel_fn, dt: float) -> None:
    a = accel_fn()
    p.vel += 0.5 * dt * a
    p.pos += dt * p.vel
    a2 = accel_fn()
    p.vel += 0.5 * dt * a2


def _euler_step(p: Particles, accel_fn, dt: float) -> None:
    a = accel_fn()
    p.pos += dt * p.vel
    p.vel += dt * a


# ── Diagnostics ──────────────────────────────────────────────────────────


def kinetic_energy(p: Particles) -> float:
    return 0.5 * float((p.mass * (p.vel * p.vel).sum(axis=1)).sum())


def potential_energy(p: Particles, params: NBodyParams | None = None) -> float:
    params = params or NBodyParams()
    eps2 = params.eps**2
    diff = p.pos[None, :, :] - p.pos[:, None, :]
    r = np.sqrt((diff * diff).sum(axis=-1) + eps2)
    np.fill_diagonal(r, np.inf)
    return -params.G * 0.5 * float((p.mass[None, :] * p.mass[:, None] / r).sum())


def total_energy(p: Particles, params: NBodyParams | None = None) -> float:
    return kinetic_energy(p) + potential_energy(p, params)


def momentum(p: Particles) -> np.ndarray:
    return (p.mass[:, None] * p.vel).sum(axis=0)


def interaction_count(pos: np.ndarray, mass: np.ndarray, params: NBodyParams) -> int:
    tree = build_tree(pos, mass)

    def _count(i, node):
        if node.children is None:
            return sum(1 for b in node.bodies if b != i)
        dx = node.com[0] - pos[i][0]
        dy = node.com[1] - pos[i][1]
        dist = np.sqrt(dx * dx + dy * dy) + 1e-12
        if node.size / dist < params.theta:
            return 1
        return sum(_count(i, ch) for ch in node.children if ch.mass > 0)

    return sum(_count(i, tree) for i in range(len(pos)))


# ── Solver ───────────────────────────────────────────────────────────────


class NBodySolver:
    """Gravitational N-body solver — plugs into ``sim.simulate()``."""

    def __init__(
        self,
        params: NBodyParams | None = None,
        *,
        use_barnes_hut: bool = True,
    ):
        self.params = params or NBodyParams()
        self._use_bh = use_barnes_hut

    def step(self, p: Particles) -> None:
        accel_fn = (
            lambda: accel_barnes_hut(p.pos, p.mass, self.params)
            if self._use_bh
            else lambda: accel_exact(p.pos, p.mass, self.params)
        )
        _leapfrog_step(p, accel_fn, self.params.dt)

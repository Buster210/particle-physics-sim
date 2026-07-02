"""Smoothed-Particle Hydrodynamics (SPH) fluid solver.

Implements the classic Müller et al. (2003) SPH pipeline with poly6 / spiky /
viscosity kernels, a spatial-hash neighbour grid, and semi-implicit Euler
integration.  The solver owns a ``SimParams`` bundle so the simulation loop
in ``sim.py`` doesn't need to know any SPH details.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .particles import Particles
from .spatial import HashGrid


# ── Parameters ───────────────────────────────────────────────────────────


@dataclass
class SPHParams:
    h: float = 16.0
    mass: float = 1.0
    rest_density: float = 0.02
    stiffness: float = 4.0e5
    viscosity: float = 2.0
    gravity: tuple[float, float] = (0.0, 360.0)
    dt: float = 0.006
    restitution: float = 0.35
    bounds: tuple[float, float, float, float] = (0.0, 480.0, 0.0, 320.0)


# ── Kernels ──────────────────────────────────────────────────────────────


def poly6(r2: np.ndarray, h: float) -> np.ndarray:
    """Density kernel evaluated from squared distances r²."""
    h2 = h * h
    coeff = 4.0 / (np.pi * h**8)
    out = coeff * (h2 - r2) ** 3
    return np.where(r2 < h2, out, 0.0)


def poly6_self(h: float) -> float:
    """W(0, h) — a particle's contribution to its own density."""
    return 4.0 / (np.pi * h**8) * (h * h) ** 3


def spiky_grad_coeff(r: np.ndarray, h: float) -> np.ndarray:
    """Scalar magnitude m(r) such that ∇W = m(r) · r_vec.

    From ∇W = −30/(π h^5) (h−r)² r̂ and r̂ = r_vec / r, the per-component
    factor is −30/(π h^5) (h−r)² / r.  Returns 0 where r ≥ h or r == 0.
    """
    coeff = -30.0 / (np.pi * h**5)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = coeff * (h - r) ** 2 / r
    return np.where((r < h) & (r > 0), m, 0.0)


def viscosity_laplacian(r: np.ndarray, h: float) -> np.ndarray:
    """Viscosity-kernel Laplacian ∇²W = 40/(π h^5) (h − r), zero for r ≥ h."""
    coeff = 40.0 / (np.pi * h**5)
    return np.where(r < h, coeff * (h - r), 0.0)


# ── Force computation ────────────────────────────────────────────────────


def _compute_density_pressure(
    pos: np.ndarray, params: SPHParams, grid: HashGrid
) -> tuple[np.ndarray, np.ndarray]:
    n = len(pos)
    h = params.h
    rho = np.empty(n)
    for i in range(n):
        cand = grid.candidates(i)
        diff = pos[cand] - pos[i]
        r2 = (diff * diff).sum(axis=1)
        rho[i] = params.mass * poly6(r2, h).sum()
    pressure = np.maximum(0.0, params.stiffness * (rho - params.rest_density))
    return rho, pressure


def _compute_acceleration(
    pos: np.ndarray,
    vel: np.ndarray,
    rho: np.ndarray,
    pressure: np.ndarray,
    params: SPHParams,
    grid: HashGrid,
) -> np.ndarray:
    """SPH force loop matching the original splash implementation.

    ``spiky_grad_coeff(r, h)`` returns a scalar m(r) such that
    ``m(r) * r_vec = ∇W_spiky`` — so we multiply by the vector difference
    directly (not the unit direction).
    """
    n = len(pos)
    h = params.h
    acc = np.zeros_like(pos)
    for i in range(n):
        cand = grid.candidates(i)
        cand = cand[cand != i]
        if len(cand) == 0:
            continue
        rvec = pos[i] - pos[cand]
        r = np.sqrt((rvec * rvec).sum(axis=1))
        mask = (r < h) & (r > 1e-9)
        if not mask.any():
            continue
        c, r_m, r_v = cand[mask], r[mask], rvec[mask]

        # pressure force: −m (p_i + p_j)/(2 ρ_j) ∇W_spiky
        grad_coeff = spiky_grad_coeff(r_m, h)
        f_pressure = (
            -params.mass
            * ((pressure[i] + pressure[c]) / (2.0 * rho[c]))[:, None]
            * grad_coeff[:, None]
            * r_v
        ).sum(axis=0)

        # viscosity force: μ m (v_j − v_i)/ρ_j ∇²W_visc
        visc_lap = viscosity_laplacian(r_m, h)
        f_visc = (
            params.viscosity
            * params.mass
            * ((vel[c] - vel[i]) / rho[c, None])
            * visc_lap[:, None]
        ).sum(axis=0)

        acc[i] = f_pressure + f_visc

    return acc / rho[:, None] + np.asarray(params.gravity)


def _collide(pos: np.ndarray, vel: np.ndarray, params: SPHParams) -> None:
    xmin, xmax, ymin, ymax = params.bounds
    for axis, lo, hi in ((0, xmin, xmax), (1, ymin, ymax)):
        below = pos[:, axis] < lo
        above = pos[:, axis] > hi
        pos[below, axis] = lo
        pos[above, axis] = hi
        vel[below, axis] *= -params.restitution
        vel[above, axis] *= -params.restitution


# ── Solver ───────────────────────────────────────────────────────────────


class SPHSolver:
    """SPH fluid solver — plugs into ``sim.simulate()``."""

    def __init__(self, params: SPHParams | None = None):
        self.params = params or SPHParams()

    def step(self, p: Particles) -> None:
        grid = HashGrid(p.pos, self.params.h)
        rho, pressure = _compute_density_pressure(p.pos, self.params, grid)
        acc = _compute_acceleration(p.pos, p.vel, rho, pressure, self.params, grid)
        p.vel += acc * self.params.dt
        p.pos += p.vel * self.params.dt
        _collide(p.pos, p.vel, self.params)


# ── Rest-density calibration ─────────────────────────────────────────────


def _lattice(x0: float, y0: float, nx: int, ny: int, dx: float) -> np.ndarray:
    xs = x0 + dx * np.arange(nx)
    ys = y0 + dx * np.arange(ny)
    gx, gy = np.meshgrid(xs, ys)
    return np.column_stack([gx.ravel(), gy.ravel()])


def calibrate_rest_density(params: SPHParams, dx: float) -> float:
    pts = _lattice(0.0, 0.0, 11, 11, dx)
    grid = HashGrid(pts, params.h)
    rho, _ = _compute_density_pressure(pts, params, grid)
    centre = pts.mean(axis=0)
    ci = int(np.argmin(((pts - centre) ** 2).sum(axis=1)))
    return float(rho[ci])

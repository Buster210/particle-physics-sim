"""Initial conditions for every simulation.

SPH scenarios return ``(Particles, SPHParams)`` tuples.
N-body scenarios return ``(Particles, NBodyParams)`` tuples.
"""

from __future__ import annotations

import numpy as np

from .nbody import NBodyParams
from .particles import Particles
from .sph import SPHParams, calibrate_rest_density

# ── Helpers ──────────────────────────────────────────────────────────────

_G = 1.0


def _lattice(x0, y0, nx, ny, dx):
    xs = x0 + dx * np.arange(nx)
    ys = y0 + dx * np.arange(ny)
    gx, gy = np.meshgrid(xs, ys)
    return np.column_stack([gx.ravel(), gy.ravel()])


def _disk_positions(n, cx, cy, radius, rng):
    r = radius * np.sqrt(rng.uniform(0, 1, n))
    ang = rng.uniform(0, 2 * np.pi, n)
    return np.column_stack([cx + r * np.cos(ang), cy + r * np.sin(ang)])


def _make_sph_params(dx, gravity=(0.0, 360.0), **kw):
    p = SPHParams(h=2.0 * dx, mass=1.0, gravity=gravity, **kw)
    p.rest_density = calibrate_rest_density(p, dx)
    return p


# ── SPH scenarios ────────────────────────────────────────────────────────


def dambreak(dx=7.0):
    """Water column collapses sideways and surges up the far wall."""
    bounds = (0.0, 480.0, 0.0, 320.0)
    p = _make_sph_params(dx, stiffness=4e5, viscosity=2.0, dt=0.006)
    p.bounds = bounds
    nx = int(0.30 * bounds[1] / dx)
    ny = int(0.86 * bounds[3] / dx)
    y0 = bounds[3] - ny * dx - dx
    pos = _lattice(dx, y0, nx, ny, dx)
    return Particles(pos, np.zeros_like(pos), np.ones(len(pos))), p


def droplet(dx=7.0):
    """Shallow pool + falling droplet → crown splash."""
    bounds = (0.0, 480.0, 0.0, 340.0)
    p = _make_sph_params(dx, stiffness=4e5, viscosity=2.5, dt=0.006)
    p.bounds = bounds
    pool_rows = int(70 / dx)
    pool = _lattice(dx, bounds[3] - pool_rows * dx - dx, int(bounds[1] / dx) - 2, pool_rows, dx)
    cx, cy, R = bounds[1] * 0.5, 80.0, 34.0
    blob = _lattice(cx - R, cy - R, int(2 * R / dx) + 1, int(2 * R / dx) + 1, dx)
    blob = blob[((blob - [cx, cy]) ** 2).sum(axis=1) < R * R]
    pos = np.vstack([pool, blob])
    vel = np.zeros_like(pos)
    vel[len(pool) :, 1] = 120.0
    return Particles(pos, vel, np.ones(len(pos))), p


def slosh(dx=8.0):
    """Half-filled tank under sideways gravity — fluid sloshes."""
    bounds = (0.0, 420.0, 0.0, 300.0)
    p = _make_sph_params(dx, gravity=(210.0, 330.0), stiffness=4e5, viscosity=3.0, dt=0.006)
    p.bounds = bounds
    nx = int(0.55 * bounds[1] / dx)
    ny = int(0.6 * bounds[3] / dx)
    y0 = bounds[3] - ny * dx - dx
    pos = _lattice(dx, y0, nx, ny, dx)
    return Particles(pos, np.zeros_like(pos), np.ones(len(pos))), p


SPH_SCENARIOS = {"dambreak": dambreak, "droplet": droplet, "slosh": slosh}


def make_sph(name: str):
    if name not in SPH_SCENARIOS:
        raise ValueError(f"unknown SPH scenario {name!r}; choose from {list(SPH_SCENARIOS)}")
    return SPH_SCENARIOS[name]()


# ── N-body scenarios ─────────────────────────────────────────────────────


def cluster(n=300, seed=0):
    """Cold cloud collapses and virializes."""
    rng = np.random.default_rng(seed)
    pos = _disk_positions(n, 0, 0, 60, rng)
    vel = rng.normal(0, 0.3, (n, 2))
    mass = rng.uniform(0.5, 1.5, n)
    return Particles(pos, vel, mass), NBodyParams()


def orbits(n=40, seed=0):
    """Central star with planets on near-circular orbits."""
    rng = np.random.default_rng(seed)
    M = 2000.0
    pos_list = [[0.0, 0.0]]
    vel_list = [[0.0, 0.0]]
    mass_list = [M]
    for _ in range(n):
        r = rng.uniform(15, 90)
        ang = rng.uniform(0, 2 * np.pi)
        p = np.array([r * np.cos(ang), r * np.sin(ang)])
        v_mag = np.sqrt(_G * M / r)
        tangential = np.array([-np.sin(ang), np.cos(ang)]) * v_mag
        pos_list.append(p.tolist())
        vel_list.append(tangential.tolist())
        mass_list.append(rng.uniform(0.1, 1.0))
    return Particles(pos_list, vel_list, mass_list), NBodyParams()


def disk(n=500, seed=0):
    """Rotating disk galaxy with central mass."""
    rng = np.random.default_rng(seed)
    M = 4000.0
    pos_list = [[0.0, 0.0]]
    vel_list = [[0.0, 0.0]]
    mass_list = [M]
    pts = _disk_positions(n, 0, 0, 100, rng)
    star_m = 1.0
    for px, py in pts:
        r = max(np.hypot(px, py), 3.0)
        enclosed = M + star_m * n * (r / 100.0) ** 2
        v_mag = np.sqrt(_G * enclosed / r)
        tx, ty = -py / r, px / r
        pos_list.append([px, py])
        vel_list.append([tx * v_mag, ty * v_mag])
        mass_list.append(star_m)
    return Particles(pos_list, vel_list, mass_list), NBodyParams()


def collision(n=400, seed=0):
    """Two clusters launched toward each other."""
    rng = np.random.default_rng(seed)
    half = n // 2
    a = _disk_positions(half, -80, 0, 35, rng)
    b = _disk_positions(n - half, 80, 0, 35, rng)
    pos = np.vstack([a, b])
    va = rng.normal(0, 0.3, (half, 2)) + [4.0, 0.0]
    vb = rng.normal(0, 0.3, (n - half, 2)) + [-4.0, 0.0]
    vel = np.vstack([va, vb])
    mass = rng.uniform(0.5, 1.5, n)
    return Particles(pos, vel, mass), NBodyParams()


NBODY_SCENARIOS = {"cluster": cluster, "orbits": orbits, "disk": disk, "collision": collision}


def make_nbody(name, n=None, seed=0):
    if name not in NBODY_SCENARIOS:
        raise KeyError(f"unknown N-body scenario {name!r}; have {list(NBODY_SCENARIOS)}")
    fn = NBODY_SCENARIOS[name]
    return fn(n, seed) if n else fn(seed=seed)

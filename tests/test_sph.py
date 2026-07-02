"""Tests for the SPH fluid solver."""

import numpy as np
import pytest

from src.particles import Particles
from src.sph import (
    SPHParams,
    SPHSolver,
    calibrate_rest_density,
    poly6,
    poly6_self,
    spiky_grad_coeff,
    viscosity_laplacian,
)
from src.spatial import HashGrid, neighbors_brute, neighbors_grid


# ── Kernels ──────────────────────────────────────────────────────────────


def test_poly6_positive_inside_zero_outside():
    h = 16.0
    r2 = np.array([0.0, (0.5 * h) ** 2, (0.9 * h) ** 2, (1.2 * h) ** 2])
    w = poly6(r2, h)
    assert w[0] > 0 and w[1] > 0 and w[2] > 0
    assert w[3] == 0.0


def test_poly6_integrates_to_one():
    """∫∫ W dA over the disk of radius h must equal 1 (2D polar integration)."""
    h = 16.0
    n = 500
    r = h * np.linspace(0, 1, n + 1)[1:]  # avoid r=0
    dr = h / n
    # 2D polar: ∫∫ W dA = ∫₀ʰ W(r) · 2πr dr
    integral = float(np.sum(poly6(r**2, h) * 2 * np.pi * r * dr))
    assert abs(integral - 1.0) < 1e-3


def test_spiky_grad_and_viscosity_support():
    """Gradient coefficient is negative (direction convention), zero at/after h."""
    h = 16.0
    r = np.array([0.5 * h, h, 1.5 * h])
    sg = spiky_grad_coeff(r, h)
    assert sg[0] < 0 and sg[1] == 0.0 and sg[2] == 0.0
    vl = viscosity_laplacian(r, h)
    assert vl[0] > 0 and vl[1] == 0.0 and vl[2] == 0.0


# ── Grid ─────────────────────────────────────────────────────────────────


def test_grid_matches_brute_force():
    rng = np.random.default_rng(1)
    pos = rng.uniform(0, 200, size=(400, 2))
    assert neighbors_grid(pos, 16.0) == neighbors_brute(pos, 16.0)


def test_grid_matches_brute_force_dense():
    rng = np.random.default_rng(7)
    pos = rng.uniform(0, 40, size=(200, 2))
    g = neighbors_grid(pos, 16.0)
    b = neighbors_brute(pos, 16.0)
    assert g == b and len(g) > 100


# ── Density / pressure ───────────────────────────────────────────────────


def _packed(dx=8.0, n=7):
    xs = dx * np.arange(n)
    gx, gy = np.meshgrid(xs, xs)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    return Particles(pts, np.zeros_like(pts), np.ones(len(pts))), SPHParams(h=2 * dx)


def test_density_positive_everywhere():
    p, params = _packed()
    grid = HashGrid(p.pos, params.h)
    rho = np.empty(p.n)
    for i in range(p.n):
        cand = grid.candidates(i)
        diff = p.pos[cand] - p.pos[i]
        r2 = (diff * diff).sum(axis=1)
        rho[i] = params.mass * poly6(r2, params.h).sum()
    assert (rho > 0).all()


def test_interior_denser_than_corner():
    p, params = _packed(n=7)
    grid = HashGrid(p.pos, params.h)
    rho = np.empty(p.n)
    for i in range(p.n):
        cand = grid.candidates(i)
        diff = p.pos[cand] - p.pos[i]
        r2 = (diff * diff).sum(axis=1)
        rho[i] = params.mass * poly6(r2, params.h).sum()
    centre = p.pos.mean(axis=0)
    ci = int(np.argmin(((p.pos - centre) ** 2).sum(axis=1)))
    corner = 0
    assert rho[ci] > rho[corner]


def test_pressure_repels_overdense_pair():
    """Two particles packed closer than rest spacing should feel a repulsive pressure force."""
    p = Particles([[0.0, 0.0], [5.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]], [1.0, 1.0])
    params = SPHParams(h=14.0, rest_density=0.004, stiffness=4e5, gravity=(0, 0), viscosity=0.0)
    grid = HashGrid(p.pos, params.h)

    from src.sph import _compute_acceleration, _compute_density_pressure

    rho, pressure = _compute_density_pressure(p.pos, params, grid)
    acc = _compute_acceleration(p.pos, p.vel, rho, pressure, params, grid)
    # particles are pushed apart in x, no net y
    assert acc[0, 0] < 0  # particle 0 pushed left
    assert acc[1, 0] > 0  # particle 1 pushed right
    assert abs(acc[0, 1]) < 1e-6 and abs(acc[1, 1]) < 1e-6


# ── Dynamics ─────────────────────────────────────────────────────────────


def test_dam_break_contained_and_conserved():
    from src.scenarios import dambreak

    p, params = dambreak(dx=14.0)
    solver = SPHSolver(params)
    xmin, xmax, ymin, ymax = params.bounds
    eps = 2.0
    for _ in range(60):
        solver.step(p)
    assert (p.pos[:, 0] >= xmin - eps).all() and (p.pos[:, 0] <= xmax + eps).all()
    assert (p.pos[:, 1] >= ymin - eps).all() and (p.pos[:, 1] <= ymax + eps).all()


def test_dam_break_actually_spreads():
    from src.scenarios import dambreak

    p, params = dambreak(dx=12.0)
    solver = SPHSolver(params)
    width0 = p.pos[:, 0].max() - p.pos[:, 0].min()
    for _ in range(150):
        solver.step(p)
    width1 = p.pos[:, 0].max() - p.pos[:, 0].min()
    assert width1 > width0 * 1.3  # fluid column collapses outward


def test_determinism():
    from src.scenarios import dambreak

    a, pa = dambreak(dx=16.0)
    b, pb = dambreak(dx=16.0)
    SA = SPHSolver(pa)
    SB = SPHSolver(pb)
    for _ in range(40):
        SA.step(a)
        SB.step(b)
    assert np.array_equal(a.pos, b.pos)


# ── Rendering ────────────────────────────────────────────────────────────


def test_render_sph_image():
    from src.render import render_sph_image
    from src.scenarios import dambreak

    p, params = dambreak(dx=14.0)
    img = render_sph_image(p, params, 120, 80, radius=5, threshold=0.8)
    assert img.size == (120, 80)


def test_render_gif(tmp_path):
    from src.render import render_sph_gif
    from src.scenarios import dambreak
    from src import sim

    p, params = dambreak(dx=16.0)
    solver = SPHSolver(params)
    frames = sim.simulate(p, solver, 30, record_every=6)
    out = tmp_path / "test.gif"
    n = render_sph_gif(frames, params, str(out), width=60, height=40, radius=3)
    assert n >= 3 and out.exists()


def test_render_ascii():
    from src.render import render_ascii
    from src.scenarios import dambreak

    p, params = dambreak(dx=16.0)
    text = render_ascii(p.pos, params, cols=50, rows=16, radius=3)
    rows = text.split("\n")
    assert len(rows) == 16 and all(len(r) == 50 for r in rows)


def test_density_speed_fields():
    from src.render import density_speed_fields
    from src.scenarios import dambreak

    p, params = dambreak(dx=14.0)
    field, speed = density_speed_fields(p.pos, p.vel, params, 120, 80, radius=5)
    assert field.shape == (80, 120)
    assert speed.shape == (80, 120)
    assert np.isfinite(speed).all()


def test_calibrate_rest_density():
    params = SPHParams(h=16.0)
    rho0 = calibrate_rest_density(params, 8.0)
    assert rho0 > 0

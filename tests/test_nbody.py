"""Tests for the N-body gravity solver."""

import numpy as np
import pytest

from src.nbody import (
    NBodyParams,
    NBodySolver,
    accel_barnes_hut,
    accel_exact,
    interaction_count,
    kinetic_energy,
    momentum,
    potential_energy,
    total_energy,
    _leapfrog_step,
)
from src.particles import Particles
from src.scenarios import cluster, collision, disk, orbits
from src.spatial import build_tree, iter_cells
from src import sim


# ── Quadtree ─────────────────────────────────────────────────────────────


class TestQuadtree:
    def test_total_mass_and_com(self):
        pos = np.array([[0, 0], [10, 0], [0, 10], [10, 10]], dtype=float)
        mass = np.array([1.0, 2.0, 3.0, 4.0])
        root = build_tree(pos, mass)
        assert np.isclose(root.mass, 10.0)
        expected = (pos * mass[:, None]).sum(axis=0) / mass.sum()
        assert np.allclose(root.com, expected)

    def test_subdivision_preserves_mass(self):
        rng = np.random.default_rng(0)
        pos = rng.uniform(-50, 50, (300, 2))
        mass = rng.uniform(0.5, 1.5, 300)
        root = build_tree(pos, mass)
        assert np.isclose(root.mass, mass.sum())
        assert np.allclose(root.com, (pos * mass[:, None]).sum(0) / mass.sum())


# ── Forces ───────────────────────────────────────────────────────────────


class TestForces:
    def _particles(self, n=200, seed=1):
        rng = np.random.default_rng(seed)
        pos = rng.uniform(-50, 50, (n, 2))
        vel = rng.normal(0, 0.1, (n, 2))
        mass = rng.uniform(0.5, 1.5, n)
        return Particles(pos, vel, mass)

    def test_barnes_hut_matches_exact(self):
        p = self._particles()
        params = NBodyParams(theta=0.0, eps=1.0)
        a_exact = accel_exact(p.pos, p.mass, params)
        a_bh = accel_barnes_hut(p.pos, p.mass, params)
        assert np.allclose(a_bh, a_exact, atol=0.01)

    def test_barnes_hut_approximation_improves_with_smaller_theta(self):
        p = self._particles(n=100)
        params_loose = NBodyParams(theta=1.0, eps=1.0)
        params_tight = NBodyParams(theta=0.3, eps=1.0)
        exact = accel_exact(p.pos, p.mass, params_loose)
        err_loose = np.abs(accel_barnes_hut(p.pos, p.mass, params_loose) - exact).max()
        err_tight = np.abs(accel_barnes_hut(p.pos, p.mass, params_tight) - exact).max()
        assert err_tight < err_loose

    def test_interaction_count_fewer_than_exact(self):
        p = self._particles(n=100)
        params = NBodyParams(theta=0.5)
        ic = interaction_count(p.pos, p.mass, params)
        assert ic < 100 * 99


# ── Integration / energy ─────────────────────────────────────────────────


class TestIntegration:
    def test_energy_conservation_leapfrog(self):
        p, params = orbits(n=15, seed=42)
        solver = NBodySolver(params)
        e0 = total_energy(p, params)
        sim.simulate(p, solver, 300)
        drift = abs((total_energy(p, params) - e0) / e0)
        assert drift < 0.01

    def test_momentum_conserved_exact(self):
        """Momentum is exactly conserved with exact O(N²) forces (no BH approximation)."""
        p, params = cluster(n=80, seed=3)
        params.eps = 1.0
        acc = lambda: accel_exact(p.pos, p.mass, params)
        p0 = momentum(p).copy()
        for _ in range(120):
            _leapfrog_step(p, acc, 0.05)
        assert np.allclose(momentum(p), p0, atol=1e-6)


# ── Scenarios ────────────────────────────────────────────────────────────


class TestScenarios:
    def test_all_scenarios_build(self):
        for fn in (cluster, orbits, disk, collision):
            p, params = fn()
            assert p.n > 0 and p.pos.shape == (p.n, 2)

    def test_determinism(self):
        a, pa = cluster(seed=7)
        b, pb = cluster(seed=7)
        assert np.array_equal(a.pos, b.pos)
        SA = NBodySolver(pa)
        SB = NBodySolver(pb)
        for _ in range(20):
            SA.step(a)
            SB.step(b)
        assert np.array_equal(a.pos, b.pos)

    def test_different_seeds_differ(self):
        def final(seed):
            p, params = cluster(seed=seed)
            solver = NBodySolver(params)
            sim.simulate(p, solver, 50)
            return p.pos.copy()

        assert not np.array_equal(final(7), final(8))


# ── Rendering ────────────────────────────────────────────────────────────


class TestRender:
    def test_png_dimensions(self):
        from src.render import nbody_image, fixed_bounds

        p, params = orbits(n=10, seed=0)
        bounds = fixed_bounds(p)
        img = nbody_image(p, bounds, 120, 80)
        assert img.size == (120, 80)

    def test_trail_gif(self, tmp_path):
        from src.render import nbody_trail_gif, fixed_bounds

        p, params = cluster(n=30, seed=0)
        bounds = fixed_bounds(p)
        solver = NBodySolver(params)
        frames = sim.simulate(p, solver, 30, record_every=5)
        out = tmp_path / "trail.gif"
        n = nbody_trail_gif(frames, bounds, str(out), 60, 60)
        assert n >= 3 and out.exists()

    def test_render_ascii_nbody(self):
        from src.render import render_ascii_nbody, fixed_bounds

        p, params = disk(n=30, seed=1)
        bounds = fixed_bounds(p)
        solver = NBodySolver(params)
        sim.simulate(p, solver, 30)
        text = render_ascii_nbody(p, bounds, cols=50, rows=20)
        rows = text.split("\n")
        assert len(rows) == 20 and all(len(r) == 50 for r in rows)


# ── Quadtree overlay ─────────────────────────────────────────────────────


class TestQuadtreeOverlay:
    def test_iter_cells_covers_tree(self):
        p, params = disk(n=50, seed=1)
        root = build_tree(p.pos, p.mass)
        cells = list(iter_cells(root))
        assert len(cells) >= 3

    def test_quadtree_gif(self, tmp_path):
        from src.render import nbody_trail_gif, fixed_bounds

        p, params = disk(n=30, seed=1)
        bounds = fixed_bounds(p)
        solver = NBodySolver(params)
        frames = sim.simulate(p, solver, 30, record_every=5)
        out = tmp_path / "qt.gif"
        n = nbody_trail_gif(frames, bounds, str(out), 60, 60)
        assert n >= 3 and out.exists()

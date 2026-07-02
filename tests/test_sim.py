"""Tests for the shared simulation loop."""

import numpy as np

from src import sim
from src.nbody import NBodyParams, NBodySolver
from src.particles import Particles
from src.sph import SPHSolver
from src.scenarios import dambreak, orbits


def test_simulate_returns_correct_frame_count():
    p, params = orbits(n=10, seed=0)
    solver = NBodySolver(params)
    frames = sim.simulate(p, solver, 50, record_every=10)
    assert len(frames) == 6  # initial + 5 recorded


def test_simulate_no_recording():
    p, params = orbits(n=10, seed=0)
    solver = NBodySolver(params)
    frames = sim.simulate(p, solver, 50, record_every=0)
    assert len(frames) == 0


def test_simulate_snapshots_are_copies():
    p, params = orbits(n=10, seed=0)
    solver = NBodySolver(params)
    frames = sim.simulate(p, solver, 20, record_every=10)
    # modifying p after should not change the recorded frames
    orig = frames[0].pos.copy()
    p.pos += 999
    assert np.array_equal(frames[0].pos, orig)


def test_sph_solver_works_with_sim_loop():
    p, params = dambreak(dx=16.0)
    solver = SPHSolver(params)
    frames = sim.simulate(p, solver, 30, record_every=10)
    assert len(frames) == 4  # initial + 3 recorded
    # all particles still in bounds
    xmin, xmax, ymin, ymax = params.bounds
    assert (p.pos[:, 0] >= xmin - 2).all() and (p.pos[:, 0] <= xmax + 2).all()

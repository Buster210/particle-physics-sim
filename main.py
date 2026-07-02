"""Particle Physics Sim — CLI.

Two engines, one interface::

    python main.py sph dambreak          # SPH fluid → PNG
    python main.py nbody orbits           # N-body gravity → PNG
    python main.py demo                   # run both + GIFs + ASCII
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from src import render, scenarios, sim
from src.nbody import NBodyParams, NBodySolver, accel_barnes_hut, interaction_count, total_energy
from src.sph import SPHParams, SPHSolver
from src.spatial import neighbors_brute, neighbors_grid


# ── SPH commands ─────────────────────────────────────────────────────────


def cmd_sph(args):
    p, params = scenarios.make_sph(args.scenario)
    solver = SPHSolver(params)
    os.makedirs("out", exist_ok=True)
    t0 = time.time()
    sim.simulate(p, solver, args.steps)
    render.render_sph_image(p, params, threshold=1.0, radius=13).save(f"out/sph_{args.scenario}.png")
    elapsed = time.time() - t0
    print(f"sph {args.scenario}: {p.n} particles, {args.steps} steps → out/sph_{args.scenario}.png [{elapsed:.1f}s]")
    return 0


def cmd_sph_gif(args):
    p, params = scenarios.make_sph(args.scenario)
    solver = SPHSolver(params)
    os.makedirs("out", exist_ok=True)
    frames = sim.simulate(p, solver, args.steps, record_every=6)
    path = f"out/sph_{args.scenario}.gif"
    n = render.render_sph_gif(frames, params, path, radius=13, threshold=1.0, duration=55, style="velocity")
    print(f"wrote {path} ({n} frames)")
    return 0


# ── N-body commands ──────────────────────────────────────────────────────


def cmd_nbody(args):
    p, params = scenarios.make_nbody(args.scenario, n=args.bodies, seed=args.seed)
    solver = NBodySolver(params, use_barnes_hut=True)
    os.makedirs("out", exist_ok=True)
    e0 = total_energy(p, params)
    t0 = time.time()
    sim.simulate(p, solver, args.steps)
    drift = abs((total_energy(p, params) - e0) / e0)
    bounds = render.fixed_bounds(p)
    render.nbody_image(p, bounds, 600, 600).save(f"out/nbody_{args.scenario}.png")
    elapsed = time.time() - t0
    print(f"nbody {args.scenario}: {p.n} bodies, energy drift {drift * 100:.2f}% → out/nbody_{args.scenario}.png [{elapsed:.1f}s]")
    return 0


def cmd_nbody_gif(args):
    p, params = scenarios.make_nbody(args.scenario, n=args.bodies, seed=args.seed)
    solver = NBodySolver(params)
    os.makedirs("out", exist_ok=True)
    bounds = render.fixed_bounds(p)
    frames = sim.simulate(p, solver, args.steps, record_every=4)
    path = f"out/nbody_{args.scenario}.gif"
    render.nbody_trail_gif(frames, bounds, path, 500, 500)
    print(f"wrote {path} ({len(frames)} frames)")
    return 0


# ── Demo command ─────────────────────────────────────────────────────────


def cmd_demo(_args):
    out = Path("out")
    out.mkdir(exist_ok=True)

    print("=== SPH fluid ===")
    for name in ("dambreak", "droplet", "slosh"):
        p, params = scenarios.make_sph(name)
        solver = SPHSolver(params)
        t0 = time.time()
        sim.simulate(p, solver, 360)
        render.render_sph_image(p, params, threshold=1.0, radius=13).save(out / f"{name}.png")
        print(f"  {name:9s}: {p.n} particles → out/{name}.png  [{time.time() - t0:.1f}s]")

    print("\n  velocity-painted dam-break GIF…")
    p, params = scenarios.make_sph("dambreak")
    solver = SPHSolver(params)
    frames = sim.simulate(p, solver, 360, record_every=6)
    render.render_sph_gif(frames, params, str(out / "dambreak.gif"), radius=13, threshold=1.0, duration=55, style="velocity")
    print(f"  wrote out/dambreak.gif ({len(frames)} frames)")

    print("\n  ASCII (settled dam break):")
    print(render.render_ascii(p.pos, params, cols=72, rows=18, radius=3))

    print("\n=== N-body gravity ===")
    for name in ("orbits", "disk"):
        p, params = scenarios.make_nbody(name, seed=1)
        solver = NBodySolver(params)
        e0 = total_energy(p, params)
        sim.simulate(p, solver, 150)
        drift = abs((total_energy(p, params) - e0) / e0)
        bounds = render.fixed_bounds(p)
        render.nbody_image(p, bounds, 600, 600).save(out / f"{name}.png")
        print(f"  {name}: {p.n} bodies, energy drift {drift * 100:.2f}% → out/{name}.png")

    print("\n  Barnes-Hut interaction count vs exact:")
    for nn in (200, 800, 2000):
        p, params = scenarios.make_nbody("cluster", n=nn, seed=0)
        ic = interaction_count(p.pos, p.mass, params)
        print(f"    N={nn:>4}: BH {ic:>8,}   exact {nn * (nn - 1):>10,}   ({nn * (nn - 1) / ic:.0f}x fewer)")

    print("\n  collision GIF…")
    p, params = scenarios.make_nbody("collision", n=500, seed=2)
    solver = NBodySolver(params)
    bounds = render.fixed_bounds(p)
    frames = sim.simulate(p, solver, 240, record_every=4)
    render.nbody_trail_gif(frames, bounds, str(out / "collision.gif"), 500, 500)
    print("  wrote out/collision.gif")

    print("\n  ASCII density (disk galaxy):")
    p, params = scenarios.make_nbody("disk", n=400, seed=1)
    solver = NBodySolver(params)
    sim.simulate(p, solver, 60)
    bounds = render.fixed_bounds(p)
    print(render.render_ascii_nbody(p, bounds, cols=60, rows=24))

    return 0


# ── Grid validation command ──────────────────────────────────────────────


def cmd_grid_check(args):
    rng = np.random.default_rng(args.seed)
    pos = rng.uniform(0, 200, size=(args.particles, 2))
    g = neighbors_grid(pos, 16.0)
    b = neighbors_brute(pos, 16.0)
    print(f"grid: {len(g)} pairs, brute: {len(b)} pairs, match: {g == b}")
    return 0 if g == b else 1


# ── Parser ───────────────────────────────────────────────────────────────


def build_parser():
    p = argparse.ArgumentParser(description="Particle Physics Sim — SPH fluid + N-body gravity")
    sub = p.add_subparsers(dest="cmd", required=True)

    # sph
    sph_p = sub.add_parser("sph", help="Run SPH fluid simulation")
    sph_p.add_argument("scenario", choices=["dambreak", "droplet", "slosh"])
    sph_p.add_argument("--steps", type=int, default=360)
    sph_p.set_defaults(func=cmd_sph)

    sph_gif = sub.add_parser("sph-gif", help="Render SPH fluid as GIF")
    sph_gif.add_argument("scenario", choices=["dambreak", "droplet", "slosh"])
    sph_gif.add_argument("--steps", type=int, default=360)
    sph_gif.set_defaults(func=cmd_sph_gif)

    # nbody
    nb_p = sub.add_parser("nbody", help="Run N-body gravity simulation")
    nb_p.add_argument("scenario", choices=["cluster", "orbits", "disk", "collision"])
    nb_p.add_argument("--bodies", type=int, default=None)
    nb_p.add_argument("--seed", type=int, default=0)
    nb_p.add_argument("--steps", type=int, default=150)
    nb_p.set_defaults(func=cmd_nbody)

    nb_gif = sub.add_parser("nbody-gif", help="Render N-body as trail GIF")
    nb_gif.add_argument("scenario", choices=["cluster", "orbits", "disk", "collision"])
    nb_gif.add_argument("--bodies", type=int, default=None)
    nb_gif.add_argument("--seed", type=int, default=0)
    nb_gif.add_argument("--steps", type=int, default=240)
    nb_gif.set_defaults(func=cmd_nbody_gif)

    # demo
    demo_p = sub.add_parser("demo", help="Run full demo (both engines)")
    demo_p.set_defaults(func=cmd_demo)

    # grid check
    gc_p = sub.add_parser("grid-check", help="Validate hash grid against brute force")
    gc_p.add_argument("--particles", type=int, default=400)
    gc_p.add_argument("--seed", type=int, default=1)
    gc_p.set_defaults(func=cmd_grid_check)

    return p


import numpy as np  # noqa: E402 (needed by grid-check)


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

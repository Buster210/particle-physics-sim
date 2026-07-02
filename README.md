# Particle Physics Sim

Two physics engines — **SPH fluid dynamics** and **gravitational N-body** — unified under one simulation loop with pluggable spatial backends.

![Dam break](out/dambreak.png)

> **SPH dam break**: a tall column of water collapses and surges up the far wall. Velocity-painted — calm pools are deep indigo, fast sheets are cyan, crests are white-hot.

![Orbits](out/orbits.png)

> **N-body orbits**: a central star with 40 planets on near-circular orbits, rendered as additive glow particles.

## Quick Start

```bash
uv sync                          # install dependencies (NumPy + Pillow)
uv run python main.py demo       # run both engines → PNGs + GIFs + ASCII
```

Or run individual engines:

```bash
uv run python main.py sph dambreak          # SPH fluid → PNG
uv run python main.py nbody orbits           # N-body gravity → PNG
uv run python main.py sph-gif dambreak       # SPH → animated GIF
uv run python main.py nbody-gif collision    # N-body → trail GIF
```

Requires Python ≥ 3.13 and [uv](https://docs.astral.sh/uv/).

## What it does

**SPH (Smoothed-Particle Hydrodynamics):** Simulates liquid as thousands of particles. Each particle carries mass; smoothing kernels spread influence to neighbours so a continuous density field emerges → pressure pushes crowded particles apart → viscosity smooths velocity → gravity pulls down → wall collisions. The result: water that **sloshes, splashes, and settles**.

**N-body gravity:** Hundreds to thousands of point masses orbiting, colliding, and spiralling under mutual gravitation. The **Barnes-Hut algorithm** approximates distant clusters via quadtree centre-of-mass, bringing force computation from O(N²) to O(N log N). A symplectic **leapfrog integrator** conserves energy over long runs.

Both share the same simulation loop: `build spatial → compute forces → integrate → record`.

## Architecture

```
src/
  particles.py   — unified Particles container (pos, vel, mass)
  sim.py         — shared simulation loop + Solver protocol
  spatial.py     — HashGrid (fixed-radius) + Barnes-Hut quadtree
  sph.py         — SPH fluid solver (poly6/spiky/viscosity kernels)
  nbody.py       — N-body gravity solver (exact + Barnes-Hut)
  render.py      — metaball (SPH) + glow (N-body) rendering
  scenarios.py   — initial conditions for both engines
main.py          — CLI: sph, nbody, demo, grid-check
```

## Scenarios

| Engine | Scenario | What happens |
|--------|----------|-------------|
| SPH | `dambreak` | Water column collapses and surges up the far wall |
| SPH | `droplet` | Falling droplet makes a crown splash |
| SPH | `slosh` | Half-filled tank under sideways gravity |
| N-body | `orbits` | Central star with planets on near-circular orbits |
| N-body | `disk` | Rotating disk galaxy with central mass |
| N-body | `cluster` | Cold cloud collapses and virializes |
| N-body | `collision` | Two clusters launched toward each other |

## Demo output

Running `uv run python main.py demo` generates:

- `out/dambreak.png`, `out/droplet.png`, `out/slosh.png` — SPH fluid snapshots
- `out/dambreak.gif` — velocity-painted dam-break animation (61 frames)
- `out/orbits.png`, `out/disk.png` — N-body gravity snapshots
- `out/collision.gif` — two-cluster collision trail animation
- ASCII density views printed to terminal

## Tests

35 tests covering:
- SPH kernels (poly6 normalisation, spiky gradient, viscosity support)
- Hash grid vs brute-force neighbour search
- SPH density, pressure, dam-break dynamics
- Barnes-Hut quadtree (mass/COM aggregation, subdivision)
- N-body force accuracy (BH vs exact), energy conservation
- Momentum conservation (exact forces)
- Rendering (PNG dimensions, GIF multi-frame, ASCII output)
- Shared simulation loop (frame recording, copy semantics)

```bash
uv run pytest tests/ -v
```

## Performance

| N | Barnes-Hut interactions | Exact O(N²) | Speedup |
|---|------------------------|-------------|---------|
| 200 | ~2,400 | 39,800 | 17× |
| 800 | ~12,000 | 639,200 | 53× |
| 2000 | ~35,000 | 3,998,000 | 114× |

## Dependencies

Managed by [uv](https://docs.astral.sh/uv/) via `pyproject.toml`:

- Python ≥ 3.13
- NumPy (simulation)
- Pillow (rendering)
- pytest (testing, dev only)

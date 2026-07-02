# Particle Physics Sim — Spec

## Overview

**Particle Physics Sim** merges two physics engines — SPH fluid dynamics (`splash`) and gravitational N-body (`gravity`) — into a single project with a shared simulation loop and pluggable spatial backends.

## What was merged

| Source | Engine | Key algorithm |
|--------|--------|--------------|
| `splash` | SPH fluid | poly6/spiky/viscosity kernels, spatial hash grid, semi-implicit Euler |
| `gravity` | N-body gravity | Barnes-Hut quadtree O(N log N), symplectic leapfrog integrator |

## Shared architecture

Both engines follow the same simulation loop:

```
for each step:
    build spatial structure (hash grid or quadtree)
    compute forces (SPH pressure+viscosity or gravitational)
    integrate (Euler or leapfrog)
    optionally record a snapshot
```

The `Particles` container and `sim.simulate()` loop are engine-agnostic. Each engine provides its own `Solver` with a `step(particles)` method.

## Modules

| Module | Purpose |
|--------|---------|
| `particles.py` | Unified state container: pos, vel, mass arrays |
| `sim.py` | Shared loop + Solver protocol |
| `spatial.py` | HashGrid (fixed-radius) + Barnes-Hut quadtree |
| `sph.py` | SPH fluid: kernels, density/pressure, forces, collisions |
| `nbody.py` | N-body: exact O(N²) + Barnes-Hut, leapfrog, diagnostics |
| `render.py` | Metaball (SPH) + glow (N-body) rendering |
| `scenarios.py` | 7 initial conditions (3 SPH, 4 N-body) |
| `main.py` | CLI: sph, nbody, sph-gif, nbody-gif, demo, grid-check |

## Tests

35 tests across 4 files:
- `test_sph.py` — kernels, grid, density/pressure, dam-break dynamics, rendering
- `test_nbody.py` — quadtree, forces, energy/momentum conservation, scenarios, rendering
- `test_sim.py` — simulation loop frame recording, copy semantics

## Demo

`python main.py demo` generates PNG snapshots, animated GIFs, and ASCII density views for both engines. The velocity-painted dam-break GIF and collision trail GIF are the headline Twitter assets.

## Status

Implementation complete. All 35 tests pass. Demo generates valid output.

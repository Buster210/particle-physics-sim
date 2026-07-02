"""Spatial acceleration structures — hash grid and Barnes-Hut quadtree.

Two backends, same purpose: given N particles, find the neighbours that matter
so force computation avoids the O(N²) all-pairs scan.

* **HashGrid** — O(N) expected for fixed-radius queries (SPH).
* **BarnesHutTree** — O(N log N) approximate for 1/r² gravity.
"""

from __future__ import annotations

import numpy as np


# ── Spatial hash grid (fixed-radius) ─────────────────────────────────────


class HashGrid:
    """Uniform grid that buckets particles into cells of side *cell_size*.

    ``candidates(i)`` returns indices in the 3×3 block around particle *i*
    (caller still needs a distance check).
    """

    def __init__(self, positions: np.ndarray, cell_size: float):
        self.cell = cell_size
        cells = np.floor(positions / cell_size).astype(np.int64)
        self._cells = cells
        self.buckets: dict[tuple[int, int], list[int]] = {}
        for idx, (cx, cy) in enumerate(cells):
            self.buckets.setdefault((int(cx), int(cy)), []).append(idx)

    def candidates(self, i: int) -> np.ndarray:
        cx, cy = self._cells[i]
        out: list[int] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                bucket = self.buckets.get((int(cx) + dx, int(cy) + dy))
                if bucket:
                    out.extend(bucket)
        return np.asarray(out, dtype=np.int64)


def neighbors_grid(
    positions: np.ndarray, h: float
) -> set[tuple[int, int]]:
    """All unordered pairs (i<j) within distance *h*, via the hash grid."""
    grid = HashGrid(positions, h)
    h2 = h * h
    pairs: set[tuple[int, int]] = set()
    for i in range(len(positions)):
        cand = grid.candidates(i)
        cand = cand[cand > i]
        if len(cand) == 0:
            continue
        d = positions[cand] - positions[i]
        within = cand[np.einsum("ij,ij->i", d, d) < h2]
        for j in within:
            pairs.add((i, int(j)))
    return pairs


def neighbors_brute(
    positions: np.ndarray, h: float
) -> set[tuple[int, int]]:
    """All unordered pairs (i<j) within distance *h*, O(N²) reference."""
    h2 = h * h
    pairs: set[tuple[int, int]] = set()
    n = len(positions)
    for i in range(n):
        d = positions[i + 1 :] - positions[i]
        within = np.nonzero(np.einsum("ij,ij->i", d, d) < h2)[0]
        for j in within:
            pairs.add((i, i + 1 + int(j)))
    return pairs


# ── Barnes-Hut quadtree ──────────────────────────────────────────────────

_MAX_DEPTH = 48


class _Node:
    __slots__ = ("cx", "cy", "half", "depth", "bodies", "children", "mass", "com")

    def __init__(self, cx: float, cy: float, half: float, depth: int = 0):
        self.cx = cx
        self.cy = cy
        self.half = half
        self.depth = depth
        self.bodies: list[int] = []
        self.children: list[_Node] | None = None
        self.mass = 0.0
        self.com: np.ndarray | None = None

    @property
    def size(self) -> float:
        return 2.0 * self.half

    def _subdivide(self) -> None:
        h = self.half / 2.0
        d = self.depth + 1
        self.children = [
            _Node(self.cx - h, self.cy - h, h, d),
            _Node(self.cx + h, self.cy - h, h, d),
            _Node(self.cx - h, self.cy + h, h, d),
            _Node(self.cx + h, self.cy + h, h, d),
        ]

    def _child_for(self, p: np.ndarray) -> _Node:
        east = p[0] >= self.cx
        north = p[1] >= self.cy
        return self.children[(2 if north else 0) + (1 if east else 0)]

    def insert(self, i: int, pos: np.ndarray) -> None:
        if self.children is not None:
            self._child_for(pos[i]).insert(i, pos)
            return
        if not self.bodies or self.depth >= _MAX_DEPTH:
            self.bodies.append(i)
            return
        self._subdivide()
        for b in self.bodies:
            self._child_for(pos[b]).insert(b, pos)
        self.bodies = []
        self._child_for(pos[i]).insert(i, pos)

    def aggregate(self, pos: np.ndarray, mass: np.ndarray) -> None:
        if self.children is None:
            if self.bodies:
                m = float(mass[self.bodies].sum())
                self.mass = m
                self.com = (pos[self.bodies] * mass[self.bodies, None]).sum(axis=0) / m
            else:
                self.mass = 0.0
                self.com = np.array([self.cx, self.cy])
            return
        total = 0.0
        acc = np.zeros(2)
        for ch in self.children:
            ch.aggregate(pos, mass)
            total += ch.mass
            if ch.mass > 0:
                acc += ch.com * ch.mass
        self.mass = total
        self.com = acc / total if total > 0 else np.array([self.cx, self.cy])


def build_tree(pos: np.ndarray, mass: np.ndarray) -> _Node:
    lo, hi = pos.min(axis=0), pos.max(axis=0)
    cx, cy = (lo + hi) / 2.0
    half = max(float((hi - lo).max()) / 2.0, 1e-9) * 1.05 + 1e-9
    root = _Node(cx, cy, half)
    for i in range(len(pos)):
        root.insert(i, pos)
    root.aggregate(pos, mass)
    return root


def iter_cells(root: _Node):
    """Yield every node depth-first."""
    stack = [root]
    while stack:
        nd = stack.pop()
        yield nd
        if nd.children is not None:
            stack.extend(nd.children)

"""Rendering for both physics backends.

* SPH → metaball density field, velocity-painted surface, foam.
* N-body → additive glow particles with hot-colour ramp, trail GIFs.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from .particles import Particles

# ── Colour ramps ─────────────────────────────────────────────────────────

_BG = np.array([8, 12, 24], dtype=np.float64)
_DEEP = np.array([12, 58, 138], dtype=np.float64)
_MID = np.array([32, 120, 232], dtype=np.float64)
_RIM = np.array([170, 225, 255], dtype=np.float64)

_V_CALM = np.array([14, 40, 120], dtype=np.float64)
_V_FAST = np.array([40, 205, 230], dtype=np.float64)
_V_HOT = np.array([238, 250, 255], dtype=np.float64)

_ASCII_RAMP = " .:-=+*#%@"

_HOT_RAMP = np.array(
    [
        [0, 0, 0],
        [30, 0, 80],
        [80, 0, 160],
        [160, 20, 60],
        [220, 80, 0],
        [255, 180, 0],
        [255, 255, 180],
        [255, 255, 255],
    ],
    dtype=float,
)

_FOAM_MASK_CACHE: dict = {}


def _foam_mask(height: int, width: int) -> np.ndarray:
    key = (height, width)
    if key not in _FOAM_MASK_CACHE:
        rng = np.random.default_rng(42)
        _FOAM_MASK_CACHE[key] = rng.random((height, width)) > 0.92
    return _FOAM_MASK_CACHE[key]


def _project(pos, params, width, height):
    xmin, xmax, ymin, ymax = params.bounds
    px = ((pos[:, 0] - xmin) / (xmax - xmin) * (width - 1)).astype(int)
    py = ((pos[:, 1] - ymin) / (ymax - ymin) * (height - 1)).astype(int)
    return px, py


# ── SPH metaball rendering ───────────────────────────────────────────────


def density_field(pos, params, width, height, radius=11):
    px, py = _project(pos, params, width, height)
    field = np.zeros((height, width), dtype=np.float64)
    for i in range(len(pos)):
        x0 = max(0, px[i] - radius)
        x1 = min(width, px[i] + radius + 1)
        y0 = max(0, py[i] - radius)
        y1 = min(height, py[i] + radius + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d2 = (xx - px[i]) ** 2 + (yy - py[i]) ** 2
        stamp = np.exp(-d2 / (2 * (radius / 3) ** 2))
        field[y0:y1, x0:x1] += stamp
    return field


def density_speed_fields(pos, vel, params, width, height, radius=11):
    px, py = _project(pos, params, width, height)
    speed = np.sqrt((vel * vel).sum(axis=1))
    field = np.zeros((height, width), dtype=np.float64)
    speed_field = np.zeros((height, width), dtype=np.float64)
    for i in range(len(pos)):
        x0 = max(0, px[i] - radius)
        x1 = min(width, px[i] + radius + 1)
        y0 = max(0, py[i] - radius)
        y1 = min(height, py[i] + radius + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d2 = (xx - px[i]) ** 2 + (yy - py[i]) ** 2
        stamp = np.exp(-d2 / (2 * (radius / 3) ** 2))
        field[y0:y1, x0:x1] += stamp
        speed_field[y0:y1, x0:x1] += stamp * speed[i]
    return field, speed_field


def _lerp(a, b, t):
    return a + (b - a) * t[:, None]


def colorize(field, threshold=0.9):
    t = np.clip((field - threshold * field.max()) / (field.max() * (1 - threshold) + 1e-12), 0, 1)
    img = np.zeros((*field.shape, 3), dtype=np.float64)
    deep = t < 0.5
    rim = ~deep
    img[deep] = _lerp(_BG, _DEEP, t[deep] * 2)
    img[rim] = _lerp(_MID, _RIM, (t[rim] - 0.5) * 2)
    return img.astype(np.uint8)


def colorize_velocity(field, speed, threshold=0.9, vmax=None):
    t = np.clip((field - threshold * field.max()) / (field.max() * (1 - threshold) + 1e-12), 0, 1)
    if vmax is None:
        nonzero = speed[field > 0]
        vmax = float(np.percentile(nonzero, 98)) if len(nonzero) > 0 else 1.0
    s = np.clip(speed / (vmax + 1e-12), 0, 1)
    img = np.zeros((*field.shape, 3), dtype=np.float64)
    for c in range(3):
        v = s * (t > 0.01)
        img[:, :, c] = np.where(
            v < 0.5,
            _V_CALM[c] + (v * 2) * (_V_FAST[c] - _V_CALM[c]),
            _V_FAST[c] + ((v - 0.5) * 2) * (_V_HOT[c] - _V_FAST[c]),
        )
    img *= t[:, :, None]
    mask = _foam_mask(*field.shape) & (t > 0.3) & (s > 0.6)
    img[mask] = [240, 250, 255]
    return img.astype(np.uint8)


def render_sph_image(
    p: Particles,
    params,
    width=480,
    height=320,
    radius=11,
    threshold=0.9,
    velocities=None,
    style="classic",
    vmax=None,
):
    if style == "velocity" and velocities is not None:
        field, speed = density_speed_fields(p.pos, velocities, params, width, height, radius)
        return Image.fromarray(colorize_velocity(field, speed, threshold, vmax))
    field = density_field(p.pos, params, width, height, radius)
    return Image.fromarray(colorize(field, threshold))


def render_sph_gif(
    frames, params, path, width=480, height=320, radius=11, threshold=0.9, duration=50, style="classic"
) -> int:
    if not frames:
        return 0
    images = [
        render_sph_image(f, params, width, height, radius, threshold, style=style)
        for f in frames
    ]
    images[0].save(path, save_all=True, append_images=images[1:], duration=duration, loop=0)
    return len(images)


def render_ascii(pos, params, cols=72, rows=24, radius=3, threshold=0.6):
    field = density_field(pos, params, cols, rows, radius)
    lo, hi = field.min(), field.max()
    norm = (field - lo) / (hi - lo + 1e-12)
    lines = []
    for r in range(rows):
        line = "".join(_ASCII_RAMP[min(int(norm[r, c] * (len(_ASCII_RAMP) - 1)), len(_ASCII_RAMP) - 1)] for c in range(cols))
        lines.append(line)
    return "\n".join(lines)


# ── N-body glow rendering ────────────────────────────────────────────────


def _hot_colormap(norm):
    norm = np.clip(norm, 0, 1)
    idx = norm * (len(_HOT_RAMP) - 1)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, len(_HOT_RAMP) - 1)
    frac = idx - lo
    return (_HOT_RAMP[lo] * (1 - frac[:, :, None]) + _HOT_RAMP[hi] * frac[:, :, None]).astype(np.uint8)


def _splat(buf, p: Particles, lo, hi, w, h):
    extent = hi - lo
    extent[extent == 0] = 1
    px = ((p.pos[:, 0] - lo[0]) / extent[0] * (w - 1)).astype(int)
    py = ((p.pos[:, 1] - lo[1]) / extent[1] * (h - 1)).astype(int)
    mask = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    weight = np.sqrt(p.mass[mask])
    np.add.at(buf, (py[mask], px[mask]), weight * 0.4)


def nbody_image(p: Particles, bounds, w=600, h=600, gamma=0.45):
    lo, hi = np.asarray(bounds[0]), np.asarray(bounds[1])
    buf = np.zeros((h, w))
    _splat(buf, p, lo, hi, w, h)
    norm = buf / (buf.max() + 1e-12)
    return Image.fromarray(_hot_colormap(norm**gamma))


def fixed_bounds(p: Particles, margin=1.4):
    lo, hi = p.bounds()
    c = (lo + hi) / 2
    half = max(float((hi - lo).max()) / 2.0, 1.0) * margin
    return c - half, c + half


class TrailRenderer:
    def __init__(self, bounds, w=600, h=600, decay=0.82, gamma=0.45):
        self.lo, self.hi = np.asarray(bounds[0]), np.asarray(bounds[1])
        self.w, self.h = w, h
        self.decay = decay
        self.gamma = gamma
        self.buf = np.zeros((h, w))

    def render(self, p: Particles):
        self.buf *= self.decay
        _splat(self.buf, p, self.lo, self.hi, self.w, self.h)
        norm = self.buf / (self.buf.max() + 1e-12)
        return Image.fromarray(_hot_colormap(norm**self.gamma))


def nbody_trail_gif(frames, bounds, path, w=500, h=500, duration=70) -> int:
    tr = TrailRenderer(bounds, w, h)
    images = [tr.render(f) for f in frames]
    if images:
        images[0].save(path, save_all=True, append_images=images[1:], duration=duration, loop=0)
    return len(images)


def render_ascii_nbody(p: Particles, bounds, cols=64, rows=28):
    lo, hi = np.asarray(bounds[0]), np.asarray(bounds[1])
    extent = hi - lo
    extent[extent == 0] = 1
    buf = np.zeros((rows, cols))
    px = ((p.pos[:, 0] - lo[0]) / extent[0] * (cols - 1)).astype(int)
    py = ((p.pos[:, 1] - lo[1]) / extent[1] * (rows - 1)).astype(int)
    mask = (px >= 0) & (px < cols) & (py >= 0) & (py < rows)
    np.add.at(buf, (py[mask], px[mask]), p.mass[mask])
    norm = buf / (buf.max() + 1e-12)
    ramp = " .:-=+*#%@"
    lines = []
    for r in range(rows):
        line = "".join(ramp[min(int(norm[r, c] * (len(ramp) - 1)), len(ramp) - 1)] for c in range(cols))
        lines.append(line)
    return "\n".join(lines)

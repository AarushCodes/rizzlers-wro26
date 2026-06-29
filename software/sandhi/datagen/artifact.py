"""Hero-artifact base geometry (D2).

Placeholder stand-in for the hardware build's photogrammetry geometry (the Sandhi design spec D5). The
fracture generator (:mod:`sandhi.datagen.fracture`) tessellates these outlines
into fragments. Three styles span the spec's panel / tile / sculpture-fragment
range (§19.1). All polygons are returned closed-open (no repeated last vertex),
centred on the origin, millimetres. Swap this module for the hardware build's real outline
when it lands — nothing downstream changes.
"""

from __future__ import annotations

import numpy as np

from sandhi.rng import rng_for

# Whole-artifact span kept ~170 mm so 6–8 sub-fragments stay <~80 mm and scatter
# cleanly into the 300 mm bed (spec §5.5).
STYLES = ("panel", "tile", "sculpture")


def _rounded_rect(w: float, h: float, r: float, n_arc: int = 6) -> np.ndarray:
    """Axis-aligned rectangle with rounded corners, centred on origin."""
    hw, hh = w / 2.0, h / 2.0
    corners = [(hw - r, hh - r), (-hw + r, hh - r), (-hw + r, -hh + r), (hw - r, -hh + r)]
    starts = [0.0, 90.0, 180.0, 270.0]
    pts = []
    for (cx, cy), a0 in zip(corners, starts):
        for k in range(n_arc + 1):
            a = np.radians(a0 + 90.0 * k / n_arc)
            pts.append((cx + r * np.cos(a), cy + r * np.sin(a)))
    return np.array(pts, dtype=float)


def artifact_polygon(style: str, set_index: int) -> np.ndarray:
    """Return the base outline (N,2) mm for a style, deterministically varied."""
    g = rng_for("dataset", 9999, set_index)  # outline-shape stream
    if style == "panel":
        w = 142.0 + g.uniform(-7, 7)
        h = 95.0 + g.uniform(-5, 5)
        return _rounded_rect(w, h, r=7.0)
    if style == "tile":
        s = 124.0 + g.uniform(-5, 5)
        return _rounded_rect(s, s, r=5.0)
    if style == "sculpture":
        # Smooth irregular blob: radial profile with low-frequency variation.
        n = 36
        base_r = 70.0
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
        # sum of a few harmonics for an organic but smooth (low-curvature) outline
        radius = np.full(n, base_r)
        for k in (2, 3, 5):
            amp = g.uniform(3, 9)
            phase = g.uniform(0, 2 * np.pi)
            radius += amp * np.sin(k * ang + phase)
        radius = np.clip(radius, 46.0, 80.0)
        pts = np.stack([radius * np.cos(ang), radius * np.sin(ang)], axis=1)
        return pts
    raise ValueError(f"unknown style {style!r}")


def style_for_set(set_index: int) -> str:
    """Round-robin the three styles across sets (panel/tile/sculpture)."""
    return STYLES[set_index % len(STYLES)]

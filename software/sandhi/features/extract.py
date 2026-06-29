"""Fragment extraction: frame → Fragment objects with labelled edges (D3).

This is the full §8 vision pipeline entry point used by the matcher, solver,
twin, and simulator. Its only inputs are individual fragment silhouettes — no
assembled-artifact image ever reaches it (the no-reference guarantee, §8.4).
"""

from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon

from sandhi.config import CFG
from sandhi.features.contour import resample_closed
from sandhi.features.edges import classify_edges
from sandhi.models import Fragment
from sandhi.perception.segmentation import Detection, segment

DS = float(CFG.features.ds_mm)


def fragment_from_contour(frag_id: int, contour_mm: np.ndarray) -> Fragment:
    """Build a Fragment (resampled contour + labelled edges) from a raw contour."""
    resampled = resample_closed(contour_mm, DS)
    edges, _pts, _is_frac = classify_edges(frag_id, resampled)
    poly = Polygon(resampled)
    if not poly.is_valid:
        poly = poly.buffer(0)
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda g: g.area)
    c = poly.centroid
    frag = Fragment(
        frag_id=frag_id,
        contour=resampled,
        area_mm2=float(poly.area),
        centroid=np.array([c.x, c.y]),
        edges=edges,
    )
    frag._polygon = poly
    return frag


def fragments_from_image(image_gray: np.ndarray
                         ) -> tuple[list[Fragment], list[Detection]]:
    """Segment a frame and build a Fragment per detected blob."""
    dets = segment(image_gray)
    frags = [fragment_from_contour(i, d.contour_mm) for i, d in enumerate(dets)]
    return frags, dets

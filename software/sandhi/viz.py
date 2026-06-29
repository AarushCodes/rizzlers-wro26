"""Shared visualisation (twin canvas, hero images, anti-scripting figure).

Renders the reconstruction with a per-seam confidence heatmap, highlighted gaps,
and ask-conservator flags — the §13 twin content, produced headlessly with
OpenCV so it works in CI and exports the report's hero images.
"""

from __future__ import annotations

import colorsys

import cv2
import numpy as np

from sandhi.config import CFG
from sandhi.models import AssemblyResult, Fragment


def _heatmap_color(conf: float) -> tuple[int, int, int]:
    """Confidence → BGR (red=low, green=high)."""
    good = np.array(CFG.twin.heatmap_good[::-1], float)   # RGB→BGR
    bad = np.array(CFG.twin.heatmap_bad[::-1], float)
    t = float(np.clip((conf - 0.4) / 0.6, 0, 1))
    c = bad * (1 - t) + good * t
    return tuple(int(v) for v in c)


def _fit_transform(pts_list, px, margin=60):
    allp = np.vstack(pts_list)
    lo = allp.min(axis=0)
    hi = allp.max(axis=0)
    span = max(hi - lo)
    scale = (px - 2 * margin) / max(span, 1e-3)
    off = np.array([margin, margin]) - lo * scale + \
        (np.array([px - 2 * margin, px - 2 * margin]) - (hi - lo) * scale) / 2

    def tf(p):
        return (p * scale + off).astype(np.int32)
    return tf


def render_reconstruction(frags: list[Fragment], result: AssemblyResult,
                          title: str = "Reconstruction", px: int | None = None
                          ) -> np.ndarray:
    """Render the assembled reconstruction with heatmap + gaps + flags + metrics."""
    px = px or int(CFG.twin.canvas_px)
    img = np.full((px, px, 3), 28, np.uint8)
    frags_by_id = {f.frag_id: f for f in frags}
    placed = result.placements
    if not placed:
        cv2.putText(img, "no placement", (40, px // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (200, 200, 200), 2)
        return img

    polys = {fid: pl.transform.apply(frags_by_id[fid].contour)
             for fid, pl in placed.items()}
    tf = _fit_transform(list(polys.values()), px)

    # placed fragments
    n = len(polys)
    for k, (fid, poly) in enumerate(polys.items()):
        col = tuple(int(255 * c) for c in colorsys.hsv_to_rgb(k / max(n, 1), 0.35, 0.95))
        pts = tf(poly)
        cv2.fillPoly(img, [pts], col)
        cv2.polylines(img, [pts], True, (15, 15, 15), 1)

    # per-seam confidence heatmap (thick coloured line along the contact)
    for (a, b), conf in result.seam_confidence.items():
        pa, pb = polys[a], polys[b]
        from scipy.spatial import cKDTree
        d, idx = cKDTree(pb).query(pa)
        contact = pa[d < 1.4]
        col = _heatmap_color(conf)
        for p in tf(contact):
            cv2.circle(img, tuple(p), 2, col, -1)

    # ambiguous seams → "Ask conservator"
    for amb in result.ambiguities:
        a, b = amb.frag_ids
        if a in polys and b in polys:
            mid = tf((polys[a].mean(0) + polys[b].mean(0)) / 2)[None][0]
            cv2.circle(img, tuple(mid), 12, (0, 215, 255), 2)
            cv2.putText(img, "? Ask conservator", (mid[0] + 14, mid[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 215, 255), 1)

    # gaps (unplaced / missing pieces)
    if result.gaps:
        cv2.putText(img, f"GAP x{len(result.gaps)} (left for conservator)",
                    (20, px - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 200, 255), 2)

    # metrics panel
    mean_conf = float(np.mean(list(result.seam_confidence.values()))) \
        if result.seam_confidence else 0.0
    completeness = 100.0 * len(placed) / max(result.n_pieces, 1)
    lines = [
        title,
        f"pieces placed: {len(placed)}/{result.n_pieces}",
        f"mean seam confidence: {mean_conf:.2f}",
        f"completeness: {completeness:.0f}%",
        f"solve time: {result.solve_time_s:.2f}s",
        f"gaps: {len(result.gaps)}   ambiguous: {len(result.ambiguities)}",
    ]
    for i, t in enumerate(lines):
        cv2.putText(img, t, (16, 28 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6 if i == 0 else 0.5, (240, 240, 240), 2 if i == 0 else 1)
    return img


def render_detection(image_gray: np.ndarray, frags: list[Fragment],
                     px: int | None = None) -> np.ndarray:
    """Live-feed style image: detected fragments outlined on the bed."""
    px = px or int(CFG.twin.canvas_px)
    base = cv2.cvtColor(cv2.resize(image_gray, (px, px)), cv2.COLOR_GRAY2BGR)
    sx = px / image_gray.shape[1]
    for f in frags:
        for e in f.edges:
            col = (60, 60, 230) if e.is_fracture else (60, 200, 60)
            pts = (e.points / CFG.scale.mm_per_px * sx).astype(np.int32)
            cv2.polylines(base, [pts], False, col, 2)
    cv2.putText(base, f"detected fragments: {len(frags)} (red=fracture green=original)",
                (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return base

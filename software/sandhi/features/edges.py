"""Edge classification & segmentation (spec §8.3).

Splits a fragment's resampled contour into labelled boundary edges:
**fracture** (high local curvature variance — irregular break face) vs
**original** (smooth artifact outline). Edge boundaries fall at label
transitions and at structural corners (Voronoi vertices), the latter found by
tangent-turning so crack texture is not mistaken for a corner.

Only fracture↔fracture edge pairs are ever matched (search-space pruning).
"""

from __future__ import annotations

import numpy as np

from sandhi.config import CFG
from sandhi.features.curvature import curvature_profile, local_variance, tangent_turning
from sandhi.geometry import polyline_length
from sandhi.models import EdgeSegment

DS = float(CFG.features.ds_mm)


def _detect_corners(turn: np.ndarray, thresh: float, min_sep: int) -> list[int]:
    """Non-max-suppressed indices where tangent turning marks a corner."""
    cand = np.where(turn > thresh)[0]
    if len(cand) == 0:
        return []
    order = cand[np.argsort(turn[cand])[::-1]]
    accepted: list[int] = []
    n = len(turn)
    for i in order:
        if all(min((abs(i - j)), n - abs(i - j)) >= min_sep for j in accepted):
            accepted.append(int(i))
    return sorted(accepted)


def classify_edges(frag_id: int, contour_mm: np.ndarray
                   ) -> tuple[list[EdgeSegment], np.ndarray, np.ndarray]:
    """Return (edges, resampled_contour, per_point_fracture_mask).

    The resampled contour and point mask are returned so callers can score
    edge-label accuracy and build the fragment polygon.
    """
    pts = contour_mm  # already resampled by the caller (extract.py)
    n = len(pts)
    k1 = curvature_profile(pts, DS, CFG.features.curvature_sigma_mm[0], closed=True)
    k2 = curvature_profile(pts, DS, CFG.features.curvature_sigma_mm[1], closed=True)

    win = int(round(CFG.features.edge_window_mm / DS))
    lvar = local_variance(k1, win, closed=True)
    is_frac = lvar > float(CFG.features.fracture_curv_var_thresh)

    turn = tangent_turning(pts, DS, CFG.features.corner_span_mm, closed=True)
    corners = _detect_corners(turn, float(CFG.features.corner_turn_deg),
                              int(round(CFG.features.corner_min_sep_mm / DS)))

    # Edges are MAXIMAL fracture/original runs (split only at label transitions).
    # This is robust for REAL fragments — it needs no fragile corner detection on
    # a noisy boundary. Each fragment's fracture run may span several seams; the
    # DP matcher locates the shared seam as a local sub-alignment within the run.
    trans = [i for i in range(n) if is_frac[i] != is_frac[i - 1]]
    if len(trans) == 0:
        splits = sorted(corners[:2]) if len(corners) >= 2 else [0, n // 2]
    else:
        splits = sorted(set(trans))
        if len(splits) < 2:
            splits = sorted(set(trans) | {(trans[0] + n // 2) % n})

    edges: list[EdgeSegment] = []
    eid = 0
    min_len = float(CFG.features.min_edge_len_mm)
    raw: list[tuple[int, int, str, np.ndarray]] = []
    for a, b in zip(splits, splits[1:] + [splits[0] + n]):
        idx = np.arange(a, b) % n
        frac_frac = float(is_frac[idx].mean())
        label = "fracture" if frac_frac >= 0.5 else "original"
        raw.append((a % n, b % n, label, idx))

    # Merge edges shorter than min_len into their previous neighbour (gentle —
    # keeps the maximal fracture runs the matcher needs intact).
    merged: list[tuple[str, np.ndarray]] = []
    for a, b, label, idx in raw:
        seg_pts = pts[idx]
        if polyline_length(seg_pts) < min_len and merged:
            prev_label, prev_idx = merged[-1]
            merged[-1] = (prev_label, np.concatenate([prev_idx, idx]))
        else:
            merged.append((label, idx))

    for label, idx in merged:
        seg_pts = pts[idx]
        edges.append(EdgeSegment(
            frag_id=frag_id,
            edge_id=eid,
            points=seg_pts,
            label=label,
            curvature=k1[idx],
            curvature2=k2[idx],
            length_mm=polyline_length(seg_pts),
            idx_span=(int(idx[0]), int(idx[-1]) + 1),
        ))
        eid += 1

    return edges, pts, is_frac

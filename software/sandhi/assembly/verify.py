"""Per-addition verification for the assembly solver (spec §10, SHALL).

Three independent gates, every one of which must pass before a fragment is
placed:
  • RANSAC inlier ratio ≥ 0.6 on the matched boundary points.
  • Shapely polygon overlap ≤ 2 % of piece area.
  • Loop-closure: if the new piece touches ≥ 2 placed pieces, the composed
    transforms must agree within 1.5 mm / 1°.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

from sandhi.config import CFG
from sandhi.geometry import Transform2D
from sandhi.models import Fragment, MatchCandidate


def inlier_ratio(edge_a_pts: np.ndarray, edge_b_pts: np.ndarray,
                 T_ba: Transform2D, thresh: float | None = None) -> float:
    """RANSAC inlier ratio over the matched CONTACT region (spec §10).

    Measured among B-edge points that lie in the contact band of A after T_ba —
    NOT over the whole edge. Maximal-run edges span several seams, so only the
    shared sub-seam overlaps; scoring the whole edge would spuriously fail correct
    matches. Within the contact band, the fraction within ``thresh`` is the inlier
    ratio (≈1 for a clean seam, low for a coincidental alignment).
    """
    thresh = float(CFG.solver.ransac_thresh_mm) if thresh is None else thresh
    if len(edge_a_pts) == 0 or len(edge_b_pts) == 0:
        return 0.0
    tree = cKDTree(edge_a_pts)
    d, _ = tree.query(T_ba.apply(edge_b_pts), k=1)
    contact = d < max(3.0 * thresh, 2.0)        # the overlapping seam band
    if contact.sum() < 4:
        return 0.0
    return float((d[contact] < thresh).mean())


def overlap_fraction(new_poly: Polygon, placed_polys: list[Polygon]) -> float:
    """Max overlap area between the new piece and any placed piece / piece area."""
    np_ = new_poly if new_poly.is_valid else new_poly.buffer(0)
    if np_.is_empty or np_.area <= 0:
        return 1.0
    worst = 0.0
    for p in placed_polys:
        pp = p if p.is_valid else p.buffer(0)
        if pp.is_empty or pp.area <= 0:
            continue
        try:
            inter = np_.intersection(pp)
        except Exception:
            try:
                inter = np_.buffer(0).intersection(pp.buffer(0))
            except Exception:
                continue
        if not inter.is_empty:
            worst = max(worst, inter.area / np_.area)
    return worst


def loop_closure_ok(T_direct: Transform2D, T_alt: Transform2D
                    ) -> tuple[bool, float, float]:
    """Check two independently-composed transforms agree (1.5 mm / 1°)."""
    err = T_direct.inverse().compose(T_alt)
    pos = float(np.hypot(err.tx, err.ty))
    ang = abs(((err.theta_deg + 180) % 360) - 180)
    ok = (pos <= float(CFG.solver.loop_closure_pos_mm)
          and ang <= float(CFG.solver.loop_closure_deg))
    return ok, pos, ang


def contact_metric(poly_a: np.ndarray, poly_b: np.ndarray,
                   contact_tol: float = 1.2) -> tuple[float, int]:
    """Shared-boundary contact between two placed polygons (global coords).

    Returns (mean gap over contacting points, number of contacting points) —
    used to derive final adjacency from geometry, independent of the matcher.
    """
    tree = cKDTree(poly_a)
    d, _ = tree.query(poly_b, k=1)
    contact = d < contact_tol
    n = int(contact.sum())
    gap = float(d[contact].mean()) if n > 0 else float("inf")
    return gap, n

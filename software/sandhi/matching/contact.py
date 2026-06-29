"""Contact-maximization matcher (revamp; spec §9, RECALL-oriented generator).

The classical curvature-residual matcher tops out ~70 % recall on eroded Voronoi
seams because, *in isolation*, a single break is geometrically ambiguous — many
fragment pairs can be slid against each other to touch with a low residual
(measured: every false pair admits a long-contact pose). The decisive,
*material-agnostic* signal is therefore not per-pair score but **global
consensus** — which the solver (`assembly/solver.py`) supplies.

This module's job is RECALL: for every fragment pair, cast a broad net of pose
seeds (curvature/Hough over a fine rotation grid + endpoint alignment + the DP
complementary-curvature seed), refine each with contiguity-gated ICP, then emit
**multiple distinct candidate poses** ranked by physical boundary-CONTACT length
minus interpenetration. The true pose only has to appear *somewhere* in this
multi-hypothesis pool; the consensus solver selects it.

Contact = longest contiguous run of one contour's points lying within
``contact_tol_mm`` of the other; interpenetration = boundary length lying
strictly inside the other piece (fast rasterised inside-test). Both are universal
rigid-body quantities, so this generalises directly to real fragments.
CPU-only, deterministic, no ML.
"""

from __future__ import annotations

import numpy as np
import cv2
from scipy.spatial import cKDTree

from sandhi.config import CFG
from sandhi.geometry import Transform2D, umeyama_rigid
from sandhi.models import Fragment, MatchCandidate
from sandhi.matching import geometric as G

DS = float(CFG.features.ds_mm)


# --------------------------------------------------------------------------
# fast geometry helpers
# --------------------------------------------------------------------------
class _Raster:
    """Rasterised fragment mask for O(1) point-in-polygon (interpenetration)."""

    __slots__ = ("mask", "ox", "oy", "res", "H", "W")

    def __init__(self, contour: np.ndarray, res: float = 0.5, pad: float = 3.0):
        lo = contour.min(0) - pad
        hi = contour.max(0) + pad
        self.ox, self.oy, self.res = float(lo[0]), float(lo[1]), float(res)
        self.W = int((hi[0] - lo[0]) / res) + 2
        self.H = int((hi[1] - lo[1]) / res) + 2
        self.mask = np.zeros((self.H, self.W), np.uint8)
        pix = np.round((contour - [self.ox, self.oy]) / res).astype(np.int32)
        cv2.fillPoly(self.mask, [pix], 1)

    def inside(self, pts: np.ndarray) -> np.ndarray:
        j = np.round((pts[:, 0] - self.ox) / self.res).astype(int)
        i = np.round((pts[:, 1] - self.oy) / self.res).astype(int)
        ok = (i >= 0) & (i < self.H) & (j >= 0) & (j < self.W)
        out = np.zeros(len(pts), bool)
        ii, jj = i[ok], j[ok]
        out[ok] = self.mask[ii, jj] > 0
        return out


def _longest_run_circular(mask: np.ndarray) -> int:
    """Longest contiguous run of True in a circular boolean array (vectorised)."""
    n = len(mask)
    if not mask.any():
        return 0
    if mask.all():
        return n
    m = np.concatenate([mask, mask]).astype(np.int8)
    d = np.diff(np.concatenate([[0], m, [0]]))
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    runs = ends - starts
    return int(min(runs.max(), n)) if len(runs) else 0


def _pose_key(T: Transform2D):
    return (round(T.tx / float(CFG.matching.pose_dedup_mm)),
            round(T.ty / float(CFG.matching.pose_dedup_mm)),
            round(((T.theta_deg + 180) % 360 - 180) / float(CFG.matching.pose_dedup_deg)))


def _dedup(poses):
    """Collapse near-identical poses; keep one representative per cluster."""
    seen = {}
    for item in poses:
        k = _pose_key(item[0])
        if k not in seen:
            seen[k] = item
    return list(seen.values())


# --------------------------------------------------------------------------
# per-fragment precompute
# --------------------------------------------------------------------------
class _FragInfo:
    __slots__ = ("frag", "tree", "raster", "edges")

    def __init__(self, frag: Fragment):
        self.frag = frag
        self.tree = cKDTree(frag.contour)
        self.raster = _Raster(frag.contour)
        # per fracture edge: (edge, kd-tree on its points, tangent angles)
        self.edges = [(e, cKDTree(e.points), G._tangent_angles(e.points, DS))
                      for e in frag.fracture_edges]


# --------------------------------------------------------------------------
# candidate generation
# --------------------------------------------------------------------------
def _seed_transforms(ea, treeAe, thA, eb):
    """Broad pose-seed net for one fracture-edge pair (b-local → a-local)."""
    Aedge = ea.points
    Br = eb.points[::-1]
    thBr = G._tangent_angles(Br, DS)
    grid = int(CFG.matching.contact_rot_grid_deg)
    cap = int(CFG.matching.contact_seeds_per_edge)
    seeds = [T for _v, T in G._hough_seeds(Aedge, Br, thA, thBr, DS, 2,
                                           grid_deg=grid, max_seeds=cap)]
    # endpoint-alignment seeds (catch short seams Hough voting misses)
    aends = np.array([Aedge[0], Aedge[-1]])
    for pb in ((Br[0], Br[-1]), (Br[-1], Br[0])):
        try:
            seeds.append(umeyama_rigid(np.array(pb), aends))
        except Exception:
            pass
    # DP complementary-curvature seed
    dp = G.match_edges_dp(ea, eb)
    if dp is not None:
        seeds.append(dp.transform)
    return seeds


def _pair_candidates(fa_info: _FragInfo, fb_info: _FragInfo) -> list[MatchCandidate]:
    fa, fb = fa_info.frag, fb_info.frag
    tol = float(CFG.matching.contact_tol_mm)
    min_seam = float(CFG.matching.contact_min_seam_mm)
    max_gap = float(CFG.matching.contact_max_gap_mm)
    pen_frac_max = float(CFG.matching.contact_pen_frac_max)
    conf_scale = float(CFG.matching.contact_conf_scale_mm)

    # 1) gather + refine seeds from every fracture-edge pair
    raw = []
    for (ea, treeAe, thA) in fa_info.edges:
        for (eb, _tb, _thb) in fb_info.edges:
            for T0 in _seed_transforms(ea, treeAe, thA, eb):
                T, _res, _ninl = G._icp_polish(eb.points[::-1], ea.points, T0, treeAe)
                raw.append((T, ea.edge_id, eb.edge_id))
    if not raw:
        return []

    # 2) score distinct poses by full-contour contact − interpenetration
    treeA = fa_info.tree
    rasterA = fa_info.raster
    Bcontour = fb.contour
    scored = []
    for (T, eid_a, eid_b) in _dedup(raw):
        Bc = T.apply(Bcontour)
        d, _ = treeA.query(Bc)
        inc = d < tol
        run = _longest_run_circular(inc)
        clen = run * DS
        if clen < min_seam:
            continue
        gap = float(d[inc].mean()) if inc.any() else 9.9
        if gap > max_gap:
            continue
        inside = rasterA.inside(Bc)
        pen = float(((d > tol) & inside).sum()) * DS    # interpenetrating boundary length
        if pen > pen_frac_max * clen:
            continue
        # confidence: longer + tighter contact ⇒ higher. Bounded to (0,1).
        lf = min(1.0, clen / (2.0 * min_seam))
        conf = float(np.exp(-gap / conf_scale) * (0.55 + 0.45 * lf))
        overlap_frac = pen / max(clen, 1e-6)
        scored.append(MatchCandidate(
            frag_a=fa.frag_id, frag_b=fb.frag_id, edge_a=eid_a, edge_b=eid_b,
            transform=T, residual_mm=gap, overlap_frac=overlap_frac,
            score=-clen, confidence=conf, contact_mm=clen))

    scored.sort(key=lambda c: -c.contact_mm)
    return scored[: int(CFG.matching.pair_top_k)]


def match_fragments_contact(frags: list[Fragment]) -> list[MatchCandidate]:
    """Multi-hypothesis contact matcher over all fragment pairs (recall-oriented)."""
    info = {f.frag_id: _FragInfo(f) for f in frags}
    ids = sorted(info)
    out: list[MatchCandidate] = []
    for ai in range(len(ids)):
        for bi in range(ai + 1, len(ids)):
            out.extend(_pair_candidates(info[ids[ai]], info[ids[bi]]))
    return out

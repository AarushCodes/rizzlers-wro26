"""Pairwise fragment matcher — pure geometry (spec §9.1 baseline + §9.2 DP).

Two methods, selectable via ``[matching] method``:

* ``"xcorr"`` — naive curvature/Hough cross-correlation seeding + ICP (§9.1).
  The baseline; it cannot reason through material loss and tops out ~67% TPR.
* ``"dp"`` — **DP complementary-curvature matching** (§9.2, the sanctioned
  escalation). Complementary seams satisfy ``κ_a(s) ≈ −κ_b_rev(s)`` (convex meets
  concave); a gap-tolerant local dynamic-programming alignment (Smith–Waterman
  with a per-skipped-sample penalty, ``g = 1.5 mm`` of arc length) finds the
  shared seam through erosion and the 1–2 missing chips, then a rigid fit +
  gated ICP refine. Coarsened to ds_eff = 1 mm and lightly pruned to stay
  ≤ 20 ms/pair. Deterministic; CPU-only.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from sandhi.config import CFG
from sandhi.geometry import Transform2D, umeyama_rigid
from sandhi.models import EdgeSegment, Fragment, MatchCandidate

_ICP_INLIER_GATE_MM = 1.5
_MIN_CORR_PTS = 4


# --------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------
def _tangent_angles(pts: np.ndarray, ds: float, sigma_mm: float = 1.0) -> np.ndarray:
    sig = max(sigma_mm / ds, 0.6)
    dx = gaussian_filter1d(pts[:, 0], sig, order=1, mode="nearest")
    dy = gaussian_filter1d(pts[:, 1], sig, order=1, mode="nearest")
    return np.arctan2(dy, dx)


def _wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2 * np.pi) - np.pi


def _longest_true_run(mask: np.ndarray) -> tuple[int, int]:
    """[start, end) of the longest contiguous True run (vectorised)."""
    if not mask.any():
        return 0, 0
    m = mask.astype(np.int8)
    d = np.diff(np.concatenate(([0], m, [0])))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    k = int(np.argmax(ends - starts))
    return int(starts[k]), int(ends[k])


def _icp_polish(src: np.ndarray, dst: np.ndarray, T0: Transform2D,
                tree: cKDTree) -> tuple[Transform2D, float, int]:
    """Contiguity-constrained gate-annealed nearest-neighbour ICP refine."""
    T = T0
    for gate in CFG.matching.icp_gate_schedule_mm:
        for _ in range(4):
            s = T.apply(src)
            d, idx = tree.query(s, k=1)
            rs, re = _longest_true_run(d <= gate)
            if re - rs < _MIN_CORR_PTS:
                break
            sl = slice(rs, re)
            Tn = umeyama_rigid(src[sl], dst[idx[sl]])
            step = (abs(Tn.tx - T.tx) + abs(Tn.ty - T.ty)
                    + abs(Tn.theta_deg - T.theta_deg))
            T = Tn
            if step < float(CFG.matching.icp_tol_mm):
                break
    s = T.apply(src)
    d, _ = tree.query(s, k=1)
    rs, re = _longest_true_run(d < _ICP_INLIER_GATE_MM)
    ninl = re - rs
    residual = float(d[rs:re].mean()) if ninl > 0 else float(d.mean())
    return T, residual, int(ninl)


def _finalise(edge_a, edge_b, T, residual, ninl, na, nb, ds) -> MatchCandidate | None:
    min_pts = max(_MIN_CORR_PTS, int(CFG.matching.min_match_len_mm / ds))
    if residual > float(CFG.matching.max_residual_mm) or ninl < min_pts:
        return None
    matched_len = ninl * ds
    overlap = ninl / min(na, nb)
    bonus = float(CFG.matching.overlap_bonus_weight) * (matched_len / (na * ds))
    score = residual - bonus
    scale = float(CFG.matching.confidence_residual_scale_mm)
    lf = min(1.0, matched_len / (2.0 * float(CFG.matching.min_match_len_mm)))
    confidence = float(np.exp(-residual / scale) * (0.7 + 0.3 * lf))
    return MatchCandidate(
        frag_a=edge_a.frag_id, frag_b=edge_b.frag_id,
        edge_a=edge_a.edge_id, edge_b=edge_b.edge_id,
        transform=T, residual_mm=residual, overlap_frac=overlap,
        score=score, confidence=confidence)


# --------------------------------------------------------------------------
# DP complementary-curvature matcher (§9.2)
# --------------------------------------------------------------------------
def _sw_complementary(ka1, ka2, kb1, kb2, base, lam, gap):
    """Smith–Waterman local alignment on complementary curvature; returns
    (corr_a_idx, corr_b_idx, score). Match reward is high where κ_a ≈ −κ_b_rev."""
    na, nb = len(ka1), len(kb1)
    H = np.zeros((na + 1, nb + 1))
    ptr = np.zeros((na + 1, nb + 1), np.int8)   # 1 diag, 2 i-gap, 3 j-gap
    best_val, bi, bj = 0.0, 0, 0
    for i in range(1, na + 1):
        a1 = ka1[i - 1]; a2 = ka2[i - 1]
        Hi = H[i]; Hp = H[i - 1]; Pi = ptr[i]
        for j in range(1, nb + 1):
            s = base - (abs(a1 + kb1[j - 1]) + lam * abs(a2 + kb2[j - 1]))
            diag = Hp[j - 1] + s
            up = Hp[j] - gap
            left = Hi[j - 1] - gap
            m = diag
            p = 1
            if up > m:
                m, p = up, 2
            if left > m:
                m, p = left, 3
            if m <= 0.0:
                m, p = 0.0, 0
            Hi[j] = m
            Pi[j] = p
            if m > best_val:
                best_val, bi, bj = m, i, j
    ca, cb = [], []
    i, j = bi, bj
    while i > 0 and j > 0 and H[i, j] > 0:
        p = ptr[i, j]
        if p == 1:
            ca.append(i - 1); cb.append(j - 1); i -= 1; j -= 1
        elif p == 2:
            i -= 1
        elif p == 3:
            j -= 1
        else:
            break
    return ca[::-1], cb[::-1], best_val


def _coarse_ok(ea: EdgeSegment, eb: EdgeSegment) -> bool:
    """Cheap pre-DP prune: reject obvious non-matches by turning-density ratio."""
    ta = float(np.mean(np.abs(ea.curvature))) + 1e-6
    tb = float(np.mean(np.abs(eb.curvature))) + 1e-6
    r = min(ta, tb) / max(ta, tb)
    return r >= (1.0 - float(CFG.matching.prune_turning_tol))


def match_edges_dp(edge_a: EdgeSegment, edge_b: EdgeSegment) -> MatchCandidate | None:
    if not (edge_a.is_fracture and edge_b.is_fracture):
        return None
    A = edge_a.points
    Br = edge_b.points[::-1]
    na, nb = len(A), len(Br)
    ds = float(CFG.features.ds_mm)
    if na < _MIN_CORR_PTS or nb < _MIN_CORR_PTS or not _coarse_ok(edge_a, edge_b):
        return None

    st = 2                                   # coarsen to ds_eff = 1 mm
    ka1 = edge_a.curvature[::st]; ka2 = edge_a.curvature2[::st]
    kb1f = edge_b.curvature[::-1][::st]; kb2f = edge_b.curvature2[::-1][::st]
    Ac = A[::st]; Brc = Br[::st]
    base = float(CFG.matching.dp_match_curv_tol)
    lam = float(CFG.matching.dp_lambda)
    gap = float(CFG.matching.dp_gap_penalty)
    min_coarse = max(4, int(CFG.matching.min_match_len_mm / (ds * st)))

    # Single complementary-sign convention (CCW contours fix it: κ_a ≈ −κ_b_rev).
    # Refine ONLY on the DP's ordered correspondence — NOT NN-ICP, which
    # anti-correlates across the gap on interlocking teeth and drifts even a
    # correct seed. Robust trim handles a few bad pairs.
    ca, cb, _score = _sw_complementary(ka1, ka2, kb1f, kb2f, base, lam, gap)
    if len(ca) < min_coarse:
        return None
    src = Brc[cb]; dst = Ac[ca]
    try:
        T = umeyama_rigid(src, dst)
    except Exception:
        return None
    for _ in range(3):
        d = np.linalg.norm(T.apply(src) - dst, axis=1)
        keep = d <= max(np.percentile(d, 80), _ICP_INLIER_GATE_MM)
        if keep.sum() < min_coarse:
            break
        T = umeyama_rigid(src[keep], dst[keep])
    d = np.linalg.norm(T.apply(src) - dst, axis=1)
    inl = d < _ICP_INLIER_GATE_MM
    ninl = int(inl.sum()) * st               # fine-sample units
    residual = float(d[inl].mean()) if inl.any() else float(d.mean())
    return _finalise(edge_a, edge_b, T, residual, ninl, na, nb, ds)


# --------------------------------------------------------------------------
# xcorr / Hough baseline (§9.1)
# --------------------------------------------------------------------------
def _hough_seeds(A, Br, thA, thBr, ds, min_votes, grid_deg=None, max_seeds=None):
    na, nb = len(A), len(Br)
    step = max(2, int(round(1.5 / ds)))
    ia = np.arange(0, na, step)
    ib = np.arange(0, nb, step)
    tol = np.radians(15.0)
    grid = int(grid_deg if grid_deg is not None else CFG.matching.rot_grid_deg)
    seeds = []
    for deg in range(0, 360, grid):
        theta = np.radians(deg)
        R = Transform2D(0.0, 0.0, float(deg))
        BrR = R.apply(Br)[ib]
        dth = _wrap(thA[ia][:, None] - (thBr[ib][None, :] + theta))
        rows, cols = np.where(np.abs(dth) < tol)
        if len(rows) < min_votes:
            continue
        ts = A[ia][rows] - BrR[cols]
        keys = np.round(ts / 2.5).astype(np.int64)
        keys1d = keys[:, 0] * 100003 + keys[:, 1]
        uniq, inv, counts = np.unique(keys1d, return_inverse=True, return_counts=True)
        for o in np.argsort(counts)[::-1][:2]:
            if counts[o] < min_votes:
                break
            members = inv == o
            try:
                seeds.append((int(counts[o]),
                              umeyama_rigid(Br[ib[cols[members]]], A[ia[rows[members]]])))
            except Exception:
                pass
    seeds.sort(key=lambda s: -s[0])
    if max_seeds is not None:
        seeds = seeds[:max_seeds]
    return seeds


def match_edges_xcorr(edge_a: EdgeSegment, edge_b: EdgeSegment) -> MatchCandidate | None:
    if not (edge_a.is_fracture and edge_b.is_fracture):
        return None
    A = edge_a.points
    Br = edge_b.points[::-1]
    na, nb = len(A), len(Br)
    if na < _MIN_CORR_PTS or nb < _MIN_CORR_PTS:
        return None
    ds = float(CFG.features.ds_mm)
    min_pts = max(_MIN_CORR_PTS, int(CFG.matching.min_match_len_mm / ds))
    min_votes = max(4, int(min_pts / max(2, int(round(1.5 / ds)))))
    seeds = _hough_seeds(A, Br, _tangent_angles(A, ds), _tangent_angles(Br, ds),
                         ds, min_votes)
    if not seeds:
        return None
    tree = cKDTree(A)
    best = None
    for _v, T0 in seeds[: max(8, int(CFG.matching.n_seed_lags))]:
        T, residual, ninl = _icp_polish(Br, A, T0, tree)
        if residual > float(CFG.matching.max_residual_mm):
            continue
        key = (ninl, -residual)
        if best is None or key > best[0]:
            best = (key, T, residual, ninl)
    if best is None:
        return None
    return _finalise(edge_a, edge_b, best[1], best[2], best[3], na, nb, ds)


# --------------------------------------------------------------------------
# dispatch
# --------------------------------------------------------------------------
def match_edges(edge_a: EdgeSegment, edge_b: EdgeSegment,
                method: str | None = None) -> MatchCandidate | None:
    m = method or str(CFG.matching.method)
    if m == "xcorr":
        return match_edges_xcorr(edge_a, edge_b)
    return match_edges_dp(edge_a, edge_b)


def match_fragments(frags: list[Fragment], method: str | None = None
                    ) -> list[MatchCandidate]:
    m = method or str(CFG.matching.method)
    if m == "contact":
        from sandhi.matching.contact import match_fragments_contact
        return match_fragments_contact(frags)
    top_k = int(CFG.matching.top_k)
    methods = ("dp", "xcorr") if m == "combined" else (m,)
    out: list[MatchCandidate] = []
    for fa in frags:
        for ea in fa.fracture_edges:
            cands: list[MatchCandidate] = []
            for fb in frags:
                if fb.frag_id == fa.frag_id:
                    continue
                for eb in fb.fracture_edges:
                    for mm in methods:
                        mc = match_edges(ea, eb, mm)
                        if mc is not None:
                            cands.append(mc)
            cands.sort(key=lambda m: m.score)
            out.extend(cands[:top_k])
    return out


def best_per_pair(cands: list[MatchCandidate]) -> dict[tuple[int, int], MatchCandidate]:
    best: dict[tuple[int, int], MatchCandidate] = {}
    for mc in cands:
        key = mc.pair_key
        if key not in best or mc.score < best[key].score:
            best[key] = mc
    return best

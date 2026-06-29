"""Global assembly solver — CONSENSUS ASSEMBLY (spec §10, robust revamp).

Why this is robust (and generalises to real fragments). A single fracture, in
isolation, is geometrically ambiguous: many fragment pairs can be slid against
each other to touch with a low residual (measured). So the solver does **not**
trust per-pair scores. Instead it reasons from two universal, material-agnostic
facts of rigid reassembly:

  1. **Cycle consistency** — the relative poses of a correct assembly compose to
     the identity around every loop. False matches almost never close a loop, so
     a hypothesis supported by many consistent triangles is almost certainly
     true. This is the precision mechanism, independent of the matcher.
  2. **Non-overlap** — two solid pieces cannot occupy the same space. Every
     placement is rejected if it interpenetrates the cluster (> 2 % area).

The pipeline: (a) build multi-hypothesis relative poses from the candidate pool,
(b) score each by cycle-consistency support, (c) grow the assembly with a beam,
preferring loop-closing (multi-link-consistent) additions under the hard
non-overlap constraint, (d) below the confidence floor *and* without consensus
support, **leave a flagged gap** (§12). Missing pieces stay open; closure is
never forced. Deterministic, CPU-only.

Note: global pose relaxation was tested (see LEARNINGS.MD #5) and removed — it
introduced drift under camera noise, causing wrong placements. The beam-search
poses (backed by cycle-consistency) are already accurate (0.39 mm median seam).
"""

from __future__ import annotations

import time
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

from sandhi.assembly import verify
from sandhi.config import CFG
from sandhi.geometry import Transform2D
from sandhi.models import AssemblyResult, Fragment, MatchCandidate, Placement, SeamFlag


# --------------------------------------------------------------------------
# relative-pose bookkeeping
# --------------------------------------------------------------------------
def _global_for_other(cand: MatchCandidate, placed_id: int,
                      Tp: Transform2D) -> tuple[int, Transform2D]:
    """Given one fragment of the candidate placed at Tp, return (other_id, Tother)."""
    T = cand.transform                       # maps frag_b-local → frag_a-local
    if placed_id == cand.frag_a:
        return cand.frag_b, Tp.compose(T)
    return cand.frag_a, Tp.compose(T.inverse())


def _rel_pose(cand: MatchCandidate, lo: int, hi: int) -> Transform2D:
    """Relative transform mapping hi-local → lo-local for sorted pair (lo, hi)."""
    if cand.frag_a == lo:                     # transform: hi(=b)-local → lo(=a)-local
        return cand.transform
    return cand.transform.inverse()           # frag_a==hi: invert lo→hi


def _pose_close(a: Transform2D, b: Transform2D, pos_tol: float, ang_tol: float) -> bool:
    if abs(a.tx - b.tx) > pos_tol or abs(a.ty - b.ty) > pos_tol:
        return False
    d = abs(((a.theta_deg - b.theta_deg + 180) % 360) - 180)
    return d <= ang_tol


# --------------------------------------------------------------------------
# cycle-consistency support
# --------------------------------------------------------------------------
def _cycle_support(frags_by_id, pair_cands) -> dict[int, int]:
    """Support[id(cand)] = # of consistent triangles the hypothesis participates in."""
    pos_tol = float(CFG.solver.cycle_pos_tol_mm)
    ang_tol = float(CFG.solver.cycle_deg_tol)
    support: dict[int, int] = {}
    ids = sorted(frags_by_id)
    _K = 2   # only top-2 hypotheses per pair (budget cap)
    for i, j, k in combinations(ids, 3):
        cij = pair_cands.get((i, j))
        cik = pair_cands.get((i, k))
        cjk = pair_cands.get((j, k))
        if not (cij and cik and cjk):
            continue
        Rij = [(_rel_pose(c, i, j), c) for c in cij[:_K]]
        Rik = [(_rel_pose(c, i, k), c) for c in cik[:_K]]
        Rjk = [(_rel_pose(c, j, k), c) for c in cjk[:_K]]
        for Tij, cij_c in Rij:
            for Tjk, cjk_c in Rjk:
                Tik_via_j = Tij.compose(Tjk)
                for Tik, cik_c in Rik:
                    if _pose_close(Tik, Tik_via_j, pos_tol, ang_tol):
                        for c in (cij_c, cjk_c, cik_c):
                            support[id(c)] = support.get(id(c), 0) + 1
    return support


# --------------------------------------------------------------------------
# partial-assembly state
# --------------------------------------------------------------------------
class _State:
    __slots__ = ("placed", "polys", "links", "contact", "shapely_polys")

    def __init__(self, placed, polys, links, contact):
        self.placed = placed       # frag_id -> Transform2D (global)
        self.polys = polys         # frag_id -> (N,2) transformed contour
        self.links = links         # frag_id -> # loop-closure links when added
        self.contact = contact     # cached total contact (mm) — lazy
        self.shapely_polys = None  # cached list[Polygon], built on first use

    def get_shapely_polys(self) -> list:
        if self.shapely_polys is None:
            self.shapely_polys = [Polygon(p).buffer(0) for p in self.polys.values()]
        return self.shapely_polys

    def key(self):
        return frozenset(self.placed)


def _min_contact_pts() -> int:
    return max(6, int(0.5 * CFG.matching.contact_min_seam_mm / CFG.features.ds_mm))


_CONTACT_TOL = 1.2          # mm — boundary band for solver contact counting


def _pair_contact_n(pa: np.ndarray, pb: np.ndarray) -> int:
    """# of pb points within _CONTACT_TOL of pa (shared-boundary contact count)."""
    d, _ = cKDTree(pa).query(pb)
    return int((d < _CONTACT_TOL).sum())


def _incremental_contact(parent_contact: float, u_poly, placed_polys) -> float:
    """parent total-contact + the new piece's contact with every placed piece."""
    mcp = _min_contact_pts()
    tree = cKDTree(u_poly)
    add = 0
    for p in placed_polys:
        d, _ = tree.query(p)
        n = int((d < _CONTACT_TOL).sum())
        if n >= mcp:
            add += n
    return parent_contact + add


def _total_contact(polys) -> float:
    ids = list(polys)
    tot = 0.0
    mcp = _min_contact_pts()
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            if _pair_contact_n(polys[ids[a]], polys[ids[b]]) >= mcp:
                tot += _pair_contact_n(polys[ids[a]], polys[ids[b]])
    return tot


def _state_score(st: _State) -> tuple:
    loops = sum(1 for v in st.links.values() if v >= 2)
    return (len(st.placed), loops, st.contact)


# --------------------------------------------------------------------------
# growth
# --------------------------------------------------------------------------
def _u_links(u, Gu, placed, pair_cands, exclude) -> int:
    """# of placed pieces (besides `exclude`) whose candidates agree with Gu."""
    pos = float(CFG.solver.loop_closure_pos_mm)
    ang = float(CFG.solver.loop_closure_deg)
    links = 0
    for q, Gq in placed.items():
        if q == exclude:
            continue
        for c in pair_cands.get(tuple(sorted((u, q))), []):
            o, Gu_alt = _global_for_other(c, q, Gq)
            if o == u and _pose_close(Gu, Gu_alt, pos, ang):
                links += 1
                break
    return links


def _candidate_adds(st: _State, frags_by_id, pair_cands, support):
    """All non-overlapping (u, Gu, links, support, contact_mm, via) additions."""
    overlap_max = float(CFG.solver.overlap_area_frac_max)
    placed_polys = st.get_shapely_polys()
    adds = []
    for u in set(frags_by_id) - set(st.placed):
        seen: list[Transform2D] = []
        for p in st.placed:
            for c in pair_cands.get(tuple(sorted((u, p))), []):
                o, Gu = _global_for_other(c, p, st.placed[p])
                if o != u or any(_pose_close(Gu, s, 2.0, 2.0) for s in seen):
                    continue
                upoly = frags_by_id[u].transformed_contour(Gu)
                if verify.overlap_fraction(Polygon(upoly), placed_polys) > overlap_max:
                    continue
                links = _u_links(u, Gu, st.placed, pair_cands, exclude=p)
                seen.append(Gu)
                adds.append((u, Gu, links, support.get(id(c), 0), c.contact_mm, p))
                if len(seen) >= 3:
                    break
            if len(seen) >= 3:
                break
    return adds


def _grow(seed_states, frags_by_id, pair_cands, support):
    beam_w = int(CFG.solver.beam_width)
    beam = list(seed_states)
    best = max(beam, key=_state_score)
    for _step in range(len(frags_by_id)):
        succ: dict[frozenset, _State] = {}
        progressed = False
        for st in beam:
            succ.setdefault(st.key(), st)
            adds = _candidate_adds(st, frags_by_id, pair_cands, support)
            if not adds:
                continue
            # prefer loop-closing, then cycle-supported, then long contact
            adds.sort(key=lambda x: (-x[2], -x[3], -x[4]))
            for u, Gu, links, sup, clen, p in adds[:beam_w]:
                upoly = frags_by_id[u].transformed_contour(Gu)
                placed = dict(st.placed); placed[u] = Gu
                polys = dict(st.polys); polys[u] = upoly
                lk = dict(st.links); lk[u] = links
                contact = _incremental_contact(st.contact, upoly,
                                               list(st.polys.values()))
                ns = _State(placed, polys, lk, contact)
                k = ns.key()
                if k not in succ:
                    succ[k] = ns
                    progressed = True
        beam = sorted(succ.values(), key=_state_score, reverse=True)[:beam_w]
        cb = max(beam, key=_state_score)
        if _state_score(cb) > _state_score(best):
            best = cb
        if not progressed:
            break
    return best


# --------------------------------------------------------------------------
# main entry
# --------------------------------------------------------------------------
def solve(frags: list[Fragment], candidates: list[MatchCandidate],
          set_id: str = "") -> AssemblyResult:
    t0 = time.perf_counter()
    frags_by_id = {f.frag_id: f for f in frags}

    pair_cands: dict[tuple[int, int], list[MatchCandidate]] = {}
    for c in candidates:
        pair_cands.setdefault(c.pair_key, []).append(c)
    for k in pair_cands:
        pair_cands[k].sort(key=lambda c: -c.contact_mm)

    support = _cycle_support(frags_by_id, pair_cands)

    # Seed broadly: highest cycle-support hypotheses, then long contact. Cycle
    # support (not per-pair confidence) is what separates correct from wrong.
    seed_list = sorted(candidates,
                       key=lambda c: (-support.get(id(c), 0), -c.contact_mm))
    seeds: list[_State] = []
    seen_pairs = set()
    for c in seed_list[: max(int(CFG.solver.n_seeds), 1)]:
        lo, hi = c.pair_key
        placed = {c.frag_a: Transform2D.identity()}
        o, To = _global_for_other(c, c.frag_a, placed[c.frag_a])
        placed[o] = To
        polys = {fid: frags_by_id[fid].transformed_contour(T)
                 for fid, T in placed.items()}
        st = _State(placed, polys, {c.frag_a: 0, o: 1}, 0.0)
        st.contact = _total_contact(polys)
        seeds.append(st)
    if not seeds:
        f0 = frags[0]
        seeds = [_State({f0.frag_id: Transform2D.identity()},
                        {f0.frag_id: f0.contour}, {f0.frag_id: 0}, 0.0)]

    best = _grow(seeds, frags_by_id, pair_cands, support)
    placed = dict(best.placed)
    placed_polys = {f: frags_by_id[f].transformed_contour(placed[f]) for f in placed}

    # Final adjacency: a placed pair is adjacent if (a) they physically contact
    # AND (b) there's a supporting candidate whose relative pose agrees with the
    # actual placed relative pose. This prevents incidental contact (non-adjacent
    # pieces nearby, or wrong candidates) from being claimed as solved seams.
    seam_conf: dict[tuple[int, int], float] = {}
    ids = sorted(placed)
    adj_pts = max(6, int(0.30 * CFG.matching.contact_min_seam_mm / CFG.features.ds_mm))
    pos_tol = float(CFG.solver.loop_closure_pos_mm)
    ang_tol = float(CFG.solver.loop_closure_deg)
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            i, j = ids[a], ids[b]
            gap, n = verify.contact_metric(placed_polys[i], placed_polys[j])
            if n < adj_pts or gap >= 1.2:
                continue
            # Check: does any candidate for (i,j) predict the actual placed
            # relative pose? This validates the adjacency claim.
            actual_rel = placed[i].inverse().compose(placed[j])
            best_conf = None
            for c in pair_cands.get((i, j), []):
                pred_rel = _rel_pose(c, i, j)
                if _pose_close(actual_rel, pred_rel, pos_tol, ang_tol):
                    if best_conf is None or c.confidence > best_conf:
                        best_conf = c.confidence
            if best_conf is not None:
                seam_conf[(i, j)] = best_conf

    order = list(best.placed.keys())       # seed-outward placement order
    placements = {
        fid: Placement(
            frag_id=fid, transform=placed[fid],
            confidence=float(np.mean([c for (x, y), c in seam_conf.items()
                                      if fid in (x, y)] or [1.0])),
            order=order.index(fid) if fid in order else len(order),
            touches=[y if x == fid else x for (x, y) in seam_conf if fid in (x, y)])
        for fid in placed}

    gaps = [SeamFlag(kind="gap", frag_ids=(fid, fid), confidence=0.0,
                     detail="no consensus-consistent link to the cluster — left for conservator")
            for fid in set(frags_by_id) - set(placed)]
    ambiguities = _detect_ambiguities(pair_cands, seam_conf, support)

    return AssemblyResult(
        set_id=set_id, placements=placements, seam_confidence=seam_conf,
        gaps=gaps, ambiguities=ambiguities, placement_order=order,
        solve_time_s=time.perf_counter() - t0, n_pieces=len(frags))


def _detect_ambiguities(pair_cands, seam_conf, support) -> list[SeamFlag]:
    tau = float(CFG.solver.tau_confidence_floor)
    margin = float(CFG.solver.ambiguity_margin)
    flags: list[SeamFlag] = []
    for pair, conf in seam_conf.items():
        if conf < tau + margin:
            flags.append(SeamFlag(kind="ambiguous", frag_ids=pair, confidence=conf,
                                  detail="marginal seam confidence — ask conservator"))
    return flags

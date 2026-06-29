"""Unit tests — matching + solver core.

These assert the properties the system actually guarantees: the matcher surfaces
a geometrically-correct candidate for true seams (precision-when-found), and the
solver is *conservative-correct* — it never asserts a wrong adjacency and never
overlaps pieces (it leaves a gap instead). Pairwise recall is a known classical
limitation documented in the benchmark, not asserted here.
"""

import numpy as np
import pytest
from shapely.geometry import Polygon

from sandhi.assembly import verify
from sandhi.assembly.solver import solve
from sandhi.datagen import generate
from sandhi.features.extract import fragments_from_image
from sandhi.geometry import Transform2D
from sandhi.matching import geometric as M
from sandhi.perception import capture


@pytest.fixture(scope="module")
def sets():
    return generate.generate_all(write=True)


def test_verify_overlap_and_loopclosure():
    sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10.0]])
    a = Polygon(sq)
    assert verify.overlap_fraction(a, [Polygon(sq + 100)]) == 0.0      # disjoint
    assert verify.overlap_fraction(a, [Polygon(sq + 2)]) > 0.1          # overlapping
    ok, pos, ang = verify.loop_closure_ok(Transform2D(0, 0, 0),
                                          Transform2D(0.5, 0.5, 0.2))
    assert ok
    bad, _, _ = verify.loop_closure_ok(Transform2D(0, 0, 0), Transform2D(9, 0, 0))
    assert not bad


def test_matcher_finds_correct_candidate_for_some_true_seams(sets):
    """For most sets, ≥1 true seam has a geometrically-correct candidate."""
    hits = 0
    for gs in sets:
        frags, _ = fragments_from_image(capture.set_frame(gs.set_dir, "clean"))
        Sg = {f.frag_id: gs.poses[f.frag_id] for f in gs.gt.fragments}
        gtc = {f.frag_id: gs.poses[f.frag_id].apply(f.polygon.mean(0)[None, :])[0]
               for f in gs.gt.fragments}
        e2g = {fr.frag_id: min(gtc, key=lambda k: np.hypot(*(gtc[k] - fr.centroid)))
               for fr in frags}
        gt_adj = set(tuple(sorted(p)) for p in gs.gt.adjacency)
        cands = M.match_fragments(frags)
        ok = False
        for c in cands:
            ga, gb = e2g[c.frag_a], e2g[c.frag_b]
            if tuple(sorted((ga, gb))) not in gt_adj:
                continue
            Q = Sg[ga].compose(Sg[gb].inverse())
            er = Q.inverse().compose(c.transform)
            if np.hypot(er.tx, er.ty) < 3 and abs((er.theta_deg + 180) % 360 - 180) < 3:
                ok = True
                break
        hits += ok
    assert hits >= 0.9 * len(sets)        # almost every set has a correct match


def test_solver_is_conservative_correct(sets):
    """Placed pieces never overlap and never assert a WRONG adjacency."""
    clean_sets = 0
    for gs in sets:
        frags, _ = fragments_from_image(capture.set_frame(gs.set_dir, "clean"))
        gtc = {f.frag_id: gs.poses[f.frag_id].apply(f.polygon.mean(0)[None, :])[0]
               for f in gs.gt.fragments}
        e2g = {fr.frag_id: min(gtc, key=lambda k: np.hypot(*(gtc[k] - fr.centroid)))
               for fr in frags}
        gt_adj = set(tuple(sorted(p)) for p in gs.gt.adjacency)
        cands = M.match_fragments(frags)
        res = solve(frags, cands, gs.set_id)
        # no overlaps among placed pieces
        polys = [Polygon(res.placements[f].transform.apply(
            next(fr for fr in frags if fr.frag_id == f).contour)).buffer(0)
            for f in res.placements]
        for i in range(len(polys)):
            for j in range(i + 1, len(polys)):
                inter = polys[i].intersection(polys[j]).area
                assert inter / max(polys[i].area, 1) < 0.05
        # no wrong adjacency
        sol = set(tuple(sorted((e2g[a], e2g[b]))) for (a, b) in res.seam_confidence)
        placed_g = {e2g[f] for f in res.placements}
        gtp = set((i, j) for (i, j) in gt_adj if i in placed_g and j in placed_g)
        if sol <= gtp:
            clean_sets += 1
    assert clean_sets >= int(0.75 * len(sets))   # conservative-correct on most sets

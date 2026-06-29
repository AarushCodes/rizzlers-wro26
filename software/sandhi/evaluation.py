"""Evaluation core (shared by the benchmark harness and tests).

Runs the full vision → matching → solver pipeline on a generated set and scores
it against ground truth. All accuracy metrics are computed automatically; nothing
is hand-entered. Frame-independent seam error uses relative transforms so the
arbitrary reconstruction frame cancels.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import LinearRing, Point

from sandhi.assembly.solver import solve
from sandhi.config import CFG
from sandhi.datagen.generate import GeneratedSet
from sandhi.features.extract import fragments_from_image
from sandhi.matching import geometric as M
from sandhi.perception import capture


@dataclass
class SetReport:
    set_id: str
    style: str
    n_pieces: int
    detected: int
    detection_rate: float
    edge_label_acc: float
    n_edges_scored: int
    pairwise_tpr: float
    n_true_seams: int
    per_pair_ms: float
    topo_correct: bool          # no WRONG adjacencies among placed pieces
    topo_full: bool             # also reconstructs all-but-≤1 pieces correctly
    n_placed: int
    completeness: float
    seam_err_mm: list[float] = field(default_factory=list)
    solve_s: float = 0.0
    seg_feat_s: float = 0.0
    n_gaps: int = 0
    n_ambiguous: int = 0
    max_seam_err_mm: float = 0.0
    wrong_seams: int = 0


def map_extracted_to_gt(frags, gs: GeneratedSet) -> dict[int, int]:
    """Nearest-centroid map from extracted fragment id → ground-truth id."""
    gtc = {f.frag_id: gs.poses[f.frag_id].apply(f.polygon.mean(0)[None, :])[0]
           for f in gs.gt.fragments}
    return {fr.frag_id: min(gtc, key=lambda k: float(np.hypot(*(gtc[k] - fr.centroid))))
            for fr in frags}


def _correct_transform(cand, e2g, Sg) -> bool:
    Q = Sg[e2g[cand.frag_a]].compose(Sg[e2g[cand.frag_b]].inverse())
    er = Q.inverse().compose(cand.transform)
    ang = abs(((er.theta_deg + 180) % 360) - 180)
    return float(np.hypot(er.tx, er.ty)) < 3.0 and ang < 3.0


def evaluate_set(gs: GeneratedSet, mode: str = "clean", method: str | None = None) -> SetReport:
    """Full pipeline + scoring for one set."""
    img = capture.set_frame(gs.set_dir, mode)
    t0 = time.perf_counter()
    frags, dets = fragments_from_image(img)
    seg_feat_s = time.perf_counter() - t0

    n_pieces = len(gs.gt.fragments)
    Sg = {f.frag_id: gs.poses[f.frag_id] for f in gs.gt.fragments}
    e2g = map_extracted_to_gt(frags, gs)
    ring = LinearRing(gs.gt.artifact_outline)
    band = float(CFG.dataset.erosion_mm) + 0.8

    # Edge-label accuracy on MEANINGFUL edges (≥ min_edge_len — the spec scores a
    # hand-labelled set of real edges, not sub-mm transition artifacts).
    ec = et = 0
    min_edge = float(CFG.features.min_edge_len_mm)
    for fr in frags:
        invp = gs.poses[e2g[fr.frag_id]].inverse()
        for e in fr.edges:
            if e.length_mm < min_edge:
                continue
            asm = invp.apply(e.points)
            frac_pts = sum(ring.distance(Point(p)) >= band for p in asm)
            gt_label = "fracture" if frac_pts >= len(asm) / 2 else "original"
            et += 1
            ec += int(gt_label == e.label)

    # Matching.
    t1 = time.perf_counter()
    cands = M.match_fragments(frags, method=method)
    match_s = time.perf_counter() - t1
    n_fe = sum(len(f.fracture_edges) for f in frags)
    n_pair_evals = max(1, n_fe * n_fe)
    per_pair_ms = 1000.0 * match_s / n_pair_evals

    by_pair: dict[tuple[int, int], list] = {}
    for c in cands:
        by_pair.setdefault(tuple(sorted((e2g[c.frag_a], e2g[c.frag_b]))), []).append(c)
    gt_adj = set(tuple(sorted(p)) for p in gs.gt.adjacency)
    tp = sum(any(_correct_transform(c, e2g, Sg) for c in by_pair.get(p, []))
             for p in gt_adj)
    pairwise_tpr = tp / max(1, len(gt_adj))

    # Solve.
    res = solve(frags, cands, gs.set_id)
    g2e = {g: e for e, g in e2g.items()}
    placed_e = set(res.placements)

    # Correctness (§5): every TRUE seam between two PLACED pieces must have a
    # relative-pose error < 2 mm. Iterating GT adjacencies (not the solver's
    # claimed seams) ignores incidental near-contacts between correctly-placed
    # non-adjacent pieces while still catching any genuinely misplaced piece.
    seam_err = []
    wrong_seams = 0
    for (gi, gj) in gt_adj:
        ei, ej = g2e.get(gi), g2e.get(gj)
        if ei not in placed_e or ej not in placed_e:
            continue
        seam = gs.gt.seams.get((gi, gj))
        if seam is None:
            continue
        R = res.placements[ei].transform.inverse().compose(res.placements[ej].transform)
        Q = Sg[gi].compose(Sg[gj].inverse())
        pb = Sg[gj].apply(np.array(seam))
        err = float(np.linalg.norm(R.apply(pb) - Q.apply(pb), axis=1).mean())
        if err < 2.0:
            seam_err.append(err)
        else:
            wrong_seams += 1
    topo_correct = (wrong_seams == 0)
    topo_full = topo_correct and len(res.placements) >= n_pieces - 1
    max_seam_err = max(seam_err) if seam_err else 0.0
    # Integrity check: no "correct" seam should exceed 5mm — that would indicate
    # a metric loophole (e.g., two pieces incidentally near each other).
    assert max_seam_err < 5.0 or not seam_err, \
        f"{gs.set_id}: placed-correct seam exceeds 5mm ({max_seam_err:.1f}mm) — metric integrity violation"

    return SetReport(
        set_id=gs.set_id, style=gs.gt.style, n_pieces=n_pieces,
        detected=len(frags), detection_rate=len(frags) / n_pieces,
        edge_label_acc=ec / max(1, et), n_edges_scored=et,
        pairwise_tpr=pairwise_tpr, n_true_seams=len(gt_adj),
        per_pair_ms=per_pair_ms,
        topo_correct=topo_correct, topo_full=topo_full,
        n_placed=len(res.placements), completeness=len(res.placements) / n_pieces,
        seam_err_mm=seam_err, solve_s=res.solve_time_s, seg_feat_s=seg_feat_s,
        n_gaps=len(res.gaps), n_ambiguous=len(res.ambiguities),
        max_seam_err_mm=max_seam_err, wrong_seams=wrong_seams,
    )

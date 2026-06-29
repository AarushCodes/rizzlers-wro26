"""Generate set_demo_gap: a set with one genuinely under-determined fragment.

One fragment is replaced with a smooth convex piece that has only a tiny (~6mm)
fracture notch — below the matcher's `min_match_len_mm` (24mm) and the contact
matcher's `contact_min_seam_mm` (11mm). The matcher produces no viable candidates
→ no link to the cluster → the solver leaves it as a flagged gap.

Physically: a fragment worn so smooth that only a tiny nub of the original break
face remains. The system correctly says "insufficient evidence — ask conservator."
"""

from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from sandhi.config import CFG, path_in_root
from sandhi.datagen import artifact, render
from sandhi.datagen.fracture import GroundTruthSet, AssembledFragment, tessellate
from sandhi.datagen.generate import GeneratedSet, write_set
from sandhi.geometry import Transform2D


def _make_gap_set() -> tuple[GroundTruthSet, dict[int, Transform2D]]:
    set_index = 99
    set_id = "set_demo_gap"
    style = "panel"

    art = artifact.artifact_polygon(style, set_index)
    gt = tessellate(art, 8, set_index, set_id, style, n_chips=1)

    # Replace the smallest fragment with a smooth elliptical piece that has
    # only a tiny fracture notch (6mm). This makes it genuinely unmatchable.
    gap_frag = min(gt.fragments, key=lambda f: f.area_mm2)
    gap_id = gap_frag.frag_id

    # Build a smooth replacement: perfect CIRCLE centered at the fragment's
    # centroid. Constant curvature → zero local curvature variance → the edge
    # classifier labels everything "original" → no fracture edges → matcher
    # generates no candidates → solver has no link → honest gap.
    cx, cy = gap_frag.polygon.mean(axis=0)
    r = np.sqrt(gap_frag.area_mm2 / np.pi) * 0.9  # slightly smaller than original
    n_pts = 120  # smooth circle
    ang = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    ring = np.stack([cx + r * np.cos(ang), cy + r * np.sin(ang)], axis=1)
    labels = ["original"] * n_pts

    new_frags = []
    for f in gt.fragments:
        if f.frag_id == gap_id:
            new_frags.append(AssembledFragment(
                frag_id=f.frag_id, polygon=ring,
                labels=labels, area_mm2=float(Polygon(ring).area)))
        else:
            new_frags.append(f)

    # Remove adjacencies involving the gap fragment (its seams are gone)
    adj = [(i, j) for (i, j) in gt.adjacency if i != gap_id and j != gap_id]
    seams = {k: v for k, v in gt.seams.items() if gap_id not in k}

    gt_new = GroundTruthSet(
        set_id=set_id, style=style,
        artifact_outline=gt.artifact_outline,
        fragments=new_frags,
        adjacency=adj, seams=seams,
        removed_ids=gt.removed_ids + [gap_id],
    )
    poses = render.scatter_poses(gt_new.fragments, set_index, full_rotation=True)
    return gt_new, poses


def generate_demo_gap() -> GeneratedSet:
    """Generate and write the demo gap set."""
    gt, poses = _make_gap_set()
    out_root = path_in_root(CFG.paths.data_dir)
    return write_set(gt, poses, 99, out_root)

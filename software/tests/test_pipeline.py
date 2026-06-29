"""Unit tests — datagen validity + vision pipeline (detection, edge labels)."""

import numpy as np
import pytest
from shapely.geometry import LinearRing, Point, Polygon

from sandhi.config import CFG
from sandhi.datagen import generate
from sandhi.features.extract import fragments_from_image
from sandhi.perception import capture


@pytest.fixture(scope="module")
def sets():
    return generate.generate_all(write=True)


def test_dataset_counts_and_validity(sets):
    assert len(sets) >= 10
    for gs in sets:
        assert CFG.dataset.min_pieces <= len(gs.gt.fragments) <= CFG.dataset.max_pieces
        for f in gs.gt.fragments:
            poly = Polygon(f.polygon)
            assert poly.is_valid and poly.area > 0
            d = max(np.ptp(f.polygon[:, 0]), np.ptp(f.polygon[:, 1]))
            assert d <= CFG.dataset.max_dim_mm + 1.0
        assert 1 <= len(gs.gt.removed_ids) <= 2          # missing chips present


def test_no_overlap_in_scatter(sets):
    for gs in sets:
        polys = [Polygon(gs.poses[f.frag_id].apply(f.polygon)).buffer(0)
                 for f in gs.gt.fragments]
        for i in range(len(polys)):
            for j in range(i + 1, len(polys)):
                assert polys[i].intersection(polys[j]).area < 1.0


def test_detection_rate_perfect(sets):
    det = gt = 0
    for gs in sets:
        frags, _ = fragments_from_image(capture.set_frame(gs.set_dir, "clean"))
        det += len(frags); gt += len(gs.gt.fragments)
    assert det / gt >= 0.99


def test_edge_label_accuracy(sets):
    band = float(CFG.dataset.erosion_mm) + 0.8
    ec = et = 0
    for gs in sets:
        frags, _ = fragments_from_image(capture.set_frame(gs.set_dir, "clean"))
        ring = LinearRing(gs.gt.artifact_outline)
        gtc = {f.frag_id: gs.poses[f.frag_id].apply(f.polygon.mean(0)[None, :])[0]
               for f in gs.gt.fragments}
        for fr in frags:
            gid = min(gtc, key=lambda k: np.hypot(*(gtc[k] - fr.centroid)))
            inv = gs.poses[gid].inverse()
            for e in fr.edges:
                if e.length_mm < float(CFG.features.min_edge_len_mm):
                    continue   # meaningful edges only (not sub-mm transition artifacts)
                asm = inv.apply(e.points)
                frac = sum(ring.distance(Point(p)) >= band for p in asm)
                gtl = "fracture" if frac >= len(asm) / 2 else "original"
                et += 1; ec += int(gtl == e.label)
    assert ec / et >= 0.90

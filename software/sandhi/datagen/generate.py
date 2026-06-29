"""Dataset orchestrator (D2; spec §19.1).

Generates ``CFG.dataset.n_sets`` sets (≥10), each 6–8 fragments plus 1–2 missing
chips, deterministically. Writes per set:

    data/<set_id>/silhouette.png     backlit clean render (the measured pipeline)
    data/<set_id>/camera.png         camera-realistic degraded render (D10 stand-in)
    data/<set_id>/ground_truth.json  true (x,y,θ), polygons, adjacency, seams

The in-memory :class:`GeneratedSet` carries everything the benchmark needs to
auto-score against ground truth.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from sandhi.config import CFG, path_in_root
from sandhi.datagen import artifact, render
from sandhi.datagen.fracture import GroundTruthSet, tessellate
from sandhi.geometry import Transform2D
from sandhi.rng import rng_for


@dataclass
class GeneratedSet:
    gt: GroundTruthSet
    poses: dict[int, Transform2D]          # frag_id -> assembled→bed (scatter)
    set_dir: Path

    @property
    def set_id(self) -> str:
        return self.gt.set_id


def _counts(set_index: int) -> tuple[int, int]:
    """Deterministic (n_final, n_chips): 6–8 final pieces, 1–2 missing chips."""
    g = rng_for("dataset", set_index, 1)
    n_final = int(g.integers(CFG.dataset.min_pieces, CFG.dataset.max_pieces + 1))
    n_chips = int(g.integers(CFG.dataset.missing_chips_min,
                             CFG.dataset.missing_chips_max + 1))
    return n_final, n_chips


def generate_set(set_index: int) -> tuple[GroundTruthSet, dict[int, Transform2D]]:
    """Deterministically generate one set's geometry + scatter poses (no I/O)."""
    set_id = f"set_{set_index:02d}"
    style = artifact.style_for_set(set_index)
    art = artifact.artifact_polygon(style, set_index)
    n_final, n_chips = _counts(set_index)
    gt = tessellate(art, n_final + n_chips, set_index, set_id, style, n_chips=n_chips)
    poses = render.scatter_poses(gt.fragments, set_index, full_rotation=True)
    return gt, poses


def write_set(gt: GroundTruthSet, poses: dict[int, Transform2D], set_index: int,
              out_root: Path) -> GeneratedSet:
    """Render images and write ground_truth.json for one set."""
    set_dir = out_root / gt.set_id
    set_dir.mkdir(parents=True, exist_ok=True)

    clean = render.render_silhouette(gt.fragments, poses, mode="clean")
    cam = render.render_silhouette(gt.fragments, poses, mode="camera",
                                   set_index=set_index)
    cv2.imwrite(str(set_dir / "silhouette.png"), clean)
    cv2.imwrite(str(set_dir / "camera.png"), cam)

    payload = {
        "set_id": gt.set_id,
        "style": gt.style,
        "field_mm": CFG.scale.field_mm,
        "mm_per_px": CFG.scale.mm_per_px,
        "img_px": render.IMG_PX,
        "n_pieces": len(gt.fragments),
        "removed_ids": gt.removed_ids,
        "artifact_outline": np.asarray(gt.artifact_outline).round(4).tolist(),
        "fragments": [
            {
                "id": f.frag_id,
                "scatter": poses[f.frag_id].to_dict(),
                "area_mm2": round(f.area_mm2, 4),
                "assembled_polygon": f.polygon.round(4).tolist(),
                "labels": f.labels,
            }
            for f in gt.fragments
        ],
        "adjacency": [list(p) for p in gt.adjacency],
        "seams": {f"{i}_{j}": v.round(4).tolist() for (i, j), v in gt.seams.items()},
    }
    with open(set_dir / "ground_truth.json", "w") as fh:
        json.dump(payload, fh, indent=1)
    return GeneratedSet(gt=gt, poses=poses, set_dir=set_dir)


def generate_all(write: bool = True, out_root: Path | None = None) -> list[GeneratedSet]:
    """Generate all sets. Deterministic. Returns the in-memory bundles."""
    out_root = out_root or path_in_root(CFG.paths.data_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    sets: list[GeneratedSet] = []
    for si in range(int(CFG.dataset.n_sets)):
        gt, poses = generate_set(si)
        if write:
            sets.append(write_set(gt, poses, si, out_root))
        else:
            sets.append(GeneratedSet(gt=gt, poses=poses, set_dir=out_root / gt.set_id))
    return sets


def list_set_dirs(out_root: Path | None = None) -> list[Path]:
    out_root = out_root or path_in_root(CFG.paths.data_dir)
    return sorted(p for p in out_root.glob("set_*") if (p / "ground_truth.json").exists())

"""Real-image validation path (D10, spec §10/§19.3 side-by-side).

Runs the SAME pipeline (D3–D7) on camera-realistic frames and reports results
side-by-side with the clean-silhouette numbers. In the virtual round we do not
have the hardware build's physical photographs yet, so the camera path uses the photometric-
degradation render (blur + non-uniform backlight + sensor noise, NO geometric
warp) as a faithful stand-in — clearly labelled as such. When the real photos
arrive they drop into ``data/<set>/camera.png`` and this command reports them
unchanged.
"""

from __future__ import annotations

import json

import numpy as np

from sandhi.config import CFG, path_in_root
from sandhi.datagen import generate
from sandhi.evaluation import evaluate_set


def run_real_validation(n: int = 6) -> dict:
    sets = generate.generate_all(write=True)[:n]
    rows = []
    for gs in sets:
        clean = evaluate_set(gs, mode="clean")
        cam = evaluate_set(gs, mode="camera")
        rows.append((gs.set_id, clean, cam))

    def agg(reps, attr):
        return float(np.mean([getattr(r, attr) for r in reps]))

    clean_reps = [c for _, c, _ in rows]
    cam_reps = [c for _, _, c in rows]
    summary = {
        "label": "camera path = photometric-degradation stand-in (pending the hardware build real photos)",
        "n_sets": len(rows),
        "clean": {
            "detection_rate": agg(clean_reps, "detection_rate"),
            "edge_label_acc": agg(clean_reps, "edge_label_acc"),
            "pairwise_tpr": agg(clean_reps, "pairwise_tpr"),
            "completeness": agg(clean_reps, "completeness"),
        },
        "camera": {
            "detection_rate": agg(cam_reps, "detection_rate"),
            "edge_label_acc": agg(cam_reps, "edge_label_acc"),
            "pairwise_tpr": agg(cam_reps, "pairwise_tpr"),
            "completeness": agg(cam_reps, "completeness"),
        },
    }
    out = path_in_root(CFG.paths.benchmark_dir) / "real_validation.json"
    with open(out, "w") as fh:
        json.dump({"summary": summary,
                   "per_set": [{"set_id": sid,
                                "clean_detection": c.detection_rate,
                                "camera_detection": cam.detection_rate,
                                "clean_edge": c.edge_label_acc,
                                "camera_edge": cam.edge_label_acc}
                               for sid, c, cam in rows]}, fh, indent=2)

    print("REAL-IMAGE VALIDATION (labelled: camera = degradation stand-in)")
    print(f"  {'metric':22s} {'synthetic':>12s} {'camera-real':>12s}")
    for key in ("detection_rate", "edge_label_acc", "pairwise_tpr", "completeness"):
        print(f"  {key:22s} {100*summary['clean'][key]:>11.1f}% "
              f"{100*summary['camera'][key]:>11.1f}%")
    print(f"  → {out}")
    print("  NOTE: 1–2 real photographed sets drop into data/<set>/camera.png unchanged.")
    return summary

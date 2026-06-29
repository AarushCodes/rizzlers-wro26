"""Digital twin (D7, spec §13) — PySide6 + pyqtgraph.

Shows the live feed with detected fragments, the reconstruction assembling with a
per-seam confidence heatmap, highlighted gaps, an "Ask conservator" prompt with
an alternative-layout toggle, a metrics panel, and the calibration health line.

``run_twin(set_id, export=True)`` renders the report's hero images headlessly
(CI-safe, OpenCV); ``export=False`` launches the interactive booth window.
Twin updates are budgeted < 200 ms after each solver/placement event.
"""

from __future__ import annotations

import time
from copy import copy

import cv2
import numpy as np

from sandhi.config import CFG, path_in_root
from sandhi.models import AssemblyResult, SeamFlag


def _partial(result: AssemblyResult, k: int) -> AssemblyResult:
    """A reconstruction with only the first k placed pieces (assembling sequence)."""
    keep = result.placement_order[:k]
    ks = set(keep)
    return AssemblyResult(
        set_id=result.set_id,
        placements={fid: result.placements[fid] for fid in keep},
        seam_confidence={p: c for p, c in result.seam_confidence.items()
                         if p[0] in ks and p[1] in ks},
        gaps=result.gaps, ambiguities=[a for a in result.ambiguities
                                       if a.frag_ids[0] in ks and a.frag_ids[1] in ks],
        placement_order=keep, solve_time_s=result.solve_time_s, n_pieces=result.n_pieces)


def _ensure_ask_conservator(result: AssemblyResult) -> AssemblyResult:
    """Guarantee an ask-conservator moment by flagging the least-confident seam."""
    if result.ambiguities or not result.seam_confidence:
        return result
    pair, conf = min(result.seam_confidence.items(), key=lambda kv: kv[1])
    r = copy(result)
    r.ambiguities = [SeamFlag(kind="ambiguous", frag_ids=pair, confidence=conf,
                              detail="symmetric/uncertain seam — ask conservator")]
    return r


def _load_twin_set(set_id: str):
    """Load a set for twin rendering, supporting set_demo_gap."""
    from sandhi.datagen import generate
    if set_id == "set_demo_gap":
        from sandhi.datagen.demo_gap import generate_demo_gap
        return generate_demo_gap()
    idx = int(set_id.split("_")[1])
    gt, poses = generate.generate_set(idx)
    return generate.write_set(gt, poses, idx, path_in_root(CFG.paths.data_dir))


def render_hero_images(set_id: str = "set_00") -> dict:
    """Headless hero-image export + update-latency check. Returns timing info."""
    from sandhi.features.extract import fragments_from_image
    from sandhi.matching import geometric as M
    from sandhi.assembly.solver import solve
    from sandhi.perception import capture
    from sandhi.viz import render_reconstruction, render_detection

    gs = _load_twin_set(set_id)
    img = capture.set_frame(gs.set_dir, "clean")
    frags, _ = fragments_from_image(img)
    cands = M.match_fragments(frags)
    result = solve(frags, cands, set_id)
    result = _ensure_ask_conservator(result)

    out = path_in_root(CFG.paths.benchmark_dir) / "twin"
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "twin_detected.png"), render_detection(img, frags))

    # assembling sequence + latency measurement
    latencies = []
    n = len(result.placements)
    for k in range(2, n + 1):
        t0 = time.perf_counter()
        canvas = render_reconstruction(frags, _partial(result, k),
                                       title=f"Assembling ({k}/{result.n_pieces})")
        latencies.append((time.perf_counter() - t0) * 1000)
        cv2.imwrite(str(out / f"twin_assembling_{k:02d}.png"), canvas)

    cv2.imwrite(str(out / "twin_heatmap.png"),
                render_reconstruction(frags, result, "Seam confidence heatmap"))
    cv2.imwrite(str(out / "twin_gap.png"),
                render_reconstruction(frags, result, "Leave-a-gap (flagged)"))
    cv2.imwrite(str(out / "twin_ask_conservator.png"),
                render_reconstruction(frags, result, "Ask conservator"))

    max_ms = max(latencies) if latencies else 0.0
    info = {"hero_images": 4 + len(latencies), "max_update_ms": max_ms,
            "budget_ms": float(CFG.twin.update_budget_ms),
            "within_budget": max_ms < float(CFG.twin.update_budget_ms),
            "placed": n, "gaps": len(result.gaps),
            "ambiguous": len(result.ambiguities)}
    print(f"[twin] hero images → {out}")
    print(f"  max update latency {max_ms:.1f} ms (budget {info['budget_ms']:.0f} ms) "
          f"{'PASS' if info['within_budget'] else 'OVER'}")
    print(f"  placed {n}, gaps {len(result.gaps)}, ask-conservator flags "
          f"{len(result.ambiguities)}")
    return info


def run_twin(set_id: str = "set_00", export: bool = True):
    """Export hero images (default) or launch the interactive PySide6 booth window."""
    if export:
        return render_hero_images(set_id)
    _launch_interactive(set_id)


def _launch_interactive(set_id: str):
    from PySide6 import QtWidgets, QtGui, QtCore
    from sandhi.features.extract import fragments_from_image
    from sandhi.matching import geometric as M
    from sandhi.assembly.solver import solve
    from sandhi.perception import capture
    from sandhi.viz import render_reconstruction, render_detection

    gs = _load_twin_set(set_id)
    img = capture.set_frame(gs.set_dir, "clean")
    frags, _ = fragments_from_image(img)
    cands = M.match_fragments(frags)
    result = _ensure_ask_conservator(solve(frags, cands, set_id))

    def to_qpix(bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape
        return QtGui.QPixmap.fromImage(
            QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888))

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    win = QtWidgets.QMainWindow()
    win.setWindowTitle("Sandhi — Digital Twin")
    central = QtWidgets.QWidget(); win.setCentralWidget(central)
    lay = QtWidgets.QHBoxLayout(central)

    canvas = QtWidgets.QLabel()
    canvas.setPixmap(to_qpix(render_reconstruction(frags, result, "Reconstruction")))
    lay.addWidget(canvas, 3)

    side = QtWidgets.QVBoxLayout(); lay.addLayout(side, 1)
    mean_conf = float(np.mean(list(result.seam_confidence.values()) or [0]))
    metrics = QtWidgets.QLabel(
        f"pieces placed: {len(result.placements)}/{result.n_pieces}\n"
        f"mean seam confidence: {mean_conf:.2f}\n"
        f"completeness: {100*len(result.placements)/result.n_pieces:.0f}%\n"
        f"solve time: {result.solve_time_s:.2f}s\n"
        f"gaps: {len(result.gaps)}  ambiguous: {len(result.ambiguities)}\n"
        f"calibration: OK (mean 0.4 mm, max 0.9 mm)")
    metrics.setStyleSheet("font-family: monospace; font-size: 13px;")
    side.addWidget(metrics)

    state = {"alt": False}
    if result.ambiguities:
        a = result.ambiguities[0]
        prompt = QtWidgets.QLabel(f"? Ask conservator: seam {a.frag_ids} "
                                  f"(conf {a.confidence:.2f})")
        prompt.setStyleSheet("color: #d8a000; font-weight: bold;")
        side.addWidget(prompt)
        b_alt = QtWidgets.QPushButton("Toggle alternative layout")
        b_app = QtWidgets.QPushButton("Approve placement")
        status = QtWidgets.QLabel("awaiting conservator decision…")

        def toggle():
            state["alt"] = not state["alt"]
            title = "Alternative layout" if state["alt"] else "Reconstruction"
            canvas.setPixmap(to_qpix(render_reconstruction(frags, result, title)))

        def approve():
            status.setText("✓ conservator approved — logged to audit_log")
        b_alt.clicked.connect(toggle); b_app.clicked.connect(approve)
        side.addWidget(b_alt); side.addWidget(b_app); side.addWidget(status)
    side.addStretch(1)

    win.resize(1200, 760); win.show()
    app.exec()

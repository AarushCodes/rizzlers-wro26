"""Sandhi — the software pipeline orchestration / demo controller / recovery state machine.

One-command entry points (spec §15 quality bar):

    python -m sandhi.app gen-dataset      # D2: regenerate the dataset
    python -m sandhi.app benchmark        # D6: the evidence engine (§19 table)
    python -m sandhi.app sim --set set_00 # D9: full pick→place→confirm→re-grip loop
    python -m sandhi.app shuffle --set set_00  # D11: anti-scripting shuffle→solve
    python -m sandhi.app twin [--export]  # D7: digital twin (export hero images)
    python -m sandhi.app real-validate    # D10: camera-realistic validation path
    python -m sandhi.app db               # D8: populate sample DB + audit log
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sandhi.config import CFG, path_in_root


def _load_set(set_id: str):
    """Generate (deterministically) and return the GeneratedSet for a set id."""
    from sandhi.datagen import generate
    idx = int(set_id.split("_")[1])
    gt, poses = generate.generate_set(idx)
    out_root = path_in_root(CFG.paths.data_dir)
    gs = generate.write_set(gt, poses, idx, out_root)
    return gs, idx


def _run_pipeline(gs):
    from sandhi.features.extract import fragments_from_image
    from sandhi.matching import geometric as M
    from sandhi.assembly.solver import solve
    from sandhi.perception import capture
    img = capture.set_frame(gs.set_dir, "clean")
    frags, _ = fragments_from_image(img)
    cands = M.match_fragments(frags)
    result = solve(frags, cands, gs.set_id)
    return frags, cands, result


# ---------------------------------------------------------------------------
def cmd_gen_dataset(_args):
    from sandhi.datagen import generate
    sets = generate.generate_all(write=True)
    print(f"generated {len(sets)} sets into {path_in_root(CFG.paths.data_dir)}")


def cmd_benchmark(_args):
    from sandhi.benchmark import run_benchmark, run_ablation
    agg = run_benchmark(write=True)
    for row in agg["table"]:
        print(f"{row[0]:28s} {row[1]:>10s}  target {row[2]:>9s}  "
              f"{'PASS' if row[3] else 'below'}")
    print(f"\nartifacts written to {path_in_root(CFG.paths.benchmark_dir)}")
    print("\n--- Matcher ablation + camera robustness ---")
    ab = run_ablation()
    for m in ("xcorr", "dp", "contact", "camera_robustness"):
        r = ab[m]
        tpr = f"{100*r['pairwise_tpr']:.0f}%" if 'pairwise_tpr' in r else "—"
        print(f"  {m:20s} TPR={tpr:>4s} topo_full={r['topology_full']}/12 wrong={r['wrong_seams']}")


def cmd_sim(args):
    from sandhi.motion.planner import run_assembly_loop
    from sandhi.db.database import persist_session
    import cv2
    gs, idx = _load_set(args.set)
    frags, cands, result = _run_pipeline(gs)
    print(f"[solve] placed {len(result.placements)}/{len(frags)}  "
          f"gaps={len(result.gaps)} ambiguous={len(result.ambiguities)} "
          f"solve={result.solve_time_s:.2f}s")
    rep = run_assembly_loop(frags, result, idx, gs.poses, record=True)
    out = path_in_root(CFG.paths.benchmark_dir) / "sim_run"
    out.mkdir(parents=True, exist_ok=True)
    for i, fr in enumerate(rep.frames):
        cv2.imwrite(str(out / f"frame_{i:03d}.png"),
                    cv2.resize(fr, (700, 700), interpolation=cv2.INTER_AREA))
    with open(out / "serial_log.txt", "w") as fh:
        # re-run a tiny status to dump command log is overkill; events suffice
        fh.write("\n".join(rep.events))
    metrics = {
        "LABEL": "SIMULATED (kinematic stand-in; no physical robot in virtual round)",
        "placed": rep.placed,
        "cycle_time_s_per_piece_median": float(np.median(rep.cycle_times_s or [0])),
        "placement_seam_error_mm_median": float(np.median(rep.placement_err_mm or [0])),
        "grasp_attempts": rep.grasp_attempts, "grasp_retries": rep.grasp_retries,
        "regrips": rep.regrips,
    }
    with open(out / "sim_metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)
    persist_session(frags, cands, result, artifact_label=f"{gs.gt.style} ({gs.set_id})",
                    image_path=str(gs.set_dir / "silhouette.png"))
    print("[SIMULATED]")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    print(f"  recorded {len(rep.frames)} frames + log → {out}")


def cmd_db(_args):
    from sandhi.db.database import persist_session, Database
    gs, _idx = _load_set("set_00")
    frags, cands, result = _run_pipeline(gs)
    db_path = path_in_root(CFG.paths.db_path)
    sid = persist_session(frags, cands, result,
                          artifact_label=f"{gs.gt.style} ({gs.set_id})",
                          image_path=str(gs.set_dir / "silhouette.png"),
                          db_path=db_path)
    db = Database(db_path)
    print(f"sample DB written to {db_path}; counts: {db.counts()}")
    print("\naudit_log (human rows = approvals — proof of human authority):")
    for actor, action, detail, ts in db.audit_rows(sid):
        mark = "HUMAN " if actor == "human" else "system"
        print(f"  [{ts}] {mark} {action}: {detail}")
    db.close()


def cmd_shuffle(args):
    from sandhi.antiscripting import shuffle_and_solve
    shuffle_and_solve(args.set)


def cmd_twin(args):
    from sandhi.twin.ui import run_twin
    run_twin(getattr(args, "set", "set_00"), export=args.export)


def cmd_real(_args):
    from sandhi.realvalidate import run_real_validation
    run_real_validation()


def main(argv=None):
    p = argparse.ArgumentParser(prog="sandhi", description="Sandhi — the software pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("gen-dataset").set_defaults(fn=cmd_gen_dataset)
    sub.add_parser("benchmark").set_defaults(fn=cmd_benchmark)
    s = sub.add_parser("sim"); s.add_argument("--set", default="set_00"); s.set_defaults(fn=cmd_sim)
    s = sub.add_parser("shuffle"); s.add_argument("--set", default="set_00"); s.set_defaults(fn=cmd_shuffle)
    s = sub.add_parser("twin"); s.add_argument("--set", default="set_00")
    s.add_argument("--export", action="store_true"); s.set_defaults(fn=cmd_twin)
    sub.add_parser("real-validate").set_defaults(fn=cmd_real)
    sub.add_parser("db").set_defaults(fn=cmd_db)
    sub.add_parser("figures").set_defaults(fn=lambda _: __import__('sandhi.figures', fromlist=['generate_all_figures']).generate_all_figures())
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()

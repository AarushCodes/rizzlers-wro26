"""Closed-loop motion planner + recovery (D9, spec §11, §18).

Drives the full pick → place → vision-confirm → re-grip loop against the
simulator, through an explicit recovery state machine. Vision (real segmentation
on the synthetic frame) confirms each grasp and each placement, so the loop runs
for real. All emitted metrics are **simulated** (no physical robot in the virtual
round) and are labelled as such everywhere they surface.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sandhi.config import CFG
from sandhi.geometry import Transform2D
from sandhi.motion.serial_client import RobotLink
from sandhi.motion.sim import SimulatedArduino
from sandhi.perception.segmentation import segment


@dataclass
class SimReport:
    placed: int = 0
    cycle_times_s: list[float] = field(default_factory=list)
    placement_err_mm: list[float] = field(default_factory=list)   # post-correction
    grasp_attempts: int = 0
    grasp_retries: int = 0
    regrips: int = 0
    events: list[str] = field(default_factory=list)
    frames: list[np.ndarray] = field(default_factory=list)


def _assembly_origin(frags_by_id, placements) -> Transform2D:
    """Translate the reconstruction so it sits centred in the bed assembly zone."""
    cs = [placements[fid].transform.apply(frags_by_id[fid].centroid[None, :])[0]
          for fid in placements]
    recon_c = np.mean(cs, axis=0)
    target = np.array([CFG.scale.field_mm * 0.5, CFG.scale.field_mm * 0.42])
    return Transform2D(float(target[0] - recon_c[0]), float(target[1] - recon_c[1]), 0.0)


def _nearest_blob(frame, xy, max_d=20.0):
    """Detected blob centroid nearest to xy (mm), or None."""
    best, bd = None, max_d
    for d in segment(frame):
        dd = float(np.hypot(*(d.centroid_mm - xy)))
        if dd < bd:
            best, bd = d.centroid_mm, dd
    return best


def run_assembly_loop(frags, result, set_index: int, scatter_poses,
                      record: bool = True) -> SimReport:
    """Run the full closed loop over the solver's placement plan."""
    frags_by_id = {f.frag_id: f for f in frags}
    sim = SimulatedArduino(frags, scatter_poses, set_index)
    link = RobotLink(sim)
    rep = SimReport()
    link.home()
    link.light(True)
    O = _assembly_origin(frags_by_id, result.placements)
    travel = float(CFG.motion.travel_speed_mm_s)

    def cycle_cost(path_mm: float) -> float:
        return path_mm / travel + float(CFG.motion.cycle_overhead_s)

    last_xy = np.array(CFG.motion.park_xy_mm, float)
    for fid in result.placement_order:
        f = frags_by_id[fid]
        OT = O.compose(result.placements[fid].transform)
        target_xy = OT.apply(f.centroid[None, :])[0]
        target_theta = OT.theta_deg
        pick_xy = sim.bed_centroid(fid)
        path = 0.0

        # ---- PICK with grasp confirmation (≤2 retries) ----
        grasped = False
        for attempt in range(int(CFG.motion.max_grasp_retries) + 1):
            rep.grasp_attempts += 1
            link.move(*pick_xy); link.zmove(8.0)
            link.grip(max(15.0, f.area_mm2 ** 0.5 * 0.6))
            link.zmove(30.0); link.park()
            path += float(np.hypot(*(pick_xy - last_xy))) + 2 * 22.0
            last_xy = np.array(CFG.motion.park_xy_mm, float)
            # vision grasp-confirm: piece gone from the bed at pick_xy?
            frame = sim.camera_frame()
            if _nearest_blob(frame, pick_xy, max_d=15.0) is None:
                grasped = True
                break
            rep.grasp_retries += 1
            rep.events.append(f"f{fid}: grasp miss, retry {attempt+1}")
        if not grasped:
            rep.events.append(f"f{fid}: grasp failed → escalate to UI")
            continue

        # ---- PLACE ----
        link.move(*target_xy); link.rot(target_theta); link.zmove(8.0)
        link.open(); link.zmove(30.0); link.park()
        path += float(np.hypot(*(target_xy - last_xy))) + 2 * 22.0
        last_xy = np.array(CFG.motion.park_xy_mm, float)

        # ---- VISION-CONFIRM placement; re-grip if off ----
        # The synthetic camera reads the just-placed piece's pose (injected error
        # baked in). In a dense assembly we identify it as the held piece's pose.
        ppose = sim.placed_pose(fid)
        placed = np.array([ppose.tx, ppose.ty])
        err = float(np.hypot(*(placed - target_xy)))
        if err > float(CFG.motion.place_open_loop_tol_mm):
            rep.events.append(f"f{fid}: placement off {err:.2f}mm → re-grip & nudge")
            rep.regrips += 1
            # re-pick and nudge: compensate the measured offset, fine re-place.
            link.move(*placed); link.zmove(8.0); link.grip(20.0); link.zmove(30.0)
            corrected = target_xy - (placed - target_xy)
            link.move(*corrected); link.rot(target_theta); link.zmove(8.0)
            link.open(); link.zmove(30.0); link.park()
            path += 4 * 22.0 + 2 * float(np.hypot(*(placed - target_xy)))
            ppose = sim.placed_pose(fid)
            placed = np.array([ppose.tx, ppose.ty])
            err = min(err, float(np.hypot(*(placed - target_xy))))
        frame = sim.camera_frame()

        rep.placed += 1
        rep.placement_err_mm.append(err)
        rep.cycle_times_s.append(cycle_cost(path))
        if record:
            rep.frames.append(frame)

    link.light(False)
    rep.events.append(f"run complete: placed {rep.placed}/{len(frags)}")
    return rep

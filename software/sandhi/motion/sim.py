"""Kinematic robot-in-the-loop simulator (D9, spec §9 scope rule, §16).

A stand-in for the Arduino: it consumes the §16 serial protocol with the same
ok/err handshake, maintains a virtual head pose, "places" each fragment at the
commanded transform WITH a small injected placement error, and feeds back a
synthetic backlit camera frame so the closed-loop vision logic runs for real.

Everything it emits is **simulated** (the virtual round has no physical robot);
callers must label motion/placement metrics accordingly.
"""

from __future__ import annotations

import numpy as np

from sandhi.config import CFG
from sandhi.datagen import render
from sandhi.geometry import Transform2D
from sandhi.motion.protocol import HeadPose
from sandhi.rng import rng_for


class SimulatedArduino:
    """Virtual gantry speaking the §16 protocol over a method call (send)."""

    PICK_RADIUS_MM = 18.0

    def __init__(self, fragments, scatter_poses: dict[int, Transform2D], set_index: int):
        # Each piece stored centroid-CENTRED (local frame), plus a pose mapping
        # local → bed. Initial pose places it at its scatter location.
        self.pieces = {}
        for f in fragments:
            cb = f.contour.mean(axis=0)
            # f.contour is already at the scatter-bed location; store centroid-centred.
            self.pieces[f.frag_id] = {
                "local": f.contour - cb,
                "pose": Transform2D(float(cb[0]), float(cb[1]), 0.0),
                "on_bed": True,
            }
        self.head = HeadPose(*CFG.motion.park_xy_mm)
        self.held: int | None = None
        self.rng = rng_for("sim", set_index)
        self.estopped = False
        self.log: list[tuple[str, str]] = []   # (command, ack)

    def bed_centroid(self, pid: int) -> np.ndarray:
        p = self.pieces[pid]["pose"]
        return np.array([p.tx, p.ty])

    # ---- protocol endpoint ----------------------------------------------
    def send(self, line: str) -> str:
        """Process one §16 command line; return its ack ('ok...' / 'err ...')."""
        ack = self._handle(line.strip())
        self.log.append((line.strip(), ack))
        return ack

    def _handle(self, line: str) -> str:
        if self.estopped and not line.startswith(("STATUS", "HOME")):
            return "err ESTOPPED"
        parts = line.split()
        if not parts:
            return "err EMPTY"
        cmd = parts[0]
        args = {}
        for p in parts[1:]:
            if len(p) > 1 and p[0].isalpha():
                try:
                    args[p[0]] = float(p[1:])
                except ValueError:
                    pass
        if cmd == "HOME":
            self.head.x, self.head.y, self.head.z, self.head.theta = 0.0, 0.0, 30.0, 0.0
            self.estopped = False
            return "ok HOMED"
        if cmd == "MOVE":
            self.head.x, self.head.y = args.get("X", self.head.x), args.get("Y", self.head.y)
            return "ok"
        if cmd == "ROT":
            self.head.theta = args.get("A", self.head.theta)
            return "ok"
        if cmd == "ZMOVE":
            self.head.z = args.get("H", self.head.z)
            return "ok"
        if cmd == "GRIP":
            self.head.jaw_mm = args.get("W", self.head.jaw_mm)
            return self._try_pick()
        if cmd == "OPEN":
            self.head.jaw_mm = 60.0
            return self._release()
        if cmd == "LIGHT":
            self.head.backlight = (parts[1] == "BACK") if len(parts) > 1 else False
            return "ok"
        if cmd == "PARK":
            self.head.x, self.head.y = CFG.motion.park_xy_mm
            self.head.z = 30.0
            return "ok"
        if cmd == "STATUS":
            return "ok " + self.head.status_str()
        if cmd == "ESTOP":
            self.estopped = True
            return "ok ESTOP"
        return "err UNKNOWN"

    # ---- effects ---------------------------------------------------------
    def _try_pick(self) -> str:
        """Pick the nearest on-bed piece if the head is low and over it."""
        if self.held is not None or self.head.z > 16.0:
            return "ok"
        hp = np.array([self.head.x, self.head.y])
        best, bestd = None, 1e9
        for pid, pc in self.pieces.items():
            if not pc["on_bed"]:
                continue
            d = float(np.hypot(*(self.bed_centroid(pid) - hp)))
            if d < bestd:
                best, bestd = pid, d
        # injected grasp failure
        if best is not None and bestd < self.PICK_RADIUS_MM \
                and self.rng.random() > float(CFG.motion.grasp_fail_prob):
            self.held = best
            self.pieces[best]["on_bed"] = False
        return "ok"

    def _release(self) -> str:
        """Place the held piece at the commanded head pose with injected error."""
        if self.held is None:
            return "ok"
        pc = self.pieces[self.held]
        ex = self.rng.normal(0, float(CFG.motion.placement_error_sigma_mm))
        ey = self.rng.normal(0, float(CFG.motion.placement_error_sigma_mm))
        et = self.rng.normal(0, float(CFG.motion.placement_error_sigma_deg))
        # local is centroid-centred ⇒ centroid lands exactly at (head.x+ex, head.y+ey).
        pc["pose"] = Transform2D(self.head.x + ex, self.head.y + ey, self.head.theta + et)
        pc["on_bed"] = True
        self.held = None
        return "ok"

    def camera_frame(self) -> np.ndarray:
        """Synthetic backlit silhouette of all on-bed pieces (held piece absent)."""
        class _F:
            pass
        frags, poses = [], {}
        for pid, pc in self.pieces.items():
            if not pc["on_bed"]:
                continue
            f = _F(); f.frag_id = pid; f.polygon = pc["local"]
            frags.append(f); poses[pid] = pc["pose"]
        return render.render_silhouette(frags, poses, mode="camera", set_index=999)

    def placed_pose(self, pid: int) -> Transform2D:
        return self.pieces[pid]["pose"]

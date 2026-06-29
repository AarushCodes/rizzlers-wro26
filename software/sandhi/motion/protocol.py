"""Arduino ↔ laptop serial protocol (spec §16), line-delimited ASCII, 115200 baud.

Strict request → ok/err handshake. The exact command set the real Arduino will
speak; in the virtual round only the endpoint changes (sim ↔ pyserial).
"""

from __future__ import annotations

from dataclasses import dataclass

COMMANDS = ("HOME", "MOVE", "ROT", "ZMOVE", "GRIP", "OPEN",
            "LIGHT", "PARK", "STATUS", "ESTOP")


@dataclass
class HeadPose:
    x: float = 0.0          # bed mm
    y: float = 0.0
    z: float = 30.0         # mm above bed (servo up = safe)
    theta: float = 0.0      # deg
    jaw_mm: float = 40.0    # gripper width
    backlight: bool = False

    def status_str(self) -> str:
        return (f"S=X{self.x:.1f},Y{self.y:.1f},Z{self.z:.1f},A{self.theta:.1f},"
                f"W{self.jaw_mm:.1f},L{'1' if self.backlight else '0'}")

"""Robot link: high-level §16 commands over a swappable endpoint (sim / pyserial).

Strict request → ok/err handshake; never issues the next command until ``ok``.
Swap ``backend`` for a real ``serial.Serial`` wrapper to drive the Arduino — the
command layer is identical (spec §3.1, §16).
"""

from __future__ import annotations

from sandhi.config import CFG


class SerialBackend:
    """Adapter for a real pyserial port exposing the same ``send`` as the sim."""

    def __init__(self, port: str, baud: int | None = None):
        import serial  # pyserial
        self._ser = serial.Serial(port, baud or int(CFG.motion.baud), timeout=2)

    def send(self, line: str) -> str:
        self._ser.write((line + "\n").encode())
        return self._ser.readline().decode().strip()


class RobotLink:
    def __init__(self, backend):
        self.backend = backend
        self.n_commands = 0

    def _cmd(self, line: str) -> str:
        self.n_commands += 1
        ack = self.backend.send(line)
        if not ack.startswith("ok"):
            raise RuntimeError(f"command {line!r} failed: {ack}")
        return ack

    def home(self): return self._cmd("HOME")
    def move(self, x, y, f=None):
        return self._cmd(f"MOVE X{x:.1f} Y{y:.1f} F{f or CFG.motion.travel_speed_mm_s:.0f}")
    def rot(self, a): return self._cmd(f"ROT A{a:.1f}")
    def zmove(self, h): return self._cmd(f"ZMOVE H{h:.1f}")
    def grip(self, w): return self._cmd(f"GRIP W{w:.1f}")
    def open(self): return self._cmd("OPEN")
    def light(self, on=True): return self._cmd("LIGHT BACK" if on else "LIGHT OFF")
    def park(self): return self._cmd("PARK")
    def status(self): return self._cmd("STATUS")
    def estop(self): return self._cmd("ESTOP")

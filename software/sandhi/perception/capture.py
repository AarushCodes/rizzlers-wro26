"""Capture abstraction (spec §8.1).

A thin frame source so the same pipeline runs on (a) generated silhouettes,
(b) camera-realistic renders, and (c) synthetic frames fed back by the
robot-in-the-loop simulator. In the virtual round there is no physical webcam;
the real UVC capture swaps in here, behind the same interface.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def load_frame(path: str | Path) -> np.ndarray:
    """Load a grayscale frame from disk."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"cannot read frame: {path}")
    return img


def set_frame(set_dir: str | Path, mode: str = "clean") -> np.ndarray:
    """Load a generated set's frame. mode: 'clean' (silhouette) or 'camera'."""
    name = "silhouette.png" if mode == "clean" else "camera.png"
    return load_frame(Path(set_dir) / name)


class ArrayCapture:
    """Wrap an in-memory frame (e.g. produced by the simulator)."""

    def __init__(self, frame: np.ndarray):
        self._frame = frame

    def read(self) -> np.ndarray:
        return self._frame

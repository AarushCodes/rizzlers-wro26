"""Segmentation of the backlit bed (spec §8.2).

Threshold → external contours → reject blobs that touch the frame or fall below
``Amin = 100 mm²``. Pieces are guaranteed separated by the operator (§5.5), so a
connected-component / ``findContours`` approach suffices — no ML segmentation.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from sandhi.config import CFG

MM_PER_PX = float(CFG.scale.mm_per_px)


@dataclass
class Detection:
    contour_mm: np.ndarray     # (N,2) bed-frame millimetres
    area_mm2: float
    centroid_mm: np.ndarray    # (2,)
    touches_frame: bool


def segment(image_gray: np.ndarray) -> list[Detection]:
    """Return accepted fragment detections from a grayscale backlit frame."""
    if image_gray.ndim == 3:
        image_gray = cv2.cvtColor(image_gray, cv2.COLOR_BGR2GRAY)
    h, w = image_gray.shape
    thr = int(CFG.segmentation.threshold)
    # Opaque fragment reads dark on a glowing bed: piece = below threshold.
    mask = (image_gray < thr).astype(np.uint8) * 255
    # Light morphological close to seal anti-aliasing pinholes (no shape change).
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    amin_px = float(CFG.segmentation.amin_mm2) / (MM_PER_PX ** 2)
    reject_frame = bool(CFG.segmentation.reject_frame_touch)

    out: list[Detection] = []
    for c in contours:
        area_px = cv2.contourArea(c)
        if area_px < amin_px:
            continue
        pts = c.reshape(-1, 2).astype(float)
        touches = bool(
            np.any(pts[:, 0] <= 0) or np.any(pts[:, 1] <= 0)
            or np.any(pts[:, 0] >= w - 1) or np.any(pts[:, 1] >= h - 1)
        )
        if reject_frame and touches:
            continue
        pts_mm = pts * MM_PER_PX
        out.append(Detection(
            contour_mm=pts_mm,
            area_mm2=float(area_px * MM_PER_PX ** 2),
            centroid_mm=pts_mm.mean(axis=0),
            touches_frame=touches,
        ))
    # Stable ordering by centroid (deterministic, layout-independent).
    out.sort(key=lambda d: (round(d.centroid_mm[1], 3), round(d.centroid_mm[0], 3)))
    return out

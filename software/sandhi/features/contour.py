"""Contour resampling to even arc-length spacing (spec §8.3, ds = 0.5 mm)."""

from __future__ import annotations

import numpy as np


def resample_closed(contour: np.ndarray, ds: float) -> np.ndarray:
    """Resample a closed polygon to uniform arc-length spacing ``ds`` (mm).

    ``contour`` is (N,2), assumed closed (last vertex != first). Returns (M,2)
    with M ≈ perimeter/ds, evenly spaced, not repeating the first point.
    """
    pts = np.asarray(contour, float)
    if len(pts) < 3:
        return pts
    closed = np.vstack([pts, pts[0]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    perim = s[-1]
    if perim < ds:
        return pts
    m = max(8, int(round(perim / ds)))
    targets = np.linspace(0.0, perim, m, endpoint=False)
    x = np.interp(targets, s, closed[:, 0])
    y = np.interp(targets, s, closed[:, 1])
    return np.stack([x, y], axis=1)


def resample_open(polyline: np.ndarray, ds: float) -> np.ndarray:
    """Resample an open polyline to uniform spacing ``ds`` (endpoints kept)."""
    pts = np.asarray(polyline, float)
    if len(pts) < 2:
        return pts
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    length = s[-1]
    if length < ds:
        return pts
    m = max(2, int(round(length / ds)) + 1)
    targets = np.linspace(0.0, length, m)
    x = np.interp(targets, s, pts[:, 0])
    y = np.interp(targets, s, pts[:, 1])
    return np.stack([x, y], axis=1)

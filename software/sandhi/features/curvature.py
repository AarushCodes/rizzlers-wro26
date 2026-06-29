"""Curvature profiles and tangent-turning (spec §8.3, σ = {1, 2} mm).

For a curve sampled at uniform arc-length spacing ``ds``, curvature is computed
from Gaussian-smoothed first/second derivatives. Closed contours use wrap-around
boundary handling; open edge polylines use reflect.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d


def curvature_profile(pts: np.ndarray, ds: float, sigma_mm: float,
                      closed: bool = True) -> np.ndarray:
    """Signed curvature κ [1/mm] at each sample (Gaussian-derivative estimator)."""
    pts = np.asarray(pts, float)
    mode = "wrap" if closed else "nearest"
    sig = max(sigma_mm / ds, 0.6)
    x, y = pts[:, 0], pts[:, 1]
    dx = gaussian_filter1d(x, sig, order=1, mode=mode) / ds
    dy = gaussian_filter1d(y, sig, order=1, mode=mode) / ds
    ddx = gaussian_filter1d(x, sig, order=2, mode=mode) / (ds * ds)
    ddy = gaussian_filter1d(y, sig, order=2, mode=mode) / (ds * ds)
    num = dx * ddy - dy * ddx
    den = (dx * dx + dy * dy) ** 1.5 + 1e-9
    return num / den


def local_variance(values: np.ndarray, window: int, closed: bool = True) -> np.ndarray:
    """Sliding-window variance of a 1-D signal (E[x²] − E[x]²)."""
    mode = "wrap" if closed else "reflect"
    w = max(3, int(window))
    mean = uniform_filter1d(values, w, mode=mode)
    mean_sq = uniform_filter1d(values * values, w, mode=mode)
    return np.maximum(mean_sq - mean * mean, 0.0)


def tangent_turning(pts: np.ndarray, ds: float, span_mm: float,
                    closed: bool = True) -> np.ndarray:
    """Angle (deg) between mean tangent before vs after each point.

    Structural corners (Voronoi vertices) accumulate a large, consistent turn;
    crack texture wiggles back and forth and averages out — so this separates
    true edge boundaries from fracture roughness.
    """
    pts = np.asarray(pts, float)
    n = len(pts)
    w = max(2, int(round(span_mm / ds)))
    mode = "wrap" if closed else "nearest"
    # Per-segment tangent directions, smoothed.
    d = np.zeros_like(pts)
    d[:, 0] = gaussian_filter1d(pts[:, 0], max(w / 3, 0.8), order=1, mode=mode)
    d[:, 1] = gaussian_filter1d(pts[:, 1], max(w / 3, 0.8), order=1, mode=mode)
    ang = np.arctan2(d[:, 1], d[:, 0])
    before = np.empty(n)
    after = np.empty(n)
    for i in range(n):
        b = ang[(np.arange(i - w, i) % n)]
        a = ang[(np.arange(i + 1, i + 1 + w) % n)]
        before[i] = np.arctan2(np.sin(b).mean(), np.cos(b).mean())
        after[i] = np.arctan2(np.sin(a).mean(), np.cos(a).mean())
    turn = np.abs(np.degrees(np.arctan2(np.sin(after - before),
                                        np.cos(after - before))))
    return turn

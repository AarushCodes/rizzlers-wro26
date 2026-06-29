"""Planar rigid-transform (SE(2)) primitive and small geometry helpers.

Convention: a ``Transform2D`` maps points from a *local* frame into a *global*
frame:  ``p_global = R(theta) @ p_local + t``.  Angles are in degrees.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def normalize_deg(a: float) -> float:
    """Wrap an angle in degrees to (-180, 180]."""
    a = (a + 180.0) % 360.0 - 180.0
    if a == -180.0:
        a = 180.0
    return a


@dataclass(frozen=True)
class Transform2D:
    """Rigid 2D transform: rotate by ``theta_deg`` then translate by (tx, ty)."""

    tx: float = 0.0
    ty: float = 0.0
    theta_deg: float = 0.0

    # ---- constructors -----------------------------------------------------
    @staticmethod
    def identity() -> "Transform2D":
        return Transform2D(0.0, 0.0, 0.0)

    @staticmethod
    def from_matrix(m: np.ndarray) -> "Transform2D":
        theta = np.degrees(np.arctan2(m[1, 0], m[0, 0]))
        return Transform2D(float(m[0, 2]), float(m[1, 2]), float(theta))

    # ---- core -------------------------------------------------------------
    @property
    def R(self) -> np.ndarray:
        c = np.cos(np.radians(self.theta_deg))
        s = np.sin(np.radians(self.theta_deg))
        return np.array([[c, -s], [s, c]], dtype=float)

    def matrix(self) -> np.ndarray:
        m = np.eye(3)
        m[:2, :2] = self.R
        m[0, 2] = self.tx
        m[1, 2] = self.ty
        return m

    def apply(self, pts: np.ndarray) -> np.ndarray:
        """Apply to an (N,2) array of points. Returns (N,2)."""
        pts = np.asarray(pts, dtype=float)
        if pts.ndim == 1:
            pts = pts[None, :]
        return pts @ self.R.T + np.array([self.tx, self.ty])

    def compose(self, other: "Transform2D") -> "Transform2D":
        """Return ``self ∘ other`` (apply *other* first, then *self*)."""
        return Transform2D.from_matrix(self.matrix() @ other.matrix())

    def inverse(self) -> "Transform2D":
        return Transform2D.from_matrix(np.linalg.inv(self.matrix()))

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.tx, self.ty, normalize_deg(self.theta_deg))

    def to_dict(self) -> dict:
        return {"x": self.tx, "y": self.ty, "theta_deg": normalize_deg(self.theta_deg)}

    @staticmethod
    def from_dict(d: dict) -> "Transform2D":
        return Transform2D(d["x"], d["y"], d["theta_deg"])


def umeyama_rigid(src: np.ndarray, dst: np.ndarray) -> Transform2D:
    """Least-squares rigid transform mapping ``src`` onto ``dst`` (no scale).

    src, dst: (N,2) point correspondences. Returns the Transform2D T s.t.
    T.apply(src) ≈ dst (Umeyama / Kabsch, 2D).
    """
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    s = src - mu_s
    d = dst - mu_d
    H = s.T @ d
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:  # reflection guard
        Vt2 = Vt.copy()
        Vt2[-1, :] *= -1
        R = Vt2.T @ U.T
    t = mu_d - R @ mu_s
    theta = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    return Transform2D(float(t[0]), float(t[1]), float(theta))


def polyline_length(pts: np.ndarray) -> float:
    """Total arc length of an open polyline (N,2)."""
    pts = np.asarray(pts, float)
    if len(pts) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def nearest_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """For each point in ``a`` (N,2), distance to nearest point in ``b`` (M,2)."""
    from scipy.spatial import cKDTree

    tree = cKDTree(np.asarray(b, float))
    d, _ = tree.query(np.asarray(a, float), k=1)
    return d

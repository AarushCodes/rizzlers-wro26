"""Unit tests — geometry core (Transform2D, umeyama)."""

import numpy as np

from sandhi.geometry import Transform2D, umeyama_rigid, normalize_deg, polyline_length


def test_identity_apply():
    p = np.array([[1.0, 2.0], [3.0, -4.0]])
    assert np.allclose(Transform2D.identity().apply(p), p)


def test_compose_inverse_roundtrip():
    T = Transform2D(12.0, -5.0, 37.0)
    p = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    back = T.inverse().compose(T).apply(p)
    assert np.allclose(back, p, atol=1e-9)


def test_compose_is_apply_after():
    A = Transform2D(5, 0, 20)
    B = Transform2D(0, 3, -10)
    p = np.array([[2.0, 1.0]])
    assert np.allclose(A.compose(B).apply(p), A.apply(B.apply(p)), atol=1e-9)


def test_umeyama_recovers_known_transform():
    rng = np.random.default_rng(0)
    src = rng.uniform(-50, 50, size=(40, 2))
    T = Transform2D(7.5, -3.2, 41.0)
    dst = T.apply(src)
    R = umeyama_rigid(src, dst)
    assert np.allclose(R.apply(src), dst, atol=1e-6)
    assert abs(normalize_deg(R.theta_deg - 41.0)) < 1e-4


def test_no_reflection_in_umeyama():
    src = np.array([[0, 0], [1, 0], [0, 1.0]])
    dst = np.array([[0, 0], [0, 1], [1, 0.0]])  # a reflection
    R = umeyama_rigid(src, dst)
    assert np.linalg.det(R.R) > 0  # proper rotation only


def test_polyline_length():
    pts = np.array([[0, 0], [3, 0], [3, 4.0]])
    assert abs(polyline_length(pts) - 7.0) < 1e-9

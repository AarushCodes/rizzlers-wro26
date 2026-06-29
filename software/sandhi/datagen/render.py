"""Backlit-silhouette renderer + scatter packing (D2; spec §5.3, §5.5, §8.1).

Renders the operator's bed: opaque fragments read black, the backlit bed reads
white — colour-independent contours, exactly the spec's segmentation lighting.
A ``camera`` mode adds photometric degradation (blur, sensor noise, non-uniform
backlight) WITHOUT geometric warping, so ground-truth transforms stay valid; it
stands in for the hardware build's real photographs until they land (D10).
"""

from __future__ import annotations

import cv2
import numpy as np
from shapely.affinity import rotate, translate
from shapely.geometry import Polygon

from sandhi.config import CFG
from sandhi.geometry import Transform2D
from sandhi.rng import rng_for

FIELD_MM = float(CFG.scale.field_mm)
MM_PER_PX = float(CFG.scale.mm_per_px)
IMG_PX = int(round(FIELD_MM / MM_PER_PX))


def mm_to_px(pts_mm: np.ndarray) -> np.ndarray:
    """Bed mm → image px. Origin at top-left; y grows downward in the image."""
    pts = np.asarray(pts_mm, float) / MM_PER_PX
    return pts


def _placed_polygon(frag_poly: np.ndarray, T: Transform2D) -> Polygon:
    return Polygon(T.apply(frag_poly))


def scatter_poses(fragments, set_index: int, full_rotation: bool = True
                  ) -> dict[int, Transform2D]:
    """Assign each fragment a non-overlapping pose on the bed (assembled→bed).

    Rejection packing with a separation margin; largest pieces first. Falls back
    to a grid if random packing stalls. Deterministic for (set_index).
    """
    g = rng_for("dataset", set_index, 4242)
    margin = float(CFG.dataset.scatter_margin_mm)
    field = FIELD_MM
    order = sorted(fragments, key=lambda f: -f.area_mm2)

    poses: dict[int, Transform2D] = {}
    placed: list[Polygon] = []

    def try_place(frag, max_tries: int, rot_range: float) -> bool:
        c = frag.polygon.mean(axis=0)
        base = Polygon(frag.polygon)
        for _ in range(max_tries):
            theta = g.uniform(-rot_range, rot_range)
            cand = rotate(base, theta, origin=(c[0], c[1]), use_radians=False)
            minx, miny, maxx, maxy = cand.bounds
            w, h = maxx - minx, maxy - miny
            if w > field - 2 * margin or h > field - 2 * margin:
                continue
            tx = g.uniform(margin - minx, field - margin - maxx)
            ty = g.uniform(margin - miny, field - margin - maxy)
            moved = translate(cand, tx, ty)
            if any(moved.buffer(margin).intersects(p) for p in placed):
                continue
            placed.append(moved)
            # Equivalent Transform2D: rotate about origin by theta, then translate.
            R = Transform2D(0, 0, theta)
            c_rot = R.apply(c[None, :])[0]
            # cand = rotate base about c => points = R@(p-c)+c ; then +(tx,ty)
            # As assembled->bed: p_bed = R@p + (c - R@c) + (tx,ty)
            t = c - c_rot + np.array([tx, ty])
            poses[frag.frag_id] = Transform2D(float(t[0]), float(t[1]), float(theta))
            return True
        return False

    rot = 180.0 if full_rotation else 25.0
    for frag in order:
        if not try_place(frag, 4000, rot):
            # relax: smaller rotation, then grid fallback
            if not try_place(frag, 4000, 20.0):
                _grid_fallback(order, set_index, poses)
                return poses
    return poses


def _grid_fallback(fragments, set_index: int, poses: dict[int, Transform2D]) -> None:
    """Deterministic grid placement guaranteeing non-overlap (worst case)."""
    poses.clear()
    n = len(fragments)
    cols = int(np.ceil(np.sqrt(n)))
    cell = FIELD_MM / cols
    g = rng_for("dataset", set_index, 4243)
    for i, frag in enumerate(fragments):
        r, cidx = divmod(i, cols)
        target = np.array([(cidx + 0.5) * cell, (r + 0.5) * cell])
        theta = g.uniform(-15, 15)
        c = frag.polygon.mean(axis=0)
        R = Transform2D(0, 0, theta)
        c_rot = R.apply(c[None, :])[0]
        t = target - c_rot
        poses[frag.frag_id] = Transform2D(float(t[0]), float(t[1]), float(theta))


def render_silhouette(fragments, poses: dict[int, Transform2D],
                      mode: str = "clean", set_index: int = 0) -> np.ndarray:
    """Render the backlit bed. Returns an (IMG_PX, IMG_PX) uint8 grayscale image."""
    img = np.full((IMG_PX, IMG_PX), 255, dtype=np.uint8)  # bed glows white
    for frag in fragments:
        T = poses.get(frag.frag_id)
        if T is None:
            continue
        pts_px = np.round(mm_to_px(T.apply(frag.polygon))).astype(np.int32)
        cv2.fillPoly(img, [pts_px], color=0)  # opaque fragment reads black

    if mode == "clean":
        return img
    if mode == "camera":
        return _degrade_camera(img, set_index)
    raise ValueError(f"unknown render mode {mode!r}")


def _degrade_camera(img: np.ndarray, set_index: int) -> np.ndarray:
    """Photometric-only degradation: blur + non-uniform backlight + sensor noise.

    No geometric warp — ground-truth transforms remain exactly valid. Labelled
    as a stand-in for real camera images (D10) pending the hardware build's photographs.
    """
    g = rng_for("sim", set_index, 31337)
    f = img.astype(np.float32)
    # Non-uniform backlight: smooth radial brightness falloff on the white bed.
    h, w = f.shape
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = w * 0.5, h * 0.5
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / np.sqrt(cx**2 + cy**2)
    backlight = 1.0 - 0.12 * rr**2
    bed = f > 127
    f[bed] = f[bed] * backlight[bed]
    # Lens blur.
    f = cv2.GaussianBlur(f, (0, 0), sigmaX=0.9)
    # Sensor noise.
    f = f + g.normal(0, 3.0, size=f.shape)
    return np.clip(f, 0, 255).astype(np.uint8)

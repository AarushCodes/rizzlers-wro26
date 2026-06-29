"""Fracture generator (D2 core; spec §7.2).

Voronoi tessellation → crack-propagation noise on internal edges → modeled
erosion → 1–2 missing chips. Produces fragment polygons in the *assembled*
frame together with full ground truth: true adjacency, shared-seam polylines,
and per-vertex fracture/original labels.

Complementarity guarantee: each internal Voronoi ridge is replaced by a single
fractal polyline that BOTH adjacent cells share (one traverses it reversed), so
the two fracture edges are exact complements before erosion — exactly what the
geometric matcher must rediscover from shape alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import Voronoi
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient

from sandhi.config import CFG
from sandhi.rng import rng_for

_TOL = 0.05  # mm, endpoint-matching / on-boundary tolerance


@dataclass
class AssembledFragment:
    frag_id: int
    polygon: np.ndarray            # (N,2) assembled-frame mm, CCW, closed-open
    labels: list[str]              # per-vertex label of edge starting at vertex
    area_mm2: float


@dataclass
class GroundTruthSet:
    set_id: str
    style: str
    artifact_outline: np.ndarray
    fragments: list[AssembledFragment]
    adjacency: list[tuple[int, int]]                  # true seams (i<j)
    seams: dict[tuple[int, int], np.ndarray] = field(default_factory=dict)
    removed_ids: list[int] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Fractal crack edge
# ---------------------------------------------------------------------------
def fractal_edge(a: np.ndarray, b: np.ndarray, set_index: int) -> np.ndarray:
    """Deterministic midpoint-displacement crack polyline from a to b (inclusive).

    Seeded by the (rounded) endpoint pair so both adjacent cells generate the
    identical curve regardless of iteration order.
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    key = tuple(sorted((tuple(np.round(a, 2)), tuple(np.round(b, 2)))))
    edge_hash = abs(hash(key)) % (2**31)
    g = rng_for("dataset", set_index, edge_hash)

    L = float(np.linalg.norm(b - a))
    amp = min(float(CFG.dataset.crack_noise_amp_mm),
              float(CFG.dataset.crack_amp_frac_cap) * L)
    pts = [a.copy(), b.copy()]
    cur = amp
    for _ in range(int(CFG.dataset.crack_noise_octaves)):
        new = []
        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i + 1]
            d = p1 - p0
            ln = np.linalg.norm(d) + 1e-12
            n = np.array([-d[1], d[0]]) / ln       # left normal
            mid = 0.5 * (p0 + p1) + n * g.uniform(-1.0, 1.0) * cur
            new.append(p0)
            new.append(mid)
        new.append(pts[-1])
        pts = new
        cur *= float(CFG.dataset.crack_roughness)
    pts = np.array(pts, float)

    # Deep, RANDOM, band-limited interlocking layer (the physical reason
    # apictorial reassembly is well-posed). Amplitude ≈ wavelength gives steep
    # "teeth", so sliding the seam tangentially raises the residual sharply →
    # the alignment is globally UNIQUE. Random (not periodic) avoids aliasing.
    # The same curve is shared by both cells, so complementarity stays exact.
    hf_amp = float(CFG.dataset.crack_hf_amp_mm)
    if hf_amp > 0 and L > 6.0:
        from scipy.ndimage import gaussian_filter1d

        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        total = s[-1]
        ds_fine = 0.25
        m = max(16, int(total / ds_fine))
        ts = np.linspace(0, total, m)
        x = np.interp(ts, s, pts[:, 0])
        y = np.interp(ts, s, pts[:, 1])
        fine = np.stack([x, y], axis=1)
        d = np.gradient(fine, axis=0)
        nrm = np.stack([-d[:, 1], d[:, 0]], axis=1)
        nrm /= (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12)
        # band-limited noise: white noise smoothed to a characteristic wavelength
        wl = float(CFG.dataset.crack_hf_wavelen_mm)
        sig = max(1.0, (wl / ds_fine) / 3.2)
        disp = gaussian_filter1d(g.standard_normal(m), sig, mode="reflect")
        disp /= (disp.std() + 1e-9)
        disp *= hf_amp
        taper = np.clip(np.minimum(ts, total - ts) / 2.5, 0, 1)
        fine = fine + nrm * (disp * taper)[:, None]
        pts = fine
    return pts


# ---------------------------------------------------------------------------
# Voronoi helpers
# ---------------------------------------------------------------------------
def _voronoi_finite_polygons_2d(vor: Voronoi, radius: float):
    """Reconstruct finite Voronoi region polygons (standard recipe)."""
    new_regions = []
    new_vertices = vor.vertices.tolist()
    center = vor.points.mean(axis=0)

    all_ridges: dict[int, list] = {}
    for (p1, p2), (v1, v2) in zip(vor.ridge_points, vor.ridge_vertices):
        all_ridges.setdefault(p1, []).append((p2, v1, v2))
        all_ridges.setdefault(p2, []).append((p1, v1, v2))

    for p1, region in enumerate(vor.point_region):
        vertices = vor.regions[region]
        if all(v >= 0 for v in vertices) and len(vertices) > 0:
            new_regions.append(vertices)
            continue
        ridges = all_ridges[p1]
        new_region = [v for v in vertices if v >= 0]
        for p2, v1, v2 in ridges:
            if v2 < 0:
                v1, v2 = v2, v1
            if v1 >= 0:
                continue
            t = vor.points[p2] - vor.points[p1]
            t = t / (np.linalg.norm(t) + 1e-12)
            n = np.array([-t[1], t[0]])
            midpoint = vor.points[[p1, p2]].mean(axis=0)
            direction = np.sign(np.dot(midpoint - center, n)) * n
            far = vor.vertices[v2] + direction * radius
            new_region.append(len(new_vertices))
            new_vertices.append(far.tolist())
        vs = np.asarray([new_vertices[v] for v in new_region])
        c = vs.mean(axis=0)
        ang = np.arctan2(vs[:, 1] - c[1], vs[:, 0] - c[0])
        new_region = [new_region[i] for i in np.argsort(ang)]
        new_regions.append(new_region)
    return new_regions, np.asarray(new_vertices)


def _poisson_seeds(poly: Polygon, n: int, set_index: int) -> np.ndarray:
    """Rejection-sample n well-spaced seed points inside the polygon."""
    from shapely.geometry import Point

    g = rng_for("dataset", set_index, 555)
    minx, miny, maxx, maxy = poly.bounds
    min_dist = 0.62 * np.sqrt(poly.area / n)
    pts: list[np.ndarray] = []
    tries = 0
    while len(pts) < n and tries < 20000:
        tries += 1
        p = np.array([g.uniform(minx, maxx), g.uniform(miny, maxy)])
        if not poly.contains(Point(p)):
            continue
        if any(np.linalg.norm(p - q) < min_dist for q in pts):
            continue
        pts.append(p)
    # relax the spacing constraint if we could not place enough
    while len(pts) < n:
        p = np.array([g.uniform(minx, maxx), g.uniform(miny, maxy)])
        if poly.contains(Point(p)):
            pts.append(p)
    return np.array(pts[:n], float)


# ---------------------------------------------------------------------------
# Main tessellation
# ---------------------------------------------------------------------------
def _erode_fracture_inward(ring: np.ndarray, labels: list[str], e: float) -> np.ndarray:
    """Offset fracture-edge vertices inward by e along the CCW interior normal.

    Both adjacent fragments share the SAME seam curve and each offsets it toward
    its own interior, so the two eroded edges remain complementary offset copies
    (gap ~2e). Original (outline) vertices are left in place.
    """
    n = len(ring)
    if n < 4 or e <= 0:
        return ring
    out = ring.copy()
    for i in range(n):
        if labels[i] != "fracture" and labels[(i - 1) % n] != "fracture":
            continue
        tangent = ring[(i + 1) % n] - ring[(i - 1) % n]
        ln = np.linalg.norm(tangent) + 1e-12
        inward = np.array([-tangent[1], tangent[0]]) / ln  # CCW interior = left of travel
        out[i] = ring[i] + inward * e
    return out


def tessellate(artifact: np.ndarray, n_pieces: int, set_index: int, set_id: str,
               style: str, n_chips: int = 0) -> GroundTruthSet:
    """Tessellate an artifact outline into fragments with full ground truth.

    ``n_pieces`` is the number of Voronoi cells generated; ``n_chips`` of the
    smallest are then removed (missing chips), leaving ``n_pieces - n_chips``
    fragments.
    """
    art_poly = orient(Polygon(artifact), sign=1.0)  # CCW
    seeds = _poisson_seeds(art_poly, n_pieces, set_index)

    vor = Voronoi(seeds)
    radius = float(np.ptp(seeds, axis=0).max()) * 5.0 + 500.0
    regions, vertices = _voronoi_finite_polygons_2d(vor, radius)

    # Clip each cell to the artifact.
    cells: dict[int, Polygon] = {}
    for seed_idx, region in enumerate(regions):
        if len(region) < 3:
            continue
        cell = Polygon(vertices[region])
        if not cell.is_valid:
            cell = cell.buffer(0)
        clipped = cell.intersection(art_poly)
        if clipped.is_empty or clipped.geom_type != "Polygon" or clipped.area < 1.0:
            # take the largest polygon if a MultiPolygon resulted
            if clipped.geom_type == "MultiPolygon":
                clipped = max(clipped.geoms, key=lambda g: g.area)
            else:
                continue
        cells[seed_idx] = orient(clipped, sign=1.0)

    cell_ids = sorted(cells.keys())

    # Adjacency via shared boundary segments.
    art_boundary = art_poly.exterior
    adjacency: list[tuple[int, int]] = []
    shared_seg: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for a_i in range(len(cell_ids)):
        for b_i in range(a_i + 1, len(cell_ids)):
            ca, cb = cells[cell_ids[a_i]], cells[cell_ids[b_i]]
            inter = ca.boundary.intersection(cb.boundary)
            if inter.is_empty:
                continue
            seg = None
            if inter.geom_type == "LineString":
                seg = inter
            elif inter.geom_type == "MultiLineString":
                seg = max(inter.geoms, key=lambda g: g.length)
            if seg is None or seg.length < 1.0:
                continue
            coords = np.array(seg.coords)
            adjacency.append((cell_ids[a_i], cell_ids[b_i]))
            shared_seg[(cell_ids[a_i], cell_ids[b_i])] = (coords[0], coords[-1])

    # One fractal polyline per shared segment (canonical orientation).
    fractal_cache: dict[tuple, np.ndarray] = {}
    for (i, j), (pa, pb) in shared_seg.items():
        key = tuple(sorted((tuple(np.round(pa, 2)), tuple(np.round(pb, 2)))))
        if key not in fractal_cache:
            lo, hi = (pa, pb) if tuple(np.round(pa, 2)) <= tuple(np.round(pb, 2)) else (pb, pa)
            fractal_cache[key] = fractal_edge(lo, hi, set_index)

    def get_fractal(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        ra, rb = tuple(np.round(a, 2)), tuple(np.round(b, 2))
        key = tuple(sorted((ra, rb)))
        poly = fractal_cache.get(key)
        if poly is None:
            return np.array([a, b], float)
        # orient to go a -> b
        if ra <= rb:
            return poly
        return poly[::-1]

    def is_on_boundary(a: np.ndarray, b: np.ndarray) -> bool:
        mid = 0.5 * (a + b)
        return art_boundary.distance(Point(mid)) < _TOL

    # Rebuild each cell ring with fractal substitution, tracking per-vertex labels,
    # then erode by SYMMETRIC inward-normal offset of fracture vertices only. The
    # seam polyline is shared (generated once), so both adjacent fragments offset
    # the SAME curve toward their own interiors → edges stay complementary up to a
    # ~2e gap (which the DP matcher's gap tolerance absorbs). NOTE: we do NOT
    # Shapely-buffer each fragment (that erodes convex/concave asymmetrically and
    # breaks complementarity — the previous failure mode).
    e = float(CFG.dataset.erosion_mm)
    label_tol = e + 0.8
    frags: list[AssembledFragment] = []
    seams_assembled: dict[tuple[int, int], np.ndarray] = {}
    for cid in cell_ids:
        coords = np.array(cells[cid].exterior.coords)[:-1]  # drop closing dup
        ring: list[np.ndarray] = []
        labels: list[str] = []
        m = len(coords)
        for k in range(m):
            a = coords[k]
            b = coords[(k + 1) % m]
            if is_on_boundary(a, b):
                ring.append(a)
                labels.append("original")
            else:
                for pt in get_fractal(a, b)[:-1]:  # exclude last (next iter's 'a')
                    ring.append(pt)
                    labels.append("fracture")
        ring_arr = _erode_fracture_inward(np.array(ring, float), labels, e)
        poly = Polygon(ring_arr)
        if not poly.is_valid:
            clean = poly.buffer(0)
            if clean.geom_type == "MultiPolygon":
                clean = max(clean.geoms, key=lambda g: g.area)
            clean = orient(clean, sign=1.0)
            ring_arr = np.array(clean.exterior.coords)[:-1]
            labels = ["original" if art_boundary.distance(Point(p)) < label_tol
                      else "fracture" for p in ring_arr]
            poly = clean
        frags.append(AssembledFragment(
            frag_id=cid,
            polygon=ring_arr,
            labels=labels,
            area_mm2=float(poly.area),
        ))

    # Store seam polylines (assembled, pre-erosion fractal) for eval.
    for (i, j), (pa, pb) in shared_seg.items():
        seams_assembled[(i, j)] = get_fractal(pa, pb)

    # Missing chips: drop the smallest n_chips cells (guarded).
    removed: list[int] = []
    n_missing = max(0, int(n_chips))
    if n_missing > 0 and len(frags) - n_missing >= 3:
        order = sorted(frags, key=lambda f: f.area_mm2)
        removed = [order[k].frag_id for k in range(min(n_missing, len(order)))]
    frags = [f for f in frags if f.frag_id not in removed]
    keep = {f.frag_id for f in frags}
    adjacency = [(i, j) for (i, j) in adjacency if i in keep and j in keep]
    seams_assembled = {k: v for k, v in seams_assembled.items()
                       if k[0] in keep and k[1] in keep}

    # Renumber fragment ids to a dense 0..n-1 (the pipeline never sees originals).
    remap = {old: new for new, old in enumerate(sorted(keep))}
    for f in frags:
        f.frag_id = remap[f.frag_id]
    adjacency = [tuple(sorted((remap[i], remap[j]))) for (i, j) in adjacency]
    seams_assembled = {tuple(sorted((remap[i], remap[j]))): v
                       for (i, j), v in seams_assembled.items()}

    return GroundTruthSet(
        set_id=set_id,
        style=style,
        artifact_outline=np.asarray(artifact, float),
        fragments=frags,
        adjacency=sorted(adjacency),
        seams=seams_assembled,
        removed_ids=removed,
    )

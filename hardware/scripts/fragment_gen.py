#!/usr/bin/env python3
"""
SANDHI - Fragment fracture-set generator  (D5)
====================================================================
Spec ref: the Sandhi design spec s7.2 / the Sandhi design spec D5.

Builds fractured replica sets from a placeholder artifact outline by:
  1. Voronoi tessellation of the outline (scipy/shapely)
  2. crack-propagation noise on the internal fracture ridges (fractal
     midpoint displacement) - shared ridges are noised ONCE so adjacent
     fragments MATE perfectly (built by polygonize of one line network)
  3. modeled erosion (small worn negative buffer -> realistic seam gap)
  4. 1-2 missing chips per set (small voids on fracture corners)
  5. a guaranteed flat grip edge >= 25 mm on every fragment

Each fragment is extruded to 12 mm with near-vertical fracture walls and
exported as STL (trimesh, hole-safe) + STEP (cadquery). A per-set
fragments.json carries the contour, per-edge fracture/original labels,
ground-truth placement transform and grip edge for LEAD B's pipeline
(one source of truth for CAD + software).

Everything is deterministic (seeded). Run:  python fragment_gen.py
"""
from __future__ import annotations
import json, math, os, sys
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Polygon, MultiPoint, LineString, MultiLineString, Point
from shapely.ops import unary_union, polygonize
import trimesh
import cadquery as cq

# ----------------------------------------------------------------------
# locked fragment spec (s7.2)
THICKNESS_MM   = 12.0
MAX_DIM_MM     = 100.0
INFILL         = 0.15
MASS_LIMIT_G   = 60.0
GRIP_EDGE_MIN  = 25.0     # mm flat grip edge required on every fragment
JAW_MAX_MM     = 100.0    # jaw contact points <= 100 mm apart
PLA_DENSITY    = 1.24     # g/cm^3
AREA_MIN_MM2   = 100.0    # reject slivers (s8.2 Amin)

OUT = Path(__file__).resolve().parent.parent / "deliverables" / "fragments"

# ----------------------------------------------------------------------
# 1. placeholder artifact outlines (clearly labelled placeholders until
#    the temple's real artifact photo arrives, s7.1). All <= 100 mm.
# ----------------------------------------------------------------------
def outline_niche_panel() -> Polygon:
    """Devakoshtha / torana niche: rectangle with a rounded-arch top."""
    w, h = 78.0, 92.0
    base = -h / 2
    pts = [(-w/2, base), (w/2, base), (w/2, base + 0.55*h)]
    # rounded arch top
    for a in np.linspace(0, math.pi, 40):
        x = (w/2) * math.cos(a)
        y = base + 0.55*h + (0.45*h) * math.sin(a)
        pts.append((x, y))
    pts.append((-w/2, base + 0.55*h))
    return Polygon(pts)

def outline_square_tile() -> Polygon:
    """Decorative tile, square with chamfered corners."""
    s, c = 82.0, 12.0
    h = s/2
    pts = [(-h+c,-h),(h-c,-h),(h,-h+c),(h,h-c),(h-c,h),(-h+c,h),(-h,h-c),(-h,-h+c)]
    return Polygon(pts)

def outline_stele() -> Polygon:
    """Tall narrow stele with a curved (kalasha-like) crown."""
    w, h = 54.0, 96.0
    base = -h/2
    pts = [(-w/2, base), (w/2, base), (w/2, base+0.6*h)]
    for a in np.linspace(0, math.pi, 36):
        x = (w/2)*math.cos(a)
        y = base + 0.6*h + (0.40*h)*math.sin(a)
        pts.append((x,y))
    pts.append((-w/2, base+0.6*h))
    return Polygon(pts)

OUTLINES = {
    "niche": outline_niche_panel,
    "tile":  outline_square_tile,
    "stele": outline_stele,
    "panel": None,   # set below (defined after the function)
}

def outline_relief_panel() -> Polygon:
    """Large rectangular relief panel with a shallow arched top and a
    chamfered base - the widest form, used for the 8-piece set so every
    fragment can still keep a >=25 mm flat grip edge."""
    w, h = 96.0, 90.0
    base = -h/2
    c = 8.0
    pts = [(-w/2+c, base), (w/2-c, base), (w/2, base+c), (w/2, base+0.62*h)]
    for a in np.linspace(0, math.pi, 30):
        x = (w/2)*math.cos(a)
        y = base + 0.62*h + (0.30*h)*math.sin(a)
        pts.append((x, y))
    pts.append((-w/2, base+0.62*h)); pts.append((-w/2, base+c))
    return Polygon(pts)

OUTLINES["panel"] = outline_relief_panel

# ----------------------------------------------------------------------
# 2. geometry helpers
# ----------------------------------------------------------------------
def poisson_seeds(poly: Polygon, n: int, rng: np.random.Generator, k=30) -> np.ndarray:
    """n well-spread seed points inside poly (best-candidate sampling)."""
    minx, miny, maxx, maxy = poly.bounds
    pts = []
    # seed first point at centroid-ish
    while len(pts) < n:
        best, bestd = None, -1
        for _ in range(k):
            p = (rng.uniform(minx, maxx), rng.uniform(miny, maxy))
            if not poly.contains(Point(p)):
                continue
            if not pts:
                best = p; break
            d = min((p[0]-q[0])**2 + (p[1]-q[1])**2 for q in pts)
            if d > bestd:
                bestd, best = d, p
        if best is not None:
            pts.append(best)
    return np.array(pts)

def jagged_polyline(p0, p1, rng, amp_frac=0.07, octaves=4, spacing=2.2):
    """Fractal crack between fixed endpoints p0,p1 (perp. displacement,
    windowed to 0 at the ends so junctions stay connected)."""
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    if L < 3.0:
        return np.array([p0, p1])
    d = (p1 - p0) / L
    nrm = np.array([-d[1], d[0]])
    npts = max(5, int(L / spacing))
    ts = np.linspace(0, 1, npts)
    base = np.outer(1 - ts, p0) + np.outer(ts, p1)
    disp = np.zeros(npts)
    a = amp_frac * L
    for o in range(octaves):
        nctrl = 2**(o+1) + 1
        cvals = rng.uniform(-1, 1, nctrl)
        disp += a * np.interp(ts, np.linspace(0, 1, nctrl), cvals)
        a *= 0.5
    disp *= np.sin(np.pi * ts)               # zero at both endpoints
    return base + np.outer(disp, nrm)

def on_boundary(seg: LineString, boundary: LineString, tol=0.05) -> bool:
    mid = seg.interpolate(0.5, normalized=True)
    return boundary.distance(mid) < tol

def longest_flat_run(ring_coords, ang_tol_deg=8.0):
    """Longest maximal run of near-collinear consecutive edges on a ring.
    Returns (length_mm, (start_pt, end_pt))."""
    pts = [np.array(p, float) for p in ring_coords[:-1]]  # drop closing dup
    n = len(pts)
    best_len, best_seg = 0.0, (pts[0], pts[0])
    # iterate every starting edge, extend while direction stays collinear
    for s in range(n):
        a = pts[s]; b = pts[(s+1) % n]
        d0 = b - a
        if np.linalg.norm(d0) < 1e-6:
            continue
        d0n = d0 / np.linalg.norm(d0)
        run_start = a
        run_end = b
        length = np.linalg.norm(d0)
        j = (s+1) % n
        cnt = 0
        while cnt < n:
            c = pts[(j+1) % n]
            e = c - run_end
            if np.linalg.norm(e) < 1e-6:
                break
            en = e / np.linalg.norm(e)
            ang = math.degrees(math.acos(max(-1, min(1, float(np.dot(d0n, en))))))
            if ang <= ang_tol_deg:
                run_end = c
                length = float(np.linalg.norm(run_end - run_start))
                j = (j+1) % n
                cnt += 1
            else:
                break
        if length > best_len:
            best_len, best_seg = length, (run_start.copy(), run_end.copy())
    return best_len, best_seg

# ----------------------------------------------------------------------
# 3. mass model (15% infill, 3 walls, solid top/bottom)
# ----------------------------------------------------------------------
def estimate_mass_g(area_mm2, perimeter_mm, thickness=THICKNESS_MM, infill=INFILL,
                    wall_count=3, ext_width=0.45, skin_per_side=0.8):
    skin_h = min(2*skin_per_side, thickness)
    V_skin = area_mm2 * skin_h
    band_h = thickness - skin_h
    wall_t = wall_count * ext_width
    V_wall = perimeter_mm * wall_t * band_h
    interior = max(area_mm2 - perimeter_mm*wall_t, 0.0)
    V_infill = interior * band_h * infill
    V_mm3 = V_skin + V_wall + V_infill
    return PLA_DENSITY * V_mm3 / 1000.0

# ----------------------------------------------------------------------
# 4. build one fracture set
# ----------------------------------------------------------------------
@dataclass
class FragMetric:
    name: str
    area_mm2: float
    perimeter_mm: float
    bbox_w: float
    bbox_h: float
    max_dim_mm: float
    thickness_mm: float
    mass_g: float
    grip_edge_mm: float
    n_fracture_edges: int
    n_original_edges: int

GRIP_KEEP = 26.0   # internal ridge length above which we may keep it flat

def _make_fragments(art, boundary, n_pieces, sub_seed):
    """Full geometric pipeline for one attempt. Returns (frag_polys, voids)
    or (None, None) on a structural miss. Deterministic in sub_seed."""
    rng = np.random.default_rng(sub_seed)
    seeds = poisson_seeds(art, n_pieces, rng, k=45)
    mp = MultiPoint([tuple(p) for p in seeds])
    ridges = shapely.voronoi_polygons(mp, extend_to=art, only_edges=True)
    internal = ridges.intersection(art)
    straight_net = unary_union([internal, boundary])
    seg_list = [s for s in (straight_net.geoms if hasattr(straight_net, "geoms") else [straight_net])
                if isinstance(s, LineString) and s.length > 1e-3]
    straight_faces = [f for f in polygonize(straight_net) if f.area > AREA_MIN_MM2]
    if len(straight_faces) != n_pieces:
        return None, None
    seg_is_boundary = [on_boundary(s, boundary) for s in seg_list]

    # choose which internal ridges stay FLAT to serve as grip edges:
    # one per face that lacks a long-enough boundary edge.
    keep_flat = [False]*len(seg_list)
    for face in straight_faces:
        fb = face.boundary
        member = [i for i, s in enumerate(seg_list)
                  if fb.distance(s.interpolate(0.5, normalized=True)) < 0.08]
        if any(seg_is_boundary[i] and seg_list[i].length >= GRIP_KEEP for i in member):
            continue
        internal_members = [i for i in member if not seg_is_boundary[i]]
        if internal_members:
            j = max(internal_members, key=lambda i: seg_list[i].length)
            keep_flat[j] = True

    # build the final (noised) line network -> shared ridges noised once
    final_lines = []
    for i, s in enumerate(seg_list):
        if seg_is_boundary[i] or keep_flat[i]:
            final_lines.append(s)                       # flat
        else:
            c = list(s.coords)
            jl = jagged_polyline(c[0], c[-1], rng)
            final_lines.append(LineString([tuple(p) for p in jl]))
    net = unary_union(final_lines)
    faces = [f.intersection(art) for f in polygonize(net) if f.area > AREA_MIN_MM2]
    faces = [f for f in faces if f.geom_type == "Polygon" and f.area > AREA_MIN_MM2]
    if len(faces) != n_pieces:
        return None, None

    # clean seed->face bijection (nearest-face fallback)
    frag_polys = [None]*len(seeds)
    used = set()
    for ki, p in enumerate(seeds):
        pt = Point(p)
        owner = next((fj for fj, f in enumerate(faces) if fj not in used and f.contains(pt)), None)
        if owner is None:
            cand = [(fj, faces[fj].centroid.distance(pt)) for fj in range(len(faces)) if fj not in used]
            owner = min(cand, key=lambda t: t[1])[0] if cand else None
        if owner is not None:
            used.add(owner); frag_polys[ki] = faces[owner]
    frag_polys = [f for f in frag_polys if f is not None]
    if len(frag_polys) != n_pieces:
        return None, None

    # remember each grip edge so the chips never eat into it
    grip_pre = []
    for f in frag_polys:
        glen, gseg = longest_flat_run(list(f.exterior.coords))
        grip_pre.append(LineString([tuple(gseg[0]), tuple(gseg[1])]) if glen > 1 else f.centroid)

    # modeled erosion: small worn negative buffer (rounded joins)
    eroded = []
    for f in frag_polys:
        e = f.buffer(-0.25, join_style=1).buffer(0.0)
        eroded.append(f if (e.is_empty or e.geom_type != "Polygon") else e)
    frag_polys = eroded

    # 1-2 missing chips on fracture corners, kept >=6 mm clear of grip edges
    n_chips = int(rng.integers(1, 3))
    chips_done, voids, tries = 0, [], 0
    while chips_done < n_chips and tries < 80:
        tries += 1
        fi = int(rng.integers(0, len(frag_polys)))
        ring = list(frag_polys[fi].exterior.coords)
        cx, cy = ring[int(rng.integers(0, len(ring)-1))]
        r = float(rng.uniform(2.5, 4.5))
        if grip_pre[fi].distance(Point(cx, cy)) < r + 6.0:
            continue
        newp = frag_polys[fi].difference(Point(cx, cy).buffer(r, resolution=8))
        if newp.geom_type == "Polygon" and newp.area > AREA_MIN_MM2 and \
           (frag_polys[fi].area - newp.area) > 3.0:
            frag_polys[fi] = newp
            voids.append({"fragment": fi, "x": round(cx,2), "y": round(cy,2), "r": round(r,2)})
            chips_done += 1
    if chips_done == 0:
        return None, None   # need >=1 missing chip
    return frag_polys, voids


def _frag_ok(poly):
    """Measured acceptance test on the REAL output geometry."""
    minx, miny, maxx, maxy = poly.bounds
    max_dim = max(maxx-minx, maxy-miny, THICKNESS_MM)
    mass = estimate_mass_g(poly.area, poly.length)
    glen, _ = longest_flat_run(list(poly.exterior.coords))
    return (glen >= GRIP_EDGE_MIN and max_dim <= MAX_DIM_MM and mass <= MASS_LIMIT_G)


def build_set(set_name: str, outline_key: str, n_pieces: int, seed: int):
    art = shapely.set_precision(OUTLINES[outline_key](), 1e-6)
    boundary = art.boundary

    # generate-then-validate-output: accept the first deterministic attempt
    # whose ACTUAL fragments all pass grip/maxdim/mass + chip-count.
    frag_polys, voids = None, None
    for attempt in range(400):
        fp, vd = _make_fragments(art, boundary, n_pieces, seed * 100003 + attempt)
        if fp is None:
            continue
        if all(_frag_ok(p) for p in fp) and 1 <= len(vd) <= 2:
            frag_polys, voids = fp, vd
            break
    if frag_polys is None:
        raise RuntimeError(f"{set_name}: no valid arrangement in 400 attempts")

    # --- export + metrics ---
    set_dir = OUT / set_name
    (set_dir / "stl").mkdir(parents=True, exist_ok=True)
    (set_dir / "step").mkdir(parents=True, exist_ok=True)

    metrics = []
    frag_records = []
    assembled_meshes = []
    for idx, poly in enumerate(frag_polys):
        poly = shapely.set_precision(poly.buffer(0), 1e-6)
        if poly.geom_type != "Polygon":
            poly = max(poly.geoms, key=lambda g: g.area)
        name = f"{set_name}_frag_{idx:02d}"

        # STL via trimesh (hole-safe straight extrude -> vertical walls)
        mesh = trimesh.creation.extrude_polygon(poly, height=THICKNESS_MM)
        mesh.export(set_dir / "stl" / f"{name}.stl")
        assembled_meshes.append(mesh.copy())

        # STEP via cadquery (same 2D polygon -> identical geometry)
        ext = [(float(x), float(y)) for x, y in list(poly.exterior.coords)[:-1]]
        solid = cq.Workplane("XY").polyline(ext).close().extrude(THICKNESS_MM)
        for ring in poly.interiors:
            hp = [(float(x), float(y)) for x, y in list(ring.coords)[:-1]]
            if len(hp) >= 3:
                cutter = cq.Workplane("XY").polyline(hp).close().extrude(THICKNESS_MM)
                solid = solid.cut(cutter)
        cq.exporters.export(solid, str(set_dir / "step" / f"{name}.step"))

        # metrics
        minx, miny, maxx, maxy = poly.bounds
        bw, bh = maxx-minx, maxy-miny
        area = poly.area
        per = poly.length
        mass = estimate_mass_g(area, per)
        glen, gseg = longest_flat_run(list(poly.exterior.coords))
        max_dim = max(bw, bh, THICKNESS_MM)

        # per-edge fracture/original labels for LEAD B
        ring = list(poly.exterior.coords)
        edge_labels = []
        for a, b in zip(ring[:-1], ring[1:]):
            seg = LineString([a, b])
            edge_labels.append("original" if on_boundary(seg, boundary, tol=0.6) else "fracture")
        n_orig = sum(1 for e in edge_labels if e == "original")
        n_frac = len(edge_labels) - n_orig

        metrics.append(FragMetric(name, round(area,1), round(per,1), round(bw,1),
                                   round(bh,1), round(max_dim,1), THICKNESS_MM,
                                   round(mass,1), round(glen,1), n_frac, n_orig))
        frag_records.append({
            "name": name,
            "contour_xy": [[round(float(x),3), round(float(y),3)] for x,y in ring],
            "edge_labels": edge_labels,
            "thickness_mm": THICKNESS_MM,
            "area_mm2": round(area,2),
            "mass_g": round(mass,2),
            # ground-truth placement = identity (fragments authored in the
            # assembled frame; LEAD B scatters them, true transform known)
            "gt_transform": {"x": 0.0, "y": 0.0, "theta_deg": 0.0},
            "grip_edge": {
                "length_mm": round(glen,2),
                "p0": [round(float(gseg[0][0]),3), round(float(gseg[0][1]),3)],
                "p1": [round(float(gseg[1][0]),3), round(float(gseg[1][1]),3)],
            },
        })

    # assembled artifact mesh (for preview / D9 backlit render)
    if assembled_meshes:
        trimesh.util.concatenate(assembled_meshes).export(set_dir / f"{set_name}_assembled.stl")

    # handoff json for LEAD B (one source of truth)
    handoff = {
        "set_name": set_name,
        "artifact_outline": outline_key,
        "placeholder": True,
        "note": "Placeholder culturally-appropriate form; replace with photogrammetry "
                "model of the temple artifact when the photo arrives (spec s7.1).",
        "seed": seed,
        "n_pieces": len(frag_records),
        "thickness_mm": THICKNESS_MM,
        "infill": INFILL,
        "missing_chips": voids,
        "outline_xy": [[round(float(x),3), round(float(y),3)] for x,y in list(art.exterior.coords)],
        "fragments": frag_records,
    }
    (set_dir / "fragments.json").write_text(json.dumps(handoff, indent=2))

    return metrics, voids


# ----------------------------------------------------------------------
# 5. generate all sets + verify acceptance criteria
# ----------------------------------------------------------------------
SETS = [
    # set_name,        outline, pieces, seed
    ("set_A_niche_6",  "niche",  6, 11),   # hero demo set (6 pieces)
    ("set_B_panel_8",  "panel",  8, 23),   # video set (8 pieces, wide panel)
    ("set_C_tile_7",   "tile",   7, 37),   # extra distinct set
    ("set_D_panel_6",  "panel",  6, 51),   # second distinct 6-piece set
]

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows = []
    summary = []
    print(f"{'fragment':22} {'area':>7} {'maxdim':>7} {'thick':>6} {'mass_g':>7} {'grip':>6}  flat>=25")
    print("-"*78)
    for set_name, okey, n, seed in SETS:
        metrics, voids = build_set(set_name, okey, n, seed)
        n_grip_ok = 0
        for m in metrics:
            ok_grip = m.grip_edge_mm >= GRIP_EDGE_MIN
            ok_dim  = m.max_dim_mm <= MAX_DIM_MM
            ok_mass = m.mass_g <= MASS_LIMIT_G
            n_grip_ok += int(ok_grip)
            flag = "OK" if (ok_grip and ok_dim and ok_mass) else "FAIL"
            print(f"{m.name:22} {m.area_mm2:7.0f} {m.max_dim_mm:7.1f} {m.thickness_mm:6.1f} "
                  f"{m.mass_g:7.1f} {m.grip_edge_mm:6.1f}  {flag}")
            all_rows.append({"set": set_name, **asdict(m)})
        summary.append({
            "set": set_name, "outline": okey, "pieces": len(metrics),
            "missing_chips": len(voids),
            "grip_ok": n_grip_ok, "all_grip_ok": n_grip_ok == len(metrics),
            "max_dim_ok": all(m.max_dim_mm <= MAX_DIM_MM for m in metrics),
            "mass_ok": all(m.mass_g <= MASS_LIMIT_G for m in metrics),
            "max_mass_g": round(max(m.mass_g for m in metrics),1),
            "max_dim_mm": round(max(m.max_dim_mm for m in metrics),1),
            "min_grip_mm": round(min(m.grip_edge_mm for m in metrics),1),
        })
        print("-"*78)

    # write CSV + summary json
    import csv
    with open(OUT / "fragment_metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)
    (OUT / "sets_summary.json").write_text(json.dumps(summary, indent=2))

    # ---- acceptance gate ----
    counts = sorted(s["pieces"] for s in summary)
    print("\n=== ACCEPTANCE (D5 / s7.2) ===")
    print(f"sets generated      : {len(summary)}  (need >=3)            -> {'PASS' if len(summary)>=3 else 'FAIL'}")
    print(f"has 6-piece set     : {6 in counts}                          -> {'PASS' if 6 in counts else 'FAIL'}")
    print(f"has 8-piece set     : {8 in counts}                          -> {'PASS' if 8 in counts else 'FAIL'}")
    print(f"every frag grip>=25 : {all(s['all_grip_ok'] for s in summary)} -> {'PASS' if all(s['all_grip_ok'] for s in summary) else 'FAIL'}")
    print(f"every frag maxdim<=100: {all(s['max_dim_ok'] for s in summary)} -> {'PASS' if all(s['max_dim_ok'] for s in summary) else 'FAIL'}")
    print(f"every frag mass<=60g : {all(s['mass_ok'] for s in summary)}   -> {'PASS' if all(s['mass_ok'] for s in summary) else 'FAIL'}")
    print(f"each set 1-2 chips   : {all(1<=s['missing_chips']<=2 for s in summary)} -> {'PASS' if all(1<=s['missing_chips']<=2 for s in summary) else 'FAIL'}")
    ok = (len(summary)>=3 and 6 in counts and 8 in counts
          and all(s['all_grip_ok'] for s in summary)
          and all(s['max_dim_ok'] for s in summary)
          and all(s['mass_ok'] for s in summary)
          and all(1<=s['missing_chips']<=2 for s in summary))
    print(f"\nOVERALL: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())

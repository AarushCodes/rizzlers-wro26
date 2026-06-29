#!/usr/bin/env python3
"""
SANDHI - Simulated backlit silhouette images  (D9)
========================================================================
A CLI agent cannot operate a 3D printer or a camera, so the *physical*
print + photograph step (D9) cannot be executed here. This script
produces the faithful stand-in that unblocks the software pipeline: a top-down BACKLIT
SILHOUETTE of each fragment set, scattered face-up and separated exactly
as the operator would place them (§5.5), rendered the way the backlit
opal-acrylic bed presents them to the overhead camera (§5.3) -> opaque
PLA fragments read black, the bed glows.

For each set it writes:
  deliverables/backlit_images/<set>_backlit_scatter.png   (the software pipeline input)
  deliverables/backlit_images/<set>_scatter_gt.json       (ground-truth poses)
These are the real-image substitute for §19 validation until physical
photographs exist; the STLs in deliverables/fragments/<set>/stl are the
exact geometry to print and re-photograph when hardware is available.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, FancyBboxPatch
from matplotlib.path import Path as MplPath
from shapely.geometry import Polygon
from shapely.affinity import rotate, translate

ROOT = Path(__file__).resolve().parent.parent
FRAG = ROOT / "deliverables" / "fragments"
OUT = ROOT / "deliverables" / "backlit_images"
OUT.mkdir(parents=True, exist_ok=True)

BED = 300.0       # 300 x 300 mm work area
GAP = 7.0         # min separation between pieces (mm) - clean segmentation
MARGIN = 14.0     # keep pieces inside the central region

def poly_to_path(poly):
    verts, codes = [], []
    rings = [poly.exterior] + list(poly.interiors)
    for ring in rings:
        xy = list(ring.coords)
        verts.append(xy[0]); codes.append(MplPath.MOVETO)
        for p in xy[1:]:
            verts.append(p); codes.append(MplPath.LINETO)
        codes[-1] = MplPath.CLOSEPOLY
    return MplPath(verts, codes)

def scatter_set(set_name, seed):
    hdr = json.loads((FRAG / set_name / "fragments.json").read_text())
    polys = [Polygon(f["contour_xy"]) for f in hdr["fragments"]]
    rng = np.random.default_rng(seed)
    placed, gt = [], []
    lim = BED/2 - MARGIN
    for f, poly in zip(hdr["fragments"], polys):
        c = poly.centroid
        p0 = translate(poly, -c.x, -c.y)           # centroid at origin
        ok = False
        for _ in range(2000):
            th = float(rng.uniform(0, 360))
            pr = rotate(p0, th, origin=(0, 0))
            minx, miny, maxx, maxy = pr.bounds
            cx = float(rng.uniform(-lim - minx, lim - maxx))
            cy = float(rng.uniform(-lim - miny, lim - maxy))
            cand = translate(pr, cx, cy)
            if all(cand.distance(q) > GAP for q in placed):
                placed.append(cand)
                gt.append({"name": f["name"], "x": round(cx, 2), "y": round(cy, 2),
                           "theta_deg": round(th, 1)})
                ok = True
                break
        if not ok:
            placed.append(translate(pr, 0, 0))
            gt.append({"name": f["name"], "x": 0, "y": 0, "theta_deg": round(th, 1)})
    return placed, gt, hdr

def render(set_name, placed, n_pieces):
    fig, ax = plt.subplots(figsize=(8, 8), dpi=200)
    fig.patch.set_facecolor("#1b1b1d")            # dark matte surround
    ax.set_facecolor("#1b1b1d")
    ax.set_xlim(-BED/2-12, BED/2+12); ax.set_ylim(-BED/2-12, BED/2+12)
    ax.set_aspect("equal"); ax.axis("off")
    # glowing opal-acrylic bed
    ax.add_patch(FancyBboxPatch((-BED/2, -BED/2), BED, BED,
                 boxstyle="round,pad=0,rounding_size=6", fc="#fcfcf4", ec="#d8d8c8", lw=2,
                 zorder=1))
    # opaque fragments read black
    for poly in placed:
        ax.add_patch(PathPatch(poly_to_path(poly), fc="#0b0b0d", ec="#000000",
                     lw=0.6, zorder=2))
    ax.text(0, -BED/2-6, f"{set_name}  ·  {n_pieces} pieces  ·  simulated backlit silhouette",
            ha="center", va="top", color="#cfcfcf", fontsize=9)
    fig.savefig(OUT / f"{set_name}_backlit_scatter.png", bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)

SEEDS = {"set_A_niche_6": 101, "set_B_panel_8": 202, "set_C_tile_7": 303, "set_D_panel_6": 404}

def main():
    contact = []
    for set_name in sorted(SEEDS):
        if not (FRAG / set_name / "fragments.json").exists():
            continue
        placed, gt, hdr = scatter_set(set_name, SEEDS[set_name])
        render(set_name, placed, hdr["n_pieces"])
        (OUT / f"{set_name}_scatter_gt.json").write_text(json.dumps({
            "set_name": set_name, "bed_mm": BED, "n_pieces": hdr["n_pieces"],
            "note": "Ground-truth scatter poses for the simulated backlit image. "
                    "the solver's solver output is scored against these (and the assembled "
                    "fragments.json) per §19.",
            "poses": gt}, indent=2))
        print(f"{set_name}: {hdr['n_pieces']} pieces scattered + rendered")
        contact.append(set_name)
    print("backlit images:", len(contact))

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
SANDHI - Render pipeline  (D6 + D10, Round-2 fidelity)
=============================================================================
Offscreen VTK/PyVista renders from cad/parts_manifest.json with per-material
PBR (metal / plastic / rubber / acrylic), studio lighting + shadows.
  - hero          full robot
  - exploded      exploded view + printed-vs-bought legend (D6)
  - gripper       end-effector pinching a real fragment flat on its grip edge
  - vision        the vision & lighting rig (D3/D10)
Usage: python render.py [view ...]
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pyvista as pv
import trimesh

pv.OFF_SCREEN = True
ROOT = Path(__file__).resolve().parent.parent
MAN = json.loads((ROOT / "cad" / "parts_manifest.json").read_text())

# --- report (charcoal) theme: `--report` re-skins the figures for the report
#     figure family (ART_DIRECTION.md): Charcoal ground, rim-lit, transparent PNG.
REPORT = "--report" in sys.argv
if REPORT:
    sys.argv = [a for a in sys.argv if a != "--report"]
CHARCOAL = (0.094, 0.094, 0.106)     # #18181B
STONE = (0.953, 0.933, 0.890)        # #F3EEE3
TXT = STONE if REPORT else "black"
OUT = ROOT / "deliverables" / "renders" / ("report" if REPORT else "")
OUT.mkdir(parents=True, exist_ok=True)
RES = (2400, 1800)

LEGEND_COLOR = {
    "Printed (PLA)": (0.91, 0.55, 0.20),
    "Printed (TPU)": (0.16, 0.16, 0.19),
    "Bought":        (0.62, 0.64, 0.67),
}
# per-material PBR (metallic, roughness) - anodized alu / black plastic are
# mostly DIFFUSE (low metallic) so they read light/dark, not mirror-black
MAT = {
    "alu":    (0.18, 0.55), "steel": (0.45, 0.35), "motor": (0.10, 0.50),
    "black":  (0.05, 0.55), "brass": (0.55, 0.40), "pla":   (0.00, 0.55),
    "tpu":    (0.00, 0.95), "acrylic": (0.00, 0.12), "wood": (0.00, 0.78),
    "pcb":    (0.10, 0.55), "led":   (0.00, 0.45),
}

def load_mesh(stl, explode_vec=None, explode=0.0, translate=None):
    tm = trimesh.load(ROOT / stl, force="mesh")
    mesh = pv.wrap(tm)
    if explode and explode_vec is not None:
        mesh = mesh.translate(np.array(explode_vec, float) * explode, inplace=False)
    if translate is not None:
        mesh = mesh.translate(translate, inplace=False)
    return mesh

def base_plotter(shadows=True):
    p = pv.Plotter(off_screen=True, window_size=RES, lighting="none")
    if REPORT:
        p.set_background(CHARCOAL)
        p.add_light(pv.Light(position=(-650, 650, 1000), intensity=0.85, color=(0.82, 0.89, 1.0)))
        p.add_light(pv.Light(position=(600, -450, 380), intensity=0.34, color=(1.0, 0.94, 0.82)))
        p.add_light(pv.Light(position=(750, 320, 520), intensity=0.32, color=(0.9, 0.95, 1.0)))
        p.add_light(pv.Light(position=(0, 0, -480), intensity=0.08, color="white"))
    else:
        p.set_background("white", top=(0.80, 0.87, 0.96))
        p.add_light(pv.Light(position=(700, -520, 1150), focal_point=(0, 0, 80),
                             intensity=1.05, color="white"))
        p.add_light(pv.Light(position=(-720, -250, 520), intensity=0.40, color="white"))
        p.add_light(pv.Light(position=(150, 820, 520), intensity=0.34, color="white"))
        p.add_light(pv.Light(position=(0, 0, -560), intensity=0.12, color="white"))
    try: p.enable_anti_aliasing("ssaa")
    except Exception: pass
    # NB: VTK offscreen shadow maps banded badly here; rely on the light rig
    # + matte materials for depth instead of cast shadows.
    return p

def add_mesh(p, mesh, color, material, opacity=1.0):
    met, rough = MAT.get(material, MAT["pla"])
    p.add_mesh(mesh, color=color, smooth_shading=True, specular=0.35,
               specular_power=22, pbr=True, metallic=met, roughness=rough,
               opacity=opacity, ambient=0.20 if REPORT else 0.0)

def add_parts(p, explode=0.0, subsystems=None, by_legend=False, skip=None):
    for m in MAN:
        if subsystems and m["subsystem"] not in subsystems:
            continue
        if skip and m["name"] in skip:
            continue
        mesh = load_mesh(m["stl"], m["explode"], explode)
        color = LEGEND_COLOR[m["class"]] if by_legend else tuple(m["color"])
        mat = m.get("material", "pla")
        add_mesh(p, mesh, color, mat, opacity=0.55 if mat == "acrylic" else 1.0)

def ground(p, z=-12.5, size=950):
    if REPORT:
        return                      # machine floats on Charcoal (no floor)
    plane = pv.Plane(center=(0, 0, z), direction=(0, 0, 1), i_size=size, j_size=size)
    p.add_mesh(plane, color=(0.92, 0.92, 0.94), specular=0.04, ambient=0.45, roughness=0.9)

def shot(p, focal, azimuth, elevation, fname, zoom=1.3):
    az, el = np.radians(azimuth), np.radians(elevation)
    direction = np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])
    eye = np.array(focal, float) + direction * 1200.0
    p.camera_position = [tuple(eye), tuple(focal), (0, 0, 1)]
    p.reset_camera()
    p.camera.zoom(zoom)
    p.screenshot(str(fname), transparent_background=REPORT)
    print("wrote", fname.name)

# ----------------------------------------------------------------------
def render_hero():
    p = base_plotter(); ground(p)
    add_parts(p)
    shot(p, (0, 0, 110), azimuth=-58, elevation=20, fname=OUT / "hero_full_robot.png", zoom=1.35)
    p.close()

def render_exploded():
    p = base_plotter(shadows=False)
    add_parts(p, explode=1.18, by_legend=True)
    p.add_text("Sandhi - exploded view", position="upper_left", font_size=22, color=TXT)
    W = RES[0]
    p.add_text("Printed (PLA)", position=(W-560, RES[1]-90),  font_size=24, color=LEGEND_COLOR["Printed (PLA)"])
    p.add_text("Printed (TPU)", position=(W-560, RES[1]-140), font_size=24,
               color=(0.62, 0.62, 0.66) if REPORT else LEGEND_COLOR["Printed (TPU)"])
    p.add_text("Bought",        position=(W-560, RES[1]-190), font_size=24,
               color=(0.72, 0.74, 0.77) if REPORT else (0.45, 0.47, 0.5))
    shot(p, (0, 0, 80), azimuth=-58, elevation=18, fname=OUT / "exploded_view.png", zoom=1.05)
    p.close()

def render_gripper():
    """Fragment lies FLAT on the bed; the two fingers descend and pinch two
    opposite flat edges (one being the grip edge), engaging the upper portion,
    tips clearing the bed. Jaw is actuated to the piece width (-1.5 mm squeeze)."""
    HX, HY = -25.0, 5.0
    setdir = ROOT / "deliverables/fragments/set_A_niche_6"
    hdr = json.loads((setdir / "fragments.json").read_text())

    def prep(rec):
        m = trimesh.load(setdir / "stl" / (rec["name"] + ".stl"), force="mesh")
        m.apply_translation([-m.centroid[0], -m.centroid[1], 0])
        p0 = np.array(rec["grip_edge"]["p0"]); p1 = np.array(rec["grip_edge"]["p1"])
        d = p1 - p0
        m.apply_transform(trimesh.transformations.rotation_matrix(
            np.radians(90 - np.degrees(np.arctan2(d[1], d[0]))), [0, 0, 1]))
        b = m.bounds
        m.apply_translation([HX - (b[0][0]+b[1][0])/2, HY - (b[0][1]+b[1][1])/2, 16 - b[0][2]])
        return m, (m.bounds[1][0] - m.bounds[0][0])   # gripped width along X

    # pick the fragment whose gripped width best fits a clean ~38 mm jaw
    best = min(hdr["fragments"],
               key=lambda r: abs(prep(r)[1] - 38) if r["grip_edge"]["length_mm"] >= 28 else 1e9)
    frag, W = prep(best)

    p = base_plotter()
    target = W/2 - 0.75            # 1.5 mm total squeeze margin (§5.2)
    dR = target - 15.0             # model pads' inner faces are at +/-15
    actuate = {"finger_R": (dR, 0, 0), "tpu_pad_R": (dR, 0, 0),
               "finger_L": (-dR, 0, 0), "tpu_pad_L": (-dR, 0, 0)}
    for m in MAN:
        if m["subsystem"] != "gripper":
            continue
        mesh = load_mesh(m["stl"], translate=actuate.get(m["name"]))
        add_mesh(p, mesh, tuple(m["color"]), m.get("material", "pla"))
    # the fragment + a small backlit bed patch underneath
    add_mesh(p, pv.wrap(frag), (0.80, 0.69, 0.54), "pla")
    bx = pv.Cube(center=(HX, HY, 13.5), x_length=W+46,
                 y_length=(frag.bounds[1][1]-frag.bounds[0][1])+40, z_length=5)
    add_mesh(p, bx, (0.97, 0.97, 0.92), "acrylic", opacity=0.45)
    p.add_text("Compliant pinch gripper - MG90S + TPU pads on a 12 mm fragment",
               position="lower_edge", font_size=20, color=TXT)
    shot(p, (HX, HY, 32), azimuth=-104, elevation=14, fname=OUT / "gripper_closeup.png", zoom=1.05)
    p.close()

def render_vision():
    p = base_plotter(); ground(p)
    add_parts(p, subsystems={"vision", "frame", "bed", "trays"})
    shot(p, (0, 40, 140), azimuth=-52, elevation=18, fname=OUT / "vision_lighting_rig.png", zoom=1.2)
    p.close()

def render_annotated():
    """D2 engineering money-shot: hero render with 3D-ANCHORED callouts +
    dimension lines (attached to real 3D points, not pixels)."""
    ACC = "#13457a"
    p = base_plotter(); ground(p)
    add_parts(p)

    def dim(a, b, label):
        tube = pv.Line(a, b).tube(radius=1.6)
        p.add_mesh(tube, color=ACC)
        for e in (a, b):                       # end ticks (spheres)
            p.add_mesh(pv.Sphere(radius=3.2, center=e), color=ACC)
        mid = tuple((np.array(a)+np.array(b))/2)
        p.add_point_labels([mid], [label], font_size=26, text_color=ACC,
                           shape="rounded_rect", shape_color="white", shape_opacity=0.9,
                           fill_shape=True, show_points=False, margin=4, bold=True,
                           always_visible=True)
    # four motion axes
    dim((-150, -178, 17), (150, -178, 17), "X  ·  300 mm")
    dim((-232, -150, 17), (-232, 150, 17), "Y  ·  300 mm")
    dim((42, -34, 60), (42, -34, 90), "Z  ·  30 mm  (servo)")
    # theta arc + label
    ang = np.linspace(np.radians(-200), np.radians(200), 80)
    arc = np.c_[(-25) + 33*np.cos(ang), 5 + 33*np.sin(ang), np.full_like(ang, 90)]
    p.add_mesh(pv.lines_from_points(arc).tube(radius=1.6), color=ACC)
    p.add_point_labels([tuple(arc[0])], ["theta  ·  +/-200 deg"], font_size=26, text_color=ACC,
                       shape="rounded_rect", shape_color="white", shape_opacity=0.9,
                       fill_shape=True, show_points=False, margin=4, bold=True, always_visible=True)

    # head stack-order + subsystem callouts (anchored to real 3D points)
    pts = [(-25, 5, 156), (-3, 5, 135), (-25, 5, 90), (-25, 5, 44),
           (70, 70, 16), (0, 0, 256)]
    labs = ["1  X/Y carriage", "2  Z servo-lift (MG996R)", "3  theta bearing + GT2 pulley (28BYJ)",
            "4  gripper (MG90S + TPU pads)", "backlit opal-acrylic bed",
            "1080p UVC webcam boom (~240 mm)"]
    p.add_point_labels(pts, labs, font_size=24, text_color="black",
                       shape="rounded_rect", shape_color=(1, 1, 0.86), shape_opacity=0.92,
                       fill_shape=True, show_points=True, point_color=ACC, point_size=12,
                       margin=4, always_visible=True)

    p.add_text("SANDHI - Cartesian moving-gantry  (head stack: X/Y -> Z -> theta -> gripper)",
               position="upper_left", font_size=22, color=TXT)
    p.add_text("Footprint 493 x 475 x 288 mm   -   fits a 120 x 60 cm table & a 2 x 2 x 2 m booth",
               position="lower_edge", font_size=22, color=TXT)
    shot(p, (0, 10, 120), azimuth=-58, elevation=20, fname=OUT / "hero_annotated.png", zoom=1.18)
    p.close()

VIEWS = {"hero": render_hero, "exploded": render_exploded,
         "gripper": render_gripper, "vision": render_vision,
         "annotated": render_annotated}

if __name__ == "__main__":
    for v in (sys.argv[1:] or list(VIEWS)):
        VIEWS[v]()

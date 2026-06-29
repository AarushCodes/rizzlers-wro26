#!/usr/bin/env python3
"""
SANDHI - Parametric CAD assembly  (D1-D4)
================================================================
Cartesian moving-gantry over a fixed backlit bed, modelled to the
committed dimensions of the Sandhi design spec s5.1-s5.5.

Builds every subsystem as a CadQuery solid, tags each part with its
LEGEND class -- Printed (PLA) / Printed (TPU) / Bought -- and a render
colour, then exports:
  deliverables/cad_step/sandhi_robot.step        full editable assembly
  deliverables/cad_step/sandhi_gripper.step      D2 end-effector detail
  deliverables/cad_stl/<part>.stl                per-part meshes
  deliverables/cad_stl/sandhi_robot_assembled.stl  combined mesh
  cad/parts_manifest.json                        name/class/colour/explode

Coordinates: world mm, Z up, origin at the bed centre, baseboard top z=0.
The 300x300 mm work area is centred on the origin (BED frame, s4).
"""
from __future__ import annotations
import json, math
from pathlib import Path
import cadquery as cq
import trimesh

ROOT = Path(__file__).resolve().parent.parent
STEP = ROOT / "deliverables" / "cad_step"
STL  = ROOT / "deliverables" / "cad_stl"
CAD  = ROOT / "cad"
for d in (STEP, STL, CAD):
    d.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------
# legend classes + render colours
PLA   = "Printed (PLA)"
TPU   = "Printed (TPU)"
BOUGHT = "Bought"
COL = {
    "pla":    (0.91, 0.55, 0.20),
    "tpu":    (0.16, 0.16, 0.19),
    "alu":    (0.80, 0.81, 0.84),
    "motor":  (0.11, 0.11, 0.13),
    "steel":  (0.62, 0.64, 0.67),
    "brass":  (0.85, 0.66, 0.30),
    "acrylic":(0.74, 0.88, 0.96),
    "wood":   (0.81, 0.64, 0.40),
    "pcb":    (0.09, 0.34, 0.20),
    "black":  (0.07, 0.07, 0.08),
    "led":    (0.97, 0.97, 0.80),
}

PARTS = []   # list of dicts: name, solid, klass, color, explode, subsystem
def add(name, solid, klass, colorkey, explode=(0, 0, 0), subsystem="misc"):
    PARTS.append(dict(name=name, solid=solid, klass=klass, material=colorkey,
                      color=COL[colorkey], explode=list(explode), subsystem=subsystem))

# ----------------------------------------------------------------------
# primitive helpers
def box(l, w, h, center=(0, 0, 0)):
    return cq.Workplane("XY").box(l, w, h).translate(center)

def cyl(d, h, center=(0, 0, 0), axis="z"):
    s = cq.Workplane("XY").circle(d/2).extrude(h).translate((0, 0, -h/2))
    if axis == "x":
        s = s.rotate((0, 0, 0), (0, 1, 0), 90)
    elif axis == "y":
        s = s.rotate((0, 0, 0), (1, 0, 0), 90)
    return s.translate(center)

def extrusion_2020(length, axis, center):
    s = box(20, 20, length)
    try:
        s = s.edges("|Z").chamfer(1.0)
    except Exception:
        pass
    # central T-slot groove on each of the four long faces (reads as 2020)
    for ang in (0, 90, 180, 270):
        slot = box(4.2, 6.6, length + 1, (10, 0, 0)).rotate((0, 0, 0), (0, 0, 1), ang)
        try:
            s = s.cut(slot)
        except Exception:
            pass
    if axis == "x":
        s = s.rotate((0, 0, 0), (0, 1, 0), 90)
    elif axis == "y":
        s = s.rotate((0, 0, 0), (1, 0, 0), 90)
    return s.translate(center)

# ----------------------------------------------------------------------
# bought components
def nema17(center, shaft="-z"):
    body = box(42.3, 42.3, 39)
    try:
        body = body.edges("|Z").fillet(5.0)          # NEMA17 rounded corners
    except Exception:
        pass
    plate = box(42.3, 42.3, 2, (0, 0, 19.5))         # front bearing plate
    try:
        plate = plate.edges("|Z").fillet(5.0)
    except Exception:
        pass
    boss = cyl(22, 2.5, (0, 0, 21.5))
    shaftc = cyl(5, 22, (0, 0, 31))
    try:
        shaftc = shaftc.cut(box(6, 1.6, 22, (0, 1.9, 31)))   # D-flat
    except Exception:
        pass
    m = body.union(plate).union(boss).union(shaftc)
    rot = {"-z": ((1, 0, 0), 180), "+z": ((1, 0, 0), 0),
           "+x": ((0, 1, 0), 90), "-x": ((0, 1, 0), -90),
           "+y": ((1, 0, 0), -90), "-y": ((1, 0, 0), 90)}[shaft]
    m = m.rotate((0, 0, 0), rot[0], rot[1])
    return m.translate(center)

def stepper_28byj(center):
    can = cyl(28, 19, (0, 0, 0))
    try:
        can = can.edges(">Z or <Z").fillet(1.2)
    except Exception:
        pass
    tab = box(42, 8, 1, (0, 17, 0))
    try:
        tab = tab.faces(">Z").edges("|Y").fillet(0.4)
    except Exception:
        pass
    boss = cyl(9, 2, (0, 0, 10.5))
    shaft = cyl(5, 8, (0, 0, 14))
    try:
        shaft = shaft.cut(box(6, 2, 8, (0, 1.6, 14)))
    except Exception:
        pass
    wirebox = box(14.6, 6, 16, (0, -14, 0))           # blue connector housing
    return can.union(tab).union(boss).union(shaft).union(wirebox).translate(center)

def servo_mg996r(center, rot=None):
    body = box(40.7, 19.7, 36)
    try:
        body = body.edges("|Z").fillet(1.5)
    except Exception:
        pass
    tabs = box(54.9, 19.7, 2.6, (0, 0, 10))
    cap = box(40.7, 19.7, 4, (0, 0, 20)); 
    boss = cyl(13, 4, (0, 0, 22.5))
    horn = cyl(8, 5, (0, 0, 26)).union(cyl(22, 2.5, (0, 0, 28)))
    s = body.union(tabs).union(cap).union(boss).union(horn)
    if rot:
        s = s.rotate((0, 0, 0), rot[0], rot[1])
    return s.translate(center)

def servo_mg90s(center, rot=None):
    body = box(22.8, 12.2, 22.5)
    try:
        body = body.edges("|Z").fillet(1.0)
    except Exception:
        pass
    tabs = box(32.2, 12.2, 2.4, (0, 0, 6.0))
    cap = box(22.8, 12.2, 3.2, (0, 0, 12.6))
    boss = cyl(11, 2.4, (0, 0, 15.4))
    horn = cyl(5.5, 4, (0, 0, 17.5)).union(box(20, 3.4, 2, (5.5, 0, 18.2)))
    s = body.union(tabs).union(cap).union(boss).union(horn)
    if rot:
        s = s.rotate((0, 0, 0), rot[0], rot[1])
    return s.translate(center)

def vwheel(center, axis="y"):
    # Delrin V-wheel: revolve an hour-glass (V-groove) half-profile about Z
    prof = (cq.Workplane("XZ")
            .polyline([(3.1, -5), (12, -5), (12, -3.0), (7.6, 0),
                       (12, 3.0), (12, 5), (3.1, 5)]).close())
    try:
        w = prof.revolve(360, (0, 0, 0), (0, 0, 1))
    except Exception:
        w = cyl(24, 10)
    if axis == "y":
        w = w.rotate((0, 0, 0), (1, 0, 0), 90)
    elif axis == "x":
        w = w.rotate((0, 0, 0), (0, 1, 0), 90)
    return w.translate(center)

def gt2_pulley(center, axis="z"):
    core = cyl(12, 9)
    fl1 = cyl(16, 1.4, (0, 0, 5.0))
    fl2 = cyl(16, 1.4, (0, 0, -5.0))
    hub = cyl(10, 5, (0, 0, 7.2))                    # set-screw collar
    p = core.union(fl1).union(fl2).union(hub)
    if axis == "x":
        p = p.rotate((0, 0, 0), (0, 1, 0), 90)
    elif axis == "y":
        p = p.rotate((0, 0, 0), (1, 0, 0), 90)
    return p.translate(center)

def belt_loop(a, b, fixed, z, along="x", r=7.5, t=1.6, height=7.0):
    """Flat GT2 belt loop (racetrack band) in the XY plane between two
    pulley centres -> reads as a real toothed belt run."""
    c = (a + b) / 2.0
    L = abs(b - a)
    def race(rr):
        if along == "x":
            e1 = cyl(2*rr, height, (a, fixed, 0)); e2 = cyl(2*rr, height, (b, fixed, 0))
            mid = box(L, 2*rr, height, (c, fixed, 0))
        else:
            e1 = cyl(2*rr, height, (fixed, a, 0)); e2 = cyl(2*rr, height, (fixed, b, 0))
            mid = box(2*rr, L, height, (fixed, c, 0))
        return e1.union(e2).union(mid)
    return race(r).cut(race(r - t)).translate((0, 0, z))

def bearing(center, od=40, idd=20, t=12):
    ring = cyl(od, t).cut(cyl(idd, t + 1))
    try:
        ring = ring.faces(">Z").edges().chamfer(0.6)
    except Exception:
        pass
    return ring.translate(center)

def heatset(center, axis="z"):
    return cyl(4.0, 5.0, (0, 0, 0), axis).translate(center)

def webcam(center):
    body = box(34, 26, 26)
    try:
        body = body.edges("|X").fillet(5)
    except Exception:
        pass
    barrel = cyl(20, 8, (0, 0, -14))
    lens = cyl(14, 4, (0, 0, -19)).union(cyl(10, 2, (0, 0, -21)))
    clip = box(34, 10, 5, (0, 0, 15))
    return body.union(barrel).union(lens).union(clip).translate(center)

def endstop(center):
    pcb = box(20, 10, 1.2)
    sw = box(13, 6, 6, (0, 0, 3.6))
    lever = box(11, 1, 1.2, (1, -4, 6.5))
    return pcb.union(sw).union(lever).translate(center)

# ======================================================================
# 1. FRAME  (baseboard + uprights + top frame)  s5.1
# ======================================================================
BED_TOP = 16.0
add("baseboard_plywood", box(440, 420, 12, (0, 0, -6)), BOUGHT, "wood",
    explode=(0, 0, -60), subsystem="frame")

UP_X, UP_Y, UP_H = 200.0, 185.0, 175.0
for sx, tag in ((-1, "L"), (1, "R")):
    add(f"upright_2020_{tag}", extrusion_2020(UP_H, "z", (sx*UP_X, UP_Y, UP_H/2)),
        BOUGHT, "alu", explode=(sx*30, 40, 0), subsystem="frame")
    # printed baseboard-to-upright gusset (s5.0) + 2 heat-set inserts
    guss = (box(40, 8, 60, (sx*UP_X, UP_Y-24, 30))
            .union(box(40, 56, 8, (sx*UP_X, UP_Y-24, 4))))
    add(f"gusset_{tag}", guss, PLA, "pla", explode=(sx*30, -30, 0), subsystem="frame")
    add(f"insert_gusset_{tag}_1", heatset((sx*UP_X-10, UP_Y-40, 4)), BOUGHT, "brass",
        explode=(sx*30, -30, 40), subsystem="inserts")
    add(f"insert_gusset_{tag}_2", heatset((sx*UP_X+10, UP_Y-40, 4)), BOUGHT, "brass",
        explode=(sx*30, -30, 40), subsystem="inserts")

# top frame: rear cross-beam, two Y rails (cantilever forward), front tie-beam
RZ = UP_H + 10                 # rail centre height (z=185)
add("rear_crossbeam_2020", extrusion_2020(440, "x", (0, UP_Y, RZ)),
    BOUGHT, "alu", explode=(0, 60, 60), subsystem="frame")
RY0, RY1 = -180.0, UP_Y
for sx, tag in ((-1, "L"), (1, "R")):
    add(f"Yrail_2020_{tag}", extrusion_2020(RY1-RY0, "y", (sx*UP_X, (RY0+RY1)/2, RZ)),
        BOUGHT, "alu", explode=(sx*45, 0, 70), subsystem="yaxis")
add("front_tiebeam_2020", extrusion_2020(440, "x", (0, RY0, RZ)),
    BOUGHT, "alu", explode=(0, -60, 70), subsystem="frame")

# ======================================================================
# 2. BACKLIT BED + LIGHTING  s5.3
# ======================================================================
add("led_housing_tray", (box(346, 346, 10, (0, 0, 5))
        .cut(box(330, 330, 8, (0, 0, 6)))), PLA, "pla",
    explode=(0, 0, -25), subsystem="bed")
add("led_strip", box(320, 6, 3, (0, -150, 7)).union(box(320, 6, 3, (0, 150, 7)))
        .union(box(6, 320, 3, (-150, 0, 7))).union(box(6, 320, 3, (150, 0, 7))),
    BOUGHT, "led", explode=(0, 0, -10), subsystem="bed")
add("opal_acrylic_bed", box(330, 330, 6, (0, 0, 13)), BOUGHT, "acrylic",
    explode=(0, 0, 30), subsystem="bed")
# matte surround (3 low walls, not a full enclosure) s5.3
add("matte_surround", (box(360, 8, 70, (0, 190, 35))
        .union(box(8, 380, 70, (-190, 0, 35)))
        .union(box(8, 380, 70, (190, 0, 35)))), PLA, "pla",
    explode=(0, 0, 90), subsystem="bed")

# ======================================================================
# 3. WORKSPACE TRAYS / ZONES  s5.5  (D4)
# ======================================================================
def tray(cx, w, d):
    return (box(w, d, 8, (cx, 0, BED_TOP+4))
            .cut(box(w-8, d-8, 7, (cx, 0, BED_TOP+5))))
add("tray_scatter_zone", tray(-78, 150, 230), PLA, "pla",
    explode=(-40, 0, 60), subsystem="trays")
add("tray_assembly_zone", tray(78, 150, 230), PLA, "pla",
    explode=(40, 0, 60), subsystem="trays")
# PARK pose marker outside the work area (front-left corner)
add("park_marker", (box(26, 26, 3, (-150, -190, BED_TOP+1.5))
        .union(cyl(8, 5, (-150, -190, BED_TOP+4)))), PLA, "pla",
    explode=(-40, -40, 40), subsystem="trays")

# ======================================================================
# 4. Y AXIS  (gantry rides the two Y rails)  s5.1
# ======================================================================
YG = 5.0    # current gantry Y position
# two printed Y-carriage plates wrapping the rails + V-wheels
for sx, tag in ((-1, "L"), (1, "R")):
    plate = box(40, 46, 8, (sx*UP_X, YG, RZ-16))
    add(f"Ycarriage_{tag}", plate, PLA, "pla", explode=(sx*55, 0, 0), subsystem="yaxis")
    for dy in (-15, 15):
        add(f"vwheel_Y_{tag}_{dy}", vwheel((sx*UP_X-9*sx, YG+dy, RZ), axis="x"),
            BOUGHT, "black", explode=(sx*70, 0, 0), subsystem="yaxis")
    add(f"insert_Yc_{tag}", heatset((sx*UP_X, YG+18, RZ-12)), BOUGHT, "brass",
        explode=(sx*55, 30, 0), subsystem="inserts")
# Y motor (NEMA17) at rear-right on the cross-beam + pulley + idler + belt loop
add("nema17_Y", nema17((UP_X, UP_Y+8, RZ-2), shaft="-y"), BOUGHT, "motor",
    explode=(40, 70, 30), subsystem="yaxis")
add("pulley_Y", gt2_pulley((UP_X-12, RY1-6, RZ), axis="z"), BOUGHT, "steel",
    explode=(40, 50, 30), subsystem="yaxis")
add("idler_Y", gt2_pulley((UP_X-12, RY0+6, RZ), axis="z"), BOUGHT, "steel",
    explode=(40, -50, 30), subsystem="yaxis")
add("belt_Y", belt_loop(RY0+6, RY1-6, UP_X-12, RZ, along="y"), BOUGHT, "black",
    explode=(60, 0, 0), subsystem="yaxis")
# Y endstop on right rail (rear)
add("endstop_Y", endstop((UP_X-12, UP_Y-20, RZ+2)), BOUGHT, "pcb",
    explode=(45, 30, 20), subsystem="yaxis")

# ======================================================================
# 5. X AXIS  (X-beam gantry + carriage)  s5.1
# ======================================================================
XBZ = RZ - 16          # X-beam height
add("Xbeam_2020", extrusion_2020(420, "x", (0, YG, XBZ)), BOUGHT, "alu",
    explode=(0, 0, -20), subsystem="xaxis")
XC = -25.0             # current X carriage position
add("Xcarriage_plate", box(56, 44, 8, (XC, YG, XBZ-14)), PLA, "pla",
    explode=(0, -55, -30), subsystem="xaxis")
for dx in (-20, 20):
    add(f"vwheel_X_{dx}", vwheel((XC+dx, YG-10, XBZ), axis="y"),
        BOUGHT, "black", explode=(0, -75, -30), subsystem="xaxis")
add("insert_Xc", heatset((XC, YG, XBZ-10)), BOUGHT, "brass",
    explode=(0, -55, -55), subsystem="inserts")
# X motor at left end of the beam + pulley + idler + belt loop
add("nema17_X", nema17((-208, YG-12, XBZ), shaft="+x"), BOUGHT, "motor",
    explode=(-70, 0, -10), subsystem="xaxis")
add("pulley_X", gt2_pulley((-190, YG-12, XBZ), axis="z"), BOUGHT, "steel",
    explode=(-55, 0, -10), subsystem="xaxis")
add("idler_X", gt2_pulley((192, YG-12, XBZ), axis="z"), BOUGHT, "steel",
    explode=(55, 0, -10), subsystem="xaxis")
add("belt_X", belt_loop(-190, 192, YG-12, XBZ, along="x"), BOUGHT, "black",
    explode=(0, -20, -10), subsystem="xaxis")
add("endstop_X", endstop((-188, YG, XBZ+2)), BOUGHT, "pcb",
    explode=(-55, 0, 20), subsystem="xaxis")

# ======================================================================
# 6. HEAD  Z(servo lift) -> theta(bearing) -> gripper   s5.1 stack order
# ======================================================================
HX, HY = XC, YG
# Z servo-lift: bracket on the carriage + MG996R + printed slide (fail-safe up)
add("z_servo_bracket", box(40, 30, 10, (HX, HY, XBZ-24)), PLA, "pla",
    explode=(0, -40, -60), subsystem="head")
add("mg996r_Z", servo_mg996r((HX+22, HY, XBZ-34), rot=((0, 1, 0), 90)),
    BOUGHT, "motor", explode=(35, -40, -60), subsystem="head")
add("z_slide", box(26, 26, 70, (HX, HY, XBZ-58)), PLA, "pla",
    explode=(0, -40, -85), subsystem="head")
add("z_lever", box(34, 6, 6, (HX+16, HY, XBZ-30)), PLA, "pla",
    explode=(35, -40, -70), subsystem="head")
add("insert_z1", heatset((HX, HY, XBZ-24), "z"), BOUGHT, "brass",
    explode=(0, -40, -45), subsystem="inserts")

# theta: round printed housing + bought bearing + GT2 pulley + 28BYJ via belt
TZ = XBZ - 92
add("theta_housing", (cyl(54, 16, (HX, HY, TZ)).cut(cyl(40, 17, (HX, HY, TZ)))),
    PLA, "pla", explode=(0, -40, -110), subsystem="head")
add("theta_bearing", bearing((HX, HY, TZ), od=40, idd=22, t=14), BOUGHT, "steel",
    explode=(0, -40, -125), subsystem="head")
add("theta_pulley", gt2_pulley((HX, HY, TZ + 11), axis="z"), PLA, "pla",
    explode=(0, -40, -140), subsystem="head")
add("stepper_28byj_theta", stepper_28byj((HX - 38, HY, TZ + 4)), BOUGHT, "motor",
    explode=(-45, -40, -110), subsystem="head")
add("belt_theta", belt_loop(HX - 38, HX, HY, TZ + 11, along="x", r=6.0, t=1.3, height=6),
    BOUGHT, "black", explode=(-20, -40, -125), subsystem="head")

# ----------------------------------------------------------------------
# GRIPPER  (D2 hero subsystem)  s5.2  - compliant horizontal pinch
# Fragment lies FLAT on the bed (12 mm thick); the two fingers descend and
# pinch two opposite flat edges, engaging the upper portion, tips clearing
# the bed.  Pads' inner faces sit at HX +/- J (jaw opening = 2J).
# ----------------------------------------------------------------------
GZ = TZ - 13
gb = box(44, 28, 20, (HX, HY, GZ))
try:
    gb = gb.edges("|Z").fillet(3.0)
except Exception:
    pass
add("gripper_body", gb, PLA, "pla", explode=(0, -40, -160), subsystem="gripper")
add("mg90s_gripper", servo_mg90s((HX, HY, GZ + 21)),
    BOUGHT, "motor", explode=(0, -70, -160), subsystem="gripper")

J = 15.0   # half jaw opening -> pads' inner faces 30 mm apart (open state)
for sx, tag in ((-1, "L"), (1, "R")):
    x_arm = HX + sx * (J + 6)
    shoulder = box(9, 16, 12, (x_arm, HY, GZ - 8))
    arm = box(7, 13, 34, (x_arm, HY, GZ - 22))
    foot = box(12, 13, 8, (HX + sx * (J + 3), HY, GZ - 42))
    finger = shoulder.union(arm).union(foot)
    add(f"finger_{tag}", finger, PLA, "pla",
        explode=(sx * 50, -40, -185), subsystem="gripper")
    # TPU pad: vertical contact face, inner face exactly at HX +/- J,
    # spans z = bed+2 .. bed+16 (engages the upper portion, tip clears bed)
    pad = box(3, 13, 14, (HX + sx * (J + 1.5), HY, GZ - 39))
    add(f"tpu_pad_{tag}", pad, TPU, "tpu",
        explode=(sx * 64, -40, -185), subsystem="gripper")
    add(f"insert_finger_{tag}", heatset((x_arm, HY, GZ - 2), "z"),
        BOUGHT, "brass", explode=(sx * 50, -40, -160), subsystem="inserts")

# ======================================================================
# 7. VISION & LIGHTING RIG  s5.3  (D3) - boom bolts to ONE upright
# ======================================================================
CAM_Z = BED_TOP + 240.0          # ~240 mm working distance
add("camera_riser_2020", extrusion_2020(CAM_Z-RZ+20, "z", (UP_X, UP_Y, (RZ+CAM_Z)/2+10)),
    BOUGHT, "alu", explode=(40, 40, 30), subsystem="vision")
# diagonal printed boom arm from the riser top in to the bed centre
arm = box(300, 24, 12, (UP_X/2, UP_Y/2, CAM_Z))
arm = arm.rotate((UP_X, UP_Y, CAM_Z), (0, 0, 1),
                 math.degrees(math.atan2(-UP_Y, -UP_X)))
add("camera_boom_arm", arm, PLA, "pla", explode=(20, 20, 60), subsystem="vision")
add("camera_1080p_uvc", webcam((0, 0, CAM_Z)), BOUGHT, "black",
    explode=(0, 0, 90), subsystem="vision")
add("insert_boom", heatset((UP_X, UP_Y, CAM_Z-6), "z"), BOUGHT, "brass",
    explode=(40, 40, 80), subsystem="inserts")

# ======================================================================
# 8. ELECTRONICS  (RAMPS enclosure on the baseboard)  s5.4
# ======================================================================
add("ramps_enclosure", (box(120, 80, 40, (150, -150, 20))
        .cut(box(112, 72, 36, (150, -150, 23)))), PLA, "pla",
    explode=(60, -60, 40), subsystem="electronics")
add("mega_ramps_pcb", box(110, 65, 18, (150, -150, 12)), BOUGHT, "pcb",
    explode=(60, -60, 10), subsystem="electronics")

# ======================================================================
# EXPORT
# ======================================================================
def main():
    manifest = []
    asm = cq.Assembly(name="sandhi_robot")
    asm_grip = cq.Assembly(name="sandhi_gripper")
    seen = {}
    for p in PARTS:
        nm = p["name"]
        seen[nm] = seen.get(nm, 0) + 1
        if seen[nm] > 1:
            nm = f"{nm}_{seen[nm]}"
        c = cq.Color(*p["color"], 1.0)
        asm.add(p["solid"], name=nm, color=c)
        if p["subsystem"] in ("head", "gripper"):
            asm_grip.add(p["solid"], name=nm, color=c)
        # per-part STL
        stl_path = STL / f"{nm}.stl"
        try:
            cq.exporters.export(p["solid"], str(stl_path), tolerance=0.03, angularTolerance=0.1)
        except Exception as e:
            print("STL FAIL", nm, e)
        manifest.append({"name": nm, "class": p["klass"], "color": p["color"],
                         "material": p["material"], "explode": p["explode"],
                         "subsystem": p["subsystem"],
                         "stl": f"deliverables/cad_stl/{nm}.stl"})

    asm.save(str(STEP / "sandhi_robot.step"))
    asm_grip.save(str(STEP / "sandhi_gripper.step"))
    (CAD / "parts_manifest.json").write_text(json.dumps(manifest, indent=2))

    # combined assembled STL (concatenate, no boolean)
    meshes = []
    for m in manifest:
        f = ROOT / m["stl"]
        if f.exists():
            meshes.append(trimesh.load(f, force="mesh"))
    if meshes:
        trimesh.util.concatenate(meshes).export(STL / "sandhi_robot_assembled.stl")

    # report
    from collections import Counter
    cls = Counter(m["class"] for m in manifest)
    print(f"parts: {len(manifest)}  |  " + "  ".join(f"{k}={v}" for k, v in cls.items()))
    print("STEP:", (STEP/'sandhi_robot.step').exists(), (STEP/'sandhi_gripper.step').exists())
    print("assembled STL:", (STL/'sandhi_robot_assembled.stl').exists())
    print("bbox of assembly (mm):")
    big = trimesh.load(STL / "sandhi_robot_assembled.stl", force="mesh")
    e = big.bounds
    print(f"  X {e[1][0]-e[0][0]:.0f}  Y {e[1][1]-e[0][1]:.0f}  Z {e[1][2]-e[0][2]:.0f}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

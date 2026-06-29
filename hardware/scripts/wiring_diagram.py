#!/usr/bin/env python3
"""
SANDHI - Wiring diagram  (D7)  [declarative / Graphviz]
=============================================================================
Connectivity is DECLARED, not positioned. The controller is an HTML-table
node with one PORT per header/pin; every wire binds to a port (e.g.
mcu:px -> nema_x), so editing a label or resizing a box can never break an
alignment - Graphviz lays out the blocks and routes the wires.

Wires are coloured per rail and Graphviz routes them orthogonally:
  12 V (red) · 5 V (orange) · GND (black) · signal (blue) · phase (grey) · USB (green)

Renders deliverables/figures/wiring_diagram.{png,svg}. Spec ref §5.4.
Requires: graphviz binary (dot) + python `graphviz`.
"""
from pathlib import Path
from graphviz import Source

OUT = Path(__file__).resolve().parent.parent / "deliverables" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

C12, C5, CG, CSIG, CPH, CUSB = "#d1322c", "#e8820c", "#222222", "#1f6fb2", "#8a8f96", "#2a9d4a"

def cell(port, text, pins=""):
    extra = f'<br/><font color="#666" point-size="9">{pins}</font>' if pins else ""
    return f'<tr><td port="{port}" align="left" bgcolor="#f6f6f9">{text}{extra}</td></tr>'

# --- controller node: one port per header (the key to robustness) ---
MCU = "<\n<table border='0' cellborder='1' cellspacing='0' cellpadding='6'>\n" \
    "<tr><td bgcolor='#2d4a6b'><font color='white'><b>Arduino Mega 2560 + RAMPS 1.4 (clone)</b></font></td></tr>\n" \
    "<tr><td bgcolor='#e9eef7'><font point-size='9'>firmware: AccelStepper · ok/err · 1 s watchdog · soft limits</font></td></tr>\n" \
    + cell("usb", "USB serial 115200") \
    + cell("px",  "A4988 driver — X", "STEP 54 · DIR 55 · EN 38") \
    + cell("py",  "A4988 driver — Y", "STEP 60 · DIR 61 · EN 56") \
    + cell("pth", "ULN2003 — θ (AUX-2)", "IN 40 · 42 · 44 · 66") \
    + cell("pz",  "servo header — Z", "D11") \
    + cell("pg",  "servo header — gripper", "D6") \
    + cell("pe",  "endstop headers", "X-D3 · Y-D14") \
    + cell("pbl", "power MOSFET — backlight", "D9") \
    + cell("vmot","VMOT — X/Y drivers", "12 V") \
    + cell("vin", "logic VIN", "12 V") \
    + cell("d18", "E-stop sense", "D18") \
    + "</table>>"

def box(name, title, sub, fill):
    return f'{name} [shape=box style="rounded,filled" fillcolor="{fill}" ' \
           f'label=<{title}<br/><font point-size="9" color="#555">{sub}</font>>];'

LEGEND = "<\n<table border='1' cellborder='0' cellspacing='3' cellpadding='2'>\n" \
    "<tr><td colspan='2'><b>Wire legend</b></td></tr>\n" \
    f"<tr><td bgcolor='{C12}' width='26'> </td><td align='left'>12 V motor / logic</td></tr>\n" \
    f"<tr><td bgcolor='{C5}'> </td><td align='left'>5 V servo rail</td></tr>\n" \
    f"<tr><td bgcolor='{CG}'> </td><td align='left'>common ground</td></tr>\n" \
    f"<tr><td bgcolor='{CSIG}'> </td><td align='left'>signal (STEP/DIR, PWM, endstop, sense)</td></tr>\n" \
    f"<tr><td bgcolor='{CPH}'> </td><td align='left'>motor phase wires</td></tr>\n" \
    f"<tr><td bgcolor='{CUSB}'> </td><td align='left'>USB serial</td></tr>\n" \
    "</table>>"

dot = f"""digraph sandhi {{
  rankdir=LR; bgcolor="white"; dpi=200;
  graph [splines=polyline, nodesep=0.40, ranksep=1.3, fontname="Helvetica",
         label="SANDHI — Control & Power Wiring (Arduino Mega 2560 + RAMPS 1.4)",
         labelloc=t, fontsize=20];
  node  [fontname="Helvetica", fontsize=11];
  edge  [fontname="Helvetica", fontsize=10, penwidth=2.2, arrowsize=0.7];

  laptop [shape=box style="rounded,filled" fillcolor="#eef4fb"
          label=<<b>Laptop (CPU)</b><br/><font point-size="9" color="#555">Python · vision / solver</font>>];
  mcu [shape=plaintext label={MCU}];
  legend [shape=plaintext label={LEGEND}];

  {box("nema_x","NEMA17 — X","GT2 belt, 300 mm","#fde9d0")}
  {box("nema_y","NEMA17 — Y","GT2 belt, 300 mm","#fde9d0")}
  {box("byj","28BYJ-48 — θ","GT2 → bought bearing","#fde9d0")}
  {box("mg996r","MG996R — Z","servo lift (fail-safe up)","#e7f0e0")}
  {box("mg90s","MG90S — gripper","compliant pinch","#e7f0e0")}
  {box("led","LED strip","opal-acrylic backlight","#fffbcc")}
  {box("es_x","Endstop X","X-min","#e9eef7")}
  {box("es_y","Endstop Y","Y-min","#e9eef7")}

  subgraph cluster_pwr {{
    label="Power"; style="rounded"; color="#bbbbbb"; fontsize=12;
    {box("brick","12 V ~5 A brick","steppers + logic","#fbe6e5")}
    {box("buck","5 V ≥3 A buck","servos + 28BYJ","#fdeccd")}
    {box("estop","Hardware E-STOP (NC)","cuts motor power, serial-independent","#fff0f0")}
    gnd [shape=box style="filled" fillcolor="#222222" fontcolor="white"
         label=<<b>COMMON GROUND</b><br/><font point-size="9" color="#cfcfcf">12 V · 5 V · logic · all device returns</font>>];
  }}

  // --- control / signal (signals exit the EAST side of their port) ---
  laptop -> mcu:usb:w [color="{CUSB}" penwidth=3 label="USB 115200"];
  mcu:px:e  -> nema_x:w [color="{CPH}" label="4-wire"];
  mcu:py:e  -> nema_y:w [color="{CPH}" label="4-wire"];
  mcu:pth:e -> byj:w    [color="{CPH}" label="5-wire"];
  mcu:pz:e  -> mg996r:w [color="{CSIG}"];
  mcu:pg:e  -> mg90s:w  [color="{CSIG}"];
  mcu:pe:e  -> es_x:w   [color="{CSIG}"];
  mcu:pe:e  -> es_y:w   [color="{CSIG}"];
  mcu:pbl:e -> led:w    [color="{CSIG}"];

  // --- power: E-stop sits in the 12 V motor line (independent of serial);
  //     power enters the WEST side of its port ---
  brick:e -> estop:w        [color="{C12}" label="12 V"];
  estop:e -> mcu:vmot:w     [color="{C12}" label="VMOT"];
  brick:e -> mcu:vin:w      [color="{C12}" label="logic VIN"];
  brick   -> buck           [color="{C12}" label="12 V in"];
  estop:e -> mcu:d18:w      [color="{CSIG}" style=dashed label="aux → D18"];
  buck:e  -> mg996r:w       [color="{C5}" label="5 V"];
  buck:e  -> mg90s:w        [color="{C5}"];
  buck:e  -> byj:w          [color="{C5}"];

  // --- common ground: the power-domain tie (device returns follow the rail) ---
  brick -> gnd [arrowhead=none color="{CG}" penwidth=2.6];
  buck  -> gnd [arrowhead=none color="{CG}" penwidth=2.6];
  mcu   -> gnd [arrowhead=none color="{CG}" penwidth=2.6 constraint=false];

  // anchor the legend near the top-left without affecting wiring
  legend -> laptop [style=invis, constraint=false];
  {{rank=same; legend; laptop}}
}}"""

src = Source(dot, filename="wiring_diagram", directory=str(OUT))
for fmt in ("png", "svg", "pdf"):
    src.format = fmt
    src.render(cleanup=True)
print("wrote", OUT / "wiring_diagram.{png,svg,pdf}")

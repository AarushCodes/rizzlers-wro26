#!/usr/bin/env python3
"""
SANDHI - Bill of materials  (D11)
=======================================================
Reproduces the the Sandhi design spec §5.6 table with real, currently-sourced
prices (each line carries a source note). Structure is filament-only;
laptop owned (no GPU). Outputs CSV + markdown + a PNG table figure.
Subtotal ~$182 + 10% contingency + spares  ->  total ≈ $210.

Prices sourced (mid-2025/26) from Amazon / OpenBuilds / STEPPERONLINE /
ELEGOO / 3DJake listings captured during BOM research; budget clone tier
chosen to match the spec's cost-down philosophy.
"""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTB = Path(__file__).resolve().parent.parent / "deliverables" / "bom"
OUTF = Path(__file__).resolve().parent.parent / "deliverables" / "figures"
OUTB.mkdir(parents=True, exist_ok=True); OUTF.mkdir(parents=True, exist_ok=True)

# (item, qty-note, USD, source note)
LINES = [
    ("Arduino Mega 2560 + RAMPS 1.4 (clone) + 2× A4988", "1 kit", 22.00,
     "Clone kit board+5×A4988, Amazon B08JM562FW / Banggood ~$20–25 (use 2 driver sockets)"),
    ("2× NEMA17 (X, Y)", "2", 22.00,
     "SIMAX3D 17HS4401 3-pack $29.99→~$10/ea; STEPPERONLINE B00PNEQI7W ~$11/ea"),
    ("28BYJ-48 + ULN2003 (θ)", "1 set", 4.00,
     "ELEGOO/GeeekPi 5-set ~$12 (B087B5NWY4); STEPPERONLINE $4.05/unit @qty5"),
    ("MG996R (Z) + MG90S (gripper)", "2", 7.00,
     "Generic MG996R ~$3.5 + MG90S ~$3.5 (metal-gear clones)"),
    ("2020 extrusion + plywood baseboard", "set", 18.00,
     "2020 V-slot ~$2.5/100mm (~1.4 m) + 12 mm plywood offcut"),
    ("V-wheels + bearings + θ bearing + GT2 belts/pulleys + coupler", "set", 30.00,
     "Solid V-wheel 6-pack $15.99 (B09CYNKKCS) + GT2 5 m belt+pulley kit ~$10 + 608 θ bearing ~$2 + 5 mm coupler ~$2"),
    ("Fasteners + M3 heat-set brass inserts", "set", 10.00,
     "M3 heat-set 100–120 pc ~$5–9 (3DJake $4.74/50; B0CXXS3LHD $8.99/120) + M3 screw assortment ~$5"),
    ("1080p UVC webcam", "1", 24.00,
     "1080p UVC manual-/fixed-focus module (Logitech C270-class) ~$22–25"),
    ("Translucent opal acrylic bed + white LED strip + diffuser", "set", 15.00,
     "Opal acrylic 200×200×3 mm ~$10 + 5 m white LED strip ~$5"),
    ("Matte surround (foamboard / printed)", "set", 4.00,
     "Foamboard sheet or printed walls ~$4"),
    ("12 V ~5 A brick + 5 V ≥3 A buck + E-stop + wiring", "set", 18.00,
     "12 V 5 A brick ~$10 + LM2596 3 A buck ~$3 + NC mushroom E-stop ~$3 + wiring ~$2"),
    ("Filament (PLA structure + TPU pads + replica fragments)", "~250 g", 8.00,
     "~250 g PLA + ~30 g TPU from a ~$20/kg spool"),
]

SUBTOTAL = round(sum(x[2] for x in LINES), 2)
CONTINGENCY = round(SUBTOTAL * 0.10, 2)
SPARES = 10.00  # 2× GT2 belt (~$6) + 1× spare servo (~$4)
TOTAL = round(SUBTOTAL + CONTINGENCY + SPARES, 2)

def write_csv():
    with open(OUTB / "bom.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Item", "Qty", "USD", "Source / note"])
        for item, qty, usd, src in LINES:
            w.writerow([item, qty, f"{usd:.2f}", src])
        w.writerow([])
        w.writerow(["Subtotal", "", f"{SUBTOTAL:.2f}", "filament-only structure; laptop owned (no GPU)"])
        w.writerow(["Contingency (10%)", "", f"{CONTINGENCY:.2f}", ""])
        w.writerow(["Spares (2× GT2 belt + 1× servo)", "", f"{SPARES:.2f}", ""])
        w.writerow(["TOTAL", "", f"{TOTAL:.2f}", "≈ $210 target"])

def write_md():
    rows = "\n".join(f"| {i} | {q} | {u:.2f} | {s} |" for i, q, u, s in LINES)
    md = f"""# D11 — Bill of Materials (≈ ${TOTAL:.0f})

Spec ref: the Sandhi design spec §5.6. Structure is **filament-only** (PLA/TPU); the laptop is owned and
needs no GPU. Prices are real, currently-sourced budget/clone-tier listings (mid-2025/26); each line
carries its source note. Generator: `scripts/bom.py`.

| Item | Qty | USD | Source / note |
|---|---|---:|---|
{rows}
| **Subtotal** | | **{SUBTOTAL:.2f}** | |
| Contingency (10%) | | {CONTINGENCY:.2f} | |
| Spares (2× GT2 belt + 1× servo) | | {SPARES:.2f} | per §17 robustness rules |
| **TOTAL** | | **{TOTAL:.2f}** | **≈ $210** |

## Notes
- This proves the entrepreneurship cost-structure claim (§1.3, §21): the full robot is **≈ $210**,
  mostly filament, runs on any laptop with no GPU.
- The order of magnitude below industrial multi-arm + 3D-scanner systems is the differentiation story.
- Prices reflect the cost-down clone tier consistent with the project's "any temple can rebuild it"
  thesis; brand-name parts (genuine Arduino, Logitech, OpenBuilds) raise the total modestly but are
  fully compatible drop-ins.
"""
    (OUTB / "BOM.md").write_text(md)

def write_fig():
    esc = lambda s: s.replace("$", r"\$")
    fig, ax = plt.subplots(figsize=(14, 8.2), dpi=200)
    ax.axis("off")
    ax.set_title("SANDHI — Bill of Materials  (filament-only · laptop owned)",
                 fontsize=15, fontweight="bold", pad=14)
    headers = ["Item", "Qty", "USD", "Source / note"]
    data = [[i, q, esc(f"${u:.2f}"), esc(s)] for i, q, u, s in LINES]
    data.append(["Subtotal", "", esc(f"${SUBTOTAL:.2f}"), ""])
    data.append(["Contingency (10%)", "", esc(f"${CONTINGENCY:.2f}"), ""])
    data.append(["Spares (2× GT2 belt + 1× servo)", "", esc(f"${SPARES:.2f}"), "§17 robustness"])
    data.append(["TOTAL", "", esc(f"${TOTAL:.2f}"), "≈ \\$210 target"])
    t = ax.table(cellText=data, colLabels=headers, loc="center",
                 colWidths=[0.40, 0.06, 0.08, 0.46], cellLoc="left")
    t.auto_set_font_size(False); t.set_fontsize(8.0); t.scale(1, 1.5)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if r == 0:
            cell.set_facecolor("#2d4a6b"); cell.set_text_props(color="white", fontweight="bold")
        elif r >= len(data)-3:
            cell.set_facecolor("#eef2f7")
            if r == len(data):  # TOTAL row (1-indexed incl header)
                cell.set_text_props(fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f7f7f9")
    # bold TOTAL row explicitly
    nrow = len(data)
    for c in range(4):
        t[(nrow, c)].set_text_props(fontweight="bold")
        t[(nrow, c)].set_facecolor("#dbe6f0")
    fig.savefig(OUTF / "bom_table.png", bbox_inches="tight", facecolor="white")

write_csv(); write_md(); write_fig()
print(f"Subtotal ${SUBTOTAL:.2f}  + contingency ${CONTINGENCY:.2f} + spares ${SPARES:.2f}  = TOTAL ${TOTAL:.2f}")
print("wrote bom.csv, BOM.md, figures/bom_table.png")

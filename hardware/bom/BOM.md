# D11 — Bill of Materials (≈ $210)

Spec ref: the Sandhi design spec §5.6. Structure is **filament-only** (PLA/TPU); the laptop is owned and
needs no GPU. Prices are real, currently-sourced budget/clone-tier listings (mid-2025/26); each line
carries its source note. Generator: `scripts/bom.py`.

| Item | Qty | USD | Source / note |
|---|---|---:|---|
| Arduino Mega 2560 + RAMPS 1.4 (clone) + 2× A4988 | 1 kit | 22.00 | Clone kit board+5×A4988, Amazon B08JM562FW / Banggood ~$20–25 (use 2 driver sockets) |
| 2× NEMA17 (X, Y) | 2 | 22.00 | SIMAX3D 17HS4401 3-pack $29.99→~$10/ea; STEPPERONLINE B00PNEQI7W ~$11/ea |
| 28BYJ-48 + ULN2003 (θ) | 1 set | 4.00 | ELEGOO/GeeekPi 5-set ~$12 (B087B5NWY4); STEPPERONLINE $4.05/unit @qty5 |
| MG996R (Z) + MG90S (gripper) | 2 | 7.00 | Generic MG996R ~$3.5 + MG90S ~$3.5 (metal-gear clones) |
| 2020 extrusion + plywood baseboard | set | 18.00 | 2020 V-slot ~$2.5/100mm (~1.4 m) + 12 mm plywood offcut |
| V-wheels + bearings + θ bearing + GT2 belts/pulleys + coupler | set | 30.00 | Solid V-wheel 6-pack $15.99 (B09CYNKKCS) + GT2 5 m belt+pulley kit ~$10 + 608 θ bearing ~$2 + 5 mm coupler ~$2 |
| Fasteners + M3 heat-set brass inserts | set | 10.00 | M3 heat-set 100–120 pc ~$5–9 (3DJake $4.74/50; B0CXXS3LHD $8.99/120) + M3 screw assortment ~$5 |
| 1080p UVC webcam | 1 | 24.00 | 1080p UVC manual-/fixed-focus module (Logitech C270-class) ~$22–25 |
| Translucent opal acrylic bed + white LED strip + diffuser | set | 15.00 | Opal acrylic 200×200×3 mm ~$10 + 5 m white LED strip ~$5 |
| Matte surround (foamboard / printed) | set | 4.00 | Foamboard sheet or printed walls ~$4 |
| 12 V ~5 A brick + 5 V ≥3 A buck + E-stop + wiring | set | 18.00 | 12 V 5 A brick ~$10 + LM2596 3 A buck ~$3 + NC mushroom E-stop ~$3 + wiring ~$2 |
| Filament (PLA structure + TPU pads + replica fragments) | ~250 g | 8.00 | ~250 g PLA + ~30 g TPU from a ~$20/kg spool |
| **Subtotal** | | **182.00** | |
| Contingency (10%) | | 18.20 | |
| Spares (2× GT2 belt + 1× servo) | | 10.00 | per §17 robustness rules |
| **TOTAL** | | **210.20** | **≈ $210** |

## Notes
- This proves the entrepreneurship cost-structure claim (§1.3, §21): the full robot is **≈ $210**,
  mostly filament, runs on any laptop with no GPU.
- The order of magnitude below industrial multi-arm + 3D-scanner systems is the differentiation story.
- Prices reflect the cost-down clone tier consistent with the project's "any temple can rebuild it"
  thesis; brand-name parts (genuine Arduino, Logitech, OpenBuilds) raise the total modestly but are
  fully compatible drop-ins.

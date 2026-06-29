# Sandhi

**Robotic reassembly of fractured cultural artifacts, from the shape of the broken edges alone.**

> *Every fracture remembers its join.*

The Rizzlers (Team 1545) · India · WRO 2026 Future Innovators, Senior.

Sandhi reads which broken pieces of an artifact once joined and where each one belongs, working from
photographs of the fragments alone, with no reference image of the intact object and no GPU. It runs
on an ordinary laptop, costs about **$210** in parts, and it is built to ask a human when it is not
sure rather than risk an irreplaceable original. *Sandhi* is the Sanskrit word for the join: the
seam, the place where two things reunite.

This repository is the complete, open software and hardware for Sandhi, released under the GNU GPL v3.

---

## What it does

A single broken edge is ambiguous: many fragments fit it well enough to fool a per-pair score. So
Sandhi does not trust pairs. It reasons about the **whole** assembly and keeps only placements that
several independent pieces corroborate.

The intuition, measured: three fragments that truly meet form a loop of relative poses that composes
back to the identity. A correct triple closes that loop to **0.00 mm**; replacing one piece with a
false match misses by **401 mm and 96.9 degrees**. False matches almost never agree, so a placement
that several pieces independently support is almost certainly correct. Precision comes from agreement,
not from the confidence of any single match.

The pipeline is classical geometry end to end, on a laptop CPU:

```
backlit silhouette -> segmentation -> contour + curvature -> edge classification ->
recall-oriented contact matcher (many candidate joins per edge) ->
consensus assembly solver (cycle-consistency + non-overlap + beam search, leave-a-gap) ->
digital twin + SQLite audit log + robot-in-the-loop simulator
```

## Measured results

On twelve self-generated fracture sets (6 to 8 pieces each: panels, tiles, reliefs, sculpture). The
true layout is known to us for scoring but is never given to the solver. Regenerate everything with
one command (see below); numbers are read from [`results/results.json`](results/results.json).

| Metric | Result |
|---|---|
| Piece detection | 100% |
| Edge-label accuracy (fracture vs original) | 99.6% |
| Candidate recall (by design) | 66% |
| Correct topology, clean silhouettes | 11 / 12 (1 wrong placement, on the sculpture set) |
| Correct topology, camera-realistic blur + noise | 12 / 12 (0 wrong placements) |
| Median seam error | 0.39 mm |
| Segmentation + features (<= 8 pieces) | <= 0.10 s |
| Solve time (<= 8 pieces) | <= 3.0 s |

**Why one seam is not enough (matcher ablation).** Higher per-pair recall without a global solver is
useless; precision has to come from the whole assembly.

| Matcher | Candidate recall | Correct topology | Wrong placements |
|---|---|---|---|
| Naive cross-correlation | 71% | 8 / 12 | 30 |
| Gap-tolerant dynamic programming | 50% | 8 / 12 | 5 |
| **Contact + consensus (ours)** | **66%** | **11 / 12** | **1** |
| Ours, camera-realistic noise | n/a | **12 / 12** | **0** |

The single wrong placement in clean mode is on the sculpture set (`set_02`); it is a principled result
with no per-set tuning, and camera-realistic mode resolves it with zero wrong placements, which shows
the method does not overfit to perfect synthetic geometry. When a piece has no supported placement,
the solver does **not** guess: it leaves a flagged gap and refers the decision to the conservator
(see `results/twin/`).

## Repository layout

```
software/      The Sandhi pipeline (Python, CPU-only): perception, features, matching,
               assembly solver, digital twin, SQLite/audit, motion simulator, tests, config.
hardware/      Arduino firmware, parametric CAD generator, bill of materials (~$210),
               wiring diagram, and print files (STL + STEP) for the gantry.
results/       Measured benchmark outputs and the figures used in the project report,
               plus one example camera input and the robot-in-the-loop simulation frames.
LICENSE        GNU General Public License v3.
```

## Reproduce the results

Python 3.11. The software is CPU-only and uses no machine learning and no GPU.

```bash
cd software
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e .

python -m sandhi.app gen-dataset        # regenerate the 12 deterministic test sets
python -m sandhi.app benchmark          # regenerate the results table + ablation + figures
python -m sandhi.app sim --set set_00   # robot-in-the-loop simulation (pick, place, confirm)
python -m sandhi.app twin --export      # export the digital-twin images
python -m sandhi.app shuffle --set set_00   # anti-scripting: shuffle the inputs and re-solve
python -m pytest                        # unit tests
```

Every stochastic step is seeded from `software/config.toml`, so runs are deterministic and the
benchmark is byte-reproducible. `config.toml` is the single source of truth for every threshold,
weight, and seed.

## Hardware

The gantry is a moving-bridge Cartesian robot over a fixed, backlit bed: two NEMA-17 motors on belts
and V-wheels, a servo Z lever, a 28BYJ-48 turning a compliant printed gripper, and a 1080p webcam on a
printed boom. The controller is an Arduino Mega 2560 with a RAMPS 1.4 board running AccelStepper.

- `hardware/firmware/` compiles for `arduino:avr:mega` (AccelStepper + Servo), implements the serial
  protocol, a one-second watchdog, soft limits, and a hardware E-stop.
- `hardware/scripts/build_cad.py` generates the full assembly (STEP + STL) parametrically with CadQuery.
- `hardware/print_files/` holds slicer-ready STL and STEP files. Every structural part is printed.
- `hardware/bom/` is the complete bill of materials: about **$210**, no GPU, on a laptop the
  institution already owns.

The motion of the gantry is validated in a kinematic simulator that speaks the exact same serial
protocol the Arduino uses, so when the hardware is built, only the serial endpoint changes.

## Scope and honesty

This is the virtual round, and we label every number for what it is. The vision, matching, and solver
metrics are **measured** on synthetic and camera-realistic data. The motion and placement metrics come
from the **kinematic simulator** and are labelled simulated wherever they appear. The gantry is a
costed design validated in simulation; it has not been built in metal yet. In operation the robot only
ever handles faithful **replicas** of the fragments, so the original is never at risk; the conservator
keeps final authority over every placement, and a temple pilot is the next step.

## Stack

Python 3.11, NumPy, SciPy, OpenCV, scikit-image, Shapely, pyserial, SQLite, PySide6, pyqtgraph. Arduino
(AccelStepper, Servo) for firmware, CadQuery for CAD. No machine learning, no PyTorch, no GPU.

## License

GNU General Public License v3.0. See [`LICENSE`](LICENSE). You are free to use, study, share, and
improve this work under the same license. Our hope is that a temple trust or a regional museum can
print the files, build the machine, and use it.

## Team

The Rizzlers, Team 1545, from Gujarat, India: Aarush Khilosia (software, perception, solver,
benchmark) and Shiv Mandlik (machine, firmware, research, business). WRO 2026 Future Innovators,
Senior, theme *Robots Meet Culture*.

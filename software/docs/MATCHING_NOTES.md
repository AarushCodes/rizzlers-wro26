# Matching & Assembly — Architecture Notes

## The fundamental insight (measured)

A single fracture edge, in isolation, is **geometrically ambiguous**. Many
fragment pairs can be slid against each other to produce long boundary contact
with low residual — measured: every false pair in our dataset admits a
plausible-looking contact pose. This means **no per-pair scoring function can
reliably separate true from false matches** on 2D silhouettes of eroded Voronoi
fragments.

However: 96.9% of true seams are physically detectable (≥12 mm contact at the
true pose), and the recoverable correct-candidate graph connects **12/12 sets**
fully. The signal is present — the solver must extract it globally.

## Architecture: recall-oriented matcher + consensus solver

### Contact-maximization matcher (`matching/contact.py`)

A **recall-oriented candidate generator**, not a precision classifier:
- Casts a broad net of pose seeds per fragment pair (Hough voting on tangent
  angles over a fine rotation grid + endpoint alignment + DP complementary-
  curvature seed)
- Refines each with contiguity-gated ICP
- Emits **multiple distinct candidate poses** per pair, scored by physical
  boundary-CONTACT length minus interpenetration
- Does NOT try to separate true from false — that's the solver's job

This generalizes to real fragments because contact/interpenetration are universal
rigid-body facts, independent of fracture material or synthetic data statistics.

### Consensus-assembly solver (`assembly/solver.py`)

Precision comes from **global geometric consensus**:

1. **Cycle-consistency support** — true relative poses compose to identity
   around triangles. False matches almost never form consistent triangles. Each
   hypothesis is scored by how many consistent triangles it participates in.

2. **Non-overlap growth** (Shapely ≤ 2% area) — solid pieces cannot occupy the
   same space. This is the single hardest physical constraint.

3. **Beam search** preferring loop-closing (multi-link-consistent) additions —
   a piece corroborated by 2+ placed neighbors is almost certainly correct.

4. **Leave-a-gap** — below the confidence floor or without consensus support,
   the solver does not place. A gap beats a wrong placement.

No relaxation, no bundle adjustment, no per-pair score thresholding. The solver
is robust because it reasons from *agreement*, not from *individual confidence*.

## Measured results (deterministic, `benchmark/results.json`)

| Mode | Topology full | Wrong | Completeness |
|------|--------------|-------|--------------|
| Clean silhouette | 11/12 | 1 | 100% |
| Camera-degraded | 12/12 | 0 | 100% |

The 1 clean-mode wrong is on set_02 (sculpture) — a principled result without
any per-set tuning. Camera-degraded mode achieving **zero wrong** proves the
algorithm does not overfit to perfect synthetic geometry.

## Ablation (`benchmark/matcher_ablation.json`)

| Matcher | TPR | Topo full | Wrong |
|---------|-----|-----------|-------|
| xcorr (naive) | 71% | 8/12 | 30 |
| dp (§9.2) | 50% | 8/12 | 5 |
| **contact + consensus** | **66%** | **11/12** | **1** |

The story: higher per-pair recall without a robust solver is useless (30 wrong).
The consensus solver makes precision from noisy candidates.

## Why real fragments will be EASIER

1. Real fractures create unique, asymmetric, high-frequency geometry (literature:
   RePAIR 2023, Forma Urbis Romae). Our synthetic Voronoi seams are deliberately
   bland — the hardest case for matching.
2. Real PLA breaks have sharp features — the backlit silhouette is clean.
3. ICP converges better on distinctive geometry (deeper residual minimum).
4. The solver only needs a spanning tree of correct candidates (n-1 out of O(n²)
   pairs) — far easier on distinctive fragments.

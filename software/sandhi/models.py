"""Domain models shared across perception → features → matching → assembly.

Coordinates are millimetres in each fragment's *local* (observed) frame unless
noted. The solver assigns each fragment a global :class:`Transform2D`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from shapely.geometry import Polygon

from sandhi.geometry import Transform2D


@dataclass
class EdgeSegment:
    """A labelled boundary segment of one fragment's contour."""

    frag_id: int
    edge_id: int                      # unique within the fragment
    points: np.ndarray                # (M,2) mm, ordered along the contour (local frame)
    label: str                        # "fracture" | "original"
    curvature: np.ndarray             # (M,) curvature [1/mm] at σ=1 (matching scale)
    length_mm: float
    idx_span: tuple[int, int]         # [start, end) index range in the parent contour
    curvature2: np.ndarray = None     # (M,) curvature [1/mm] at σ=2 (DP cost second scale)

    @property
    def key(self) -> str:
        return f"f{self.frag_id}_e{self.edge_id}"

    @property
    def is_fracture(self) -> bool:
        return self.label == "fracture"


@dataclass
class Fragment:
    """One detected fragment: resampled closed contour + labelled edges."""

    frag_id: int
    contour: np.ndarray               # (N,2) mm, closed polygon vertices (local frame)
    area_mm2: float
    centroid: np.ndarray              # (2,) mm
    edges: list[EdgeSegment] = field(default_factory=list)
    # Ground-truth bookkeeping (datagen only; never seen by the solver):
    gt_transform: Optional[Transform2D] = None   # local→assembled true transform
    set_id: str = ""
    _polygon: Optional[Polygon] = None

    @property
    def polygon(self) -> Polygon:
        if self._polygon is None:
            self._polygon = Polygon(self.contour)
        return self._polygon

    @property
    def fracture_edges(self) -> list[EdgeSegment]:
        return [e for e in self.edges if e.is_fracture]

    def transformed_contour(self, T: Transform2D) -> np.ndarray:
        return T.apply(self.contour)


@dataclass
class MatchCandidate:
    """A candidate pairing of two fracture edges with a relative transform.

    ``transform`` (T_ba) maps fragment B's local points into fragment A's local
    frame so the two edges coincide. If A sits at global TA, then B's global
    transform is ``TA.compose(T_ba)``.
    """

    frag_a: int
    frag_b: int
    edge_a: int
    edge_b: int
    transform: Transform2D
    residual_mm: float
    overlap_frac: float
    score: float                      # lower = better (residual − bonus)
    confidence: float                 # [0,1], higher = better
    inlier_ratio: float = 0.0
    contact_mm: float = 0.0           # boundary-contact length under transform (physical fit)

    @property
    def pair_key(self) -> tuple[int, int]:
        return tuple(sorted((self.frag_a, self.frag_b)))  # type: ignore[return-value]


@dataclass
class Placement:
    """A fragment's global pose in the assembly, with provenance."""

    frag_id: int
    transform: Transform2D
    confidence: float
    order: int                        # placement order (seed-outward)
    placed: bool = True               # False => left as a flagged gap
    touches: list[int] = field(default_factory=list)


@dataclass
class SeamFlag:
    """A flag surfaced to the human on the twin."""

    kind: str                         # "gap" | "ambiguous"
    frag_ids: tuple[int, int]
    confidence: float
    detail: str = ""
    alternatives: list[Transform2D] = field(default_factory=list)


@dataclass
class AssemblyResult:
    """Full solver output for one set."""

    set_id: str
    placements: dict[int, Placement]              # frag_id -> Placement
    seam_confidence: dict[tuple[int, int], float] # placed adjacent pair -> confidence
    gaps: list[SeamFlag] = field(default_factory=list)
    ambiguities: list[SeamFlag] = field(default_factory=list)
    placement_order: list[int] = field(default_factory=list)
    solve_time_s: float = 0.0
    n_pieces: int = 0

    @property
    def adjacency(self) -> set[tuple[int, int]]:
        return set(self.seam_confidence.keys())

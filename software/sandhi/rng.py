"""Deterministic seeded-RNG utility (the Sandhi design spec §15, §18).

Every stochastic step in the codebase draws its randomness from here so the
benchmark table is byte-reproducible. We use ``numpy.random.SeedSequence`` to
spawn statistically-independent streams from a single master seed plus a named
stream and an integer index (e.g. per-set, per-pair).

Usage::

    from sandhi.rng import rng_for
    g = rng_for("dataset", set_index)      # numpy Generator
    g.random(), g.integers(...), ...
"""

from __future__ import annotations

import hashlib
from typing import Iterable

import numpy as np

from sandhi.config import CFG

# Named streams declared in config [seeds]. Each name maps to a fixed offset so
# two different streams never collide even at the same index.
_STREAM_BASE = {
    "master": int(CFG.seeds.master),
    "dataset": int(CFG.seeds.dataset),
    "ransac": int(CFG.seeds.ransac),
    "sim": int(CFG.seeds.sim),
}


def _stream_key(stream: str) -> int:
    """Stable integer key for a stream name (config value or hashed fallback)."""
    if stream in _STREAM_BASE:
        return _STREAM_BASE[stream]
    # Deterministic hash for ad-hoc stream names not in config.
    h = hashlib.sha256(stream.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


def seed_sequence(stream: str, *indices: int) -> np.random.SeedSequence:
    """Build a reproducible SeedSequence from master + stream + indices."""
    master = int(CFG.seeds.master)
    entropy: list[int] = [master, _stream_key(stream), *[int(i) for i in indices]]
    return np.random.SeedSequence(entropy)


def rng_for(stream: str, *indices: int) -> np.random.Generator:
    """Return an independent numpy Generator for (stream, *indices)."""
    return np.random.default_rng(seed_sequence(stream, *indices))


def python_seed(stream: str, *indices: int) -> int:
    """A 64-bit int seed for libraries that want a plain int (e.g. cv2 RANSAC)."""
    ss = seed_sequence(stream, *indices)
    return int(ss.generate_state(1, dtype=np.uint64)[0])


def spawn(stream: str, indices: Iterable[int], n: int) -> list[np.random.Generator]:
    """Spawn ``n`` child generators (for parallel-safe sub-streams)."""
    ss = seed_sequence(stream, *list(indices))
    return [np.random.default_rng(child) for child in ss.spawn(n)]

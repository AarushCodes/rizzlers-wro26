"""Single-config-file loader (the Sandhi design spec §15).

Every threshold/weight/seed lives in ``config.toml`` at the repo root. This
module loads it once and exposes it as nested attribute-accessible namespaces,
so callers write ``CFG.matching.top_k`` rather than passing magic numbers around.

There is exactly one source of truth. Tests assert this.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Any


def _repo_root() -> Path:
    """Locate the repo root (the directory containing config.toml)."""
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "config.toml").is_file():
            return parent
    raise FileNotFoundError("config.toml not found above " + str(here))


ROOT = _repo_root()
CONFIG_PATH = ROOT / "config.toml"


def _to_namespace(obj: Any) -> Any:
    """Recursively convert dicts to attribute-accessible namespaces."""
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_namespace(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_namespace(v) for v in obj]
    return obj


def load_config(path: Path | None = None) -> SimpleNamespace:
    """Load config.toml into a nested namespace. Pure; no side effects."""
    p = path or CONFIG_PATH
    with open(p, "rb") as fh:
        raw = tomllib.load(fh)
    cfg = _to_namespace(raw)
    cfg._raw = raw  # keep the plain dict for serialisation / hashing
    cfg._path = str(p)
    return cfg


def path_in_root(rel: str) -> Path:
    """Resolve a config-relative path against the repo root."""
    return (ROOT / rel).resolve()


# Module-level singleton — import this everywhere.
CFG = load_config()

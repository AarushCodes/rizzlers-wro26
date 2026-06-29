"""D1 gate — smoke test: every locked dependency and every package imports.

Run: ``.venv/bin/python -m pytest tests/test_smoke.py``
"""

from __future__ import annotations

import importlib

import pytest

LOCKED_THIRD_PARTY = [
    "numpy",
    "scipy",
    "cv2",            # opencv-python-headless
    "skimage",        # scikit-image
    "shapely",
    "serial",         # pyserial
    "sqlite3",        # stdlib
    "tomllib",        # stdlib (config)
    "PySide6",
    "pyqtgraph",
]

SANDHI_MODULES = [
    "sandhi",
    "sandhi.config",
    "sandhi.rng",
    "sandhi.geometry",
    "sandhi.models",
    "sandhi.perception",
    "sandhi.features",
    "sandhi.matching",
    "sandhi.assembly",
    "sandhi.motion",
    "sandhi.twin",
    "sandhi.db",
    "sandhi.datagen",
]


@pytest.mark.parametrize("mod", LOCKED_THIRD_PARTY)
def test_locked_dependency_imports(mod):
    importlib.import_module(mod)


@pytest.mark.parametrize("mod", SANDHI_MODULES)
def test_sandhi_package_imports(mod):
    importlib.import_module(mod)


def test_single_config_loads_with_expected_sections():
    from sandhi.config import CFG

    for section in ("seeds", "scale", "dataset", "segmentation", "features",
                    "matching", "solver", "motion", "twin", "paths"):
        assert hasattr(CFG, section), f"config missing [{section}]"
    assert abs(CFG.scale.mm_per_px - 0.16) < 1e-9
    assert CFG.matching.top_k == 5
    assert abs(CFG.solver.tau_confidence_floor - 0.55) < 1e-9


def test_rng_is_deterministic_and_independent():
    from sandhi.rng import rng_for

    a1 = rng_for("dataset", 3).random(5)
    a2 = rng_for("dataset", 3).random(5)
    b = rng_for("dataset", 4).random(5)
    import numpy as np

    assert np.allclose(a1, a2)            # same (stream, index) -> identical
    assert not np.allclose(a1, b)         # different index -> independent

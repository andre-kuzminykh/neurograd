"""Benchmarks for Neuronium on public datasets from the literature.

Each benchmark is a module, run from the repository root, uninstalled: ``python -m benchmarks.<name> --help``.
Datasets are downloaded into ``benchmarks/.cache`` (never committed); results are written to
``benchmarks/results``. See README.md for what each benchmark measures, the baselines, and what a number here
does and does not show.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# The benchmarks run from a checkout, like the suite: an installed neuronium is used when there is one. Run from the
# repository root, the framework's *folder* ``neuronium/`` would otherwise be found as an empty namespace package.
for _name in ("neuronium", "pygmalion"):  # Pygmalion for the memory benchmarks (locomo)
    _spec = importlib.util.find_spec(_name)
    if _spec is None or _spec.origin is None:  # pragma: no cover - depends on the environment
        sys.path.insert(0, str(ROOT.parent / _name / "src"))

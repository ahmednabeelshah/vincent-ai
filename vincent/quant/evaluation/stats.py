"""Statistics reused from the existing stack: Wilson/bootstrap (``vincent.improve.stats`` via ``vincent.evalsuite.stats``)
and the exact McNemar test + paired journal comparison of ``scripts/compare_before_after.py``."""
from __future__ import annotations

import functools
import importlib.util
from pathlib import Path

from ...evalsuite.stats import accuracy_block, bootstrap_mean, calibration, paired_bootstrap, wilson  # noqa: F401

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "compare_before_after.py"


@functools.lru_cache(maxsize=1)
def compare_module():
    spec = importlib.util.spec_from_file_location("vincent_compare_before_after", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def mcnemar_exact(gained: int, lost: int) -> float:
    """Exact two-sided McNemar p on discordant pairs (binomial, p=1/2)."""
    return compare_module().mcnemar_exact(int(gained), int(lost))

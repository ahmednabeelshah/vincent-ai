"""Significance testing for seed-replicated comparisons.

Two complementary tests (a difference is called significant only if BOTH agree):
  * Welch t-test on per-seed means (accounts for seed-to-seed variance; low power at n=3).
  * Paired bootstrap over (seed, test item) units (`vincent.evalab.runner.paired_bootstrap`): arms share seed, init
    and data, so items are paired; captures item-sampling noise but not run-to-run variance.
"""
from __future__ import annotations

import math
import statistics
from typing import Dict, List, Sequence

from scipy import stats as _st

from vincent.evalab.runner import paired_bootstrap


def mean_std(xs: Sequence[float]) -> Dict[str, float]:
    xs = list(xs)
    return {"mean": statistics.fmean(xs), "std": statistics.stdev(xs) if len(xs) > 1 else 0.0, "n": len(xs)}


def welch(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sided Welch p-value (1.0 when both samples are constant and equal)."""
    if statistics.pstdev(a) == 0 and statistics.pstdev(b) == 0:
        return 1.0 if statistics.fmean(a) == statistics.fmean(b) else 0.0
    p = float(_st.ttest_ind(list(a), list(b), equal_var=False).pvalue)
    return 1.0 if math.isnan(p) else p


def compare(cand_items: Sequence[Sequence[float]], base_items: Sequence[Sequence[float]], iters: int = 2000) -> Dict[str, object]:
    """cand_items[s][i] / base_items[s][i]: per-item score for seed s. Returns deltas, p-values and a verdict."""
    ca = [statistics.fmean(x) for x in cand_items]
    ba = [statistics.fmean(x) for x in base_items]
    flat_c = [v for x in cand_items for v in x]
    flat_b = [v for x in base_items for v in x]
    bs = paired_bootstrap(flat_c, flat_b, iters=iters, seed=0)
    p = welch(ca, ba)
    sig = p < 0.05 and (bs["lo"] > 0 or bs["hi"] < 0)
    verdict = ("better" if bs["delta"] > 0 else "worse") if sig else "not significant"
    return {"cand": mean_std(ca), "base": mean_std(ba), "delta": statistics.fmean(ca) - statistics.fmean(ba),
            "welch_p": round(p, 4), "boot_ci": [round(bs["lo"], 4), round(bs["hi"], 4)], "verdict": verdict}


def summarize(per_seed: List[float]) -> str:
    m = mean_std(per_seed)
    return f"{m['mean']:.3f}±{m['std']:.3f}"

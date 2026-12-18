"""Paired inference clustered by held-out question, not by repeated training seed.

Synthetic/public research only. Questions are the sampling units when the same
held-out items are evaluated across several model-init seeds. Seed repeats are
not independent new held-out examples. Conservative sign-flip and bootstrap
are deterministic for auditability; no promotion decision is made here.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from itertools import product
import random
from typing import Sequence


@dataclass(frozen=True)
class ClusteredPairedResult:
    question_clusters: int
    paired_seeds: int
    mean_delta: float
    ci95_low: float
    ci95_high: float
    two_sided_signflip_p: float
    resamples: int
    sampling_unit: str = "independent_heldout_question"

    def to_dict(self) -> dict:
        return asdict(self)


def paired_question_cluster_inference(
    control_by_seed: Sequence[Sequence[bool]],
    candidate_by_seed: Sequence[Sequence[bool]],
    *,
    resamples: int = 4096,
    rng_seed: int = 492871,
) -> ClusteredPairedResult:
    """Resample entire question clusters, retaining paired seed outcomes.

    Sign-flips operate on per-question mean difference, not individual
    seed-item observations. With <= 14 nonzero question deltas the test is
    exact; beyond that it is a deterministic Monte-Carlo test with +1 p
    correction. Percentile bootstrap does not assert distribution-free
    population coverage or independent panels across seeds.
    """
    a = [list(map(bool, row)) for row in control_by_seed]
    b = [list(map(bool, row)) for row in candidate_by_seed]
    if not a or len(a) != len(b):
        raise ValueError("Matched nonempty seed rows required")
    n = len(a[0])
    if not n or any(len(x) != n for x in a + b):
        raise ValueError("Matched nonempty question ordering required")
    if resamples < 1000 or resamples > 100_000:
        raise ValueError("Resampling budget must be bounded [1000, 100000]")
    s = len(a)
    deltas = [
        sum(int(b[k][j]) - int(a[k][j]) for k in range(s)) / s
        for j in range(n)
    ]
    observed = sum(deltas) / n
    rng = random.Random(rng_seed)
    boot = []
    for _ in range(resamples):
        boot.append(sum(deltas[rng.randrange(n)] for _ in range(n)) / n)
    boot.sort()
    lo = boot[int(0.025 * (len(boot) - 1))]
    hi = boot[int(0.975 * (len(boot) - 1))]
    nonzero = [x for x in deltas if x]
    if not nonzero:
        p = 1.0
    elif len(nonzero) <= 14:
        tests = 2 ** len(nonzero)
        extreme = sum(
            abs(sum(x * sign for x, sign in zip(nonzero, signs))) >=
            abs(sum(nonzero)) - 1e-12
            for signs in product((-1, 1), repeat=len(nonzero))
        )
        p = extreme / tests
    else:
        extreme = sum(
            abs(sum(x * (1 if rng.getrandbits(1) else -1) for x in nonzero))
            >= abs(sum(nonzero)) - 1e-12
            for _ in range(resamples)
        )
        p = (extreme + 1) / (resamples + 1)
    return ClusteredPairedResult(
        question_clusters=n, paired_seeds=s,
        mean_delta=round(observed, 7),
        ci95_low=round(lo, 7), ci95_high=round(hi, 7),
        two_sided_signflip_p=round(float(p), 8),
        resamples=resamples,
    )

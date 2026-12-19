"""Measured diagnostics of foundational learning weaknesses that do not need training."""
from __future__ import annotations

import random
from collections import Counter
from typing import Any, Dict


def tokenization_report(tok, samples: int = 4000, seed: int = 0) -> Dict[str, Any]:
    """How consistently does the native BPE expose decimal place value?"""
    rng = random.Random(seed)
    report: Dict[str, Any] = {}
    for n in (2, 3, 4, 5, 6):
        multi, patterns, per_digit_ctx = 0, Counter(), {}
        for _ in range(samples):
            v = rng.randrange(10 ** (n - 1), 10 ** n)
            ids = tok.encode(str(v))
            sizes = tuple(len(tok.decode([i])) for i in ids)
            patterns[sizes] += 1
            multi += any(s > 1 for s in sizes)
            # the last digit's token context: is it a standalone ones digit?
            per_digit_ctx.setdefault(sizes[-1], 0)
            per_digit_ctx[sizes[-1]] += 1
        report[str(n)] = {"share_with_multi_digit_token": multi / samples, "distinct_chunkings": len(patterns),
                          "top_chunkings": [[list(k), v / samples] for k, v in patterns.most_common(3)],
                          "share_ones_digit_in_multi_digit_token": 1 - per_digit_ctx.get(1, 0) / samples}
    # Alignment of a+b: identical place values land in different tokens depending on the numbers.
    misaligned = 0
    for _ in range(samples):
        a, b = rng.randrange(1000, 10000), rng.randrange(1000, 10000)
        ta = tuple(len(tok.decode([i])) for i in tok.encode(str(a)))
        tb = tuple(len(tok.decode([i])) for i in tok.encode(str(b)))
        misaligned += ta != tb
    report["pair_chunking_mismatch_4digit"] = misaligned / samples
    return report


def capacity_report(receipts: Dict[str, Any]) -> Dict[str, Any]:
    """Arithmetic on the published actual-run facts (no new measurement of the private model)."""
    total, adapter, updates = receipts["total_params"], receipts["trainable_coefficients"], receipts["updates"]
    return {"trainable_fraction": adapter / total, "updates": updates,
            "coefficient_updates": adapter * updates,
            "note": "residual adapter on a frozen model; shared 3-layer d=128 core was frozen as well"}

"""Fail-closed research curriculum primitives; no external-data admission.

Use a separate pre-registered generated-answer evaluator. Training may consume
only verified training traces; the held-out and retention panels are sealed.
"""
from dataclasses import dataclass
import math
import re
from experiments.v9b_engine.workload import digest


@dataclass(frozen=True)
class Record:
    family: str
    problem_id: str
    semantic_id: str
    complexity: int
    answer: str
    trace_verified: bool
    split: str


def validate_records(rows):
    """Require semantic and exact IDs disjoint across splits, not just text."""
    seen, semantic = {}, {}
    for r in rows:
        if (r.split not in {"train", "calibration", "heldout", "retention"} or
                not isinstance(r.complexity, int) or r.complexity < 1 or
                not all(re.fullmatch("[a-f0-9]{64}", x) for x in (r.problem_id, r.semantic_id))
                or not r.family or not r.answer or type(r.trace_verified) is not bool):
            raise ValueError("record contract")
        if r.problem_id in seen:
            raise ValueError("duplicate problem")
        seen[r.problem_id] = r.split
        if r.semantic_id in semantic and semantic[r.semantic_id] != r.split:
            raise ValueError("semantic leakage across splits")
        semantic[r.semantic_id] = r.split
    return digest([vars(r) for r in rows])


def stage(rows, level, *, trace):
    """Train-only deterministic stage; includes earlier primitives for replay."""
    validate_records(rows)
    if type(level) is not int or level < 1:
        raise ValueError("complexity")
    selected = [r for r in rows if r.split == "train" and r.complexity <= level]
    if not selected or (trace and any(not r.trace_verified for r in selected)):
        raise ValueError("missing verified training traces")
    return tuple(selected)


def progress(calibration_correct, counts, *, min_per_family=25, target=1.0):
    """Calibration-only gating. Never tune to held-out or retention results."""
    if (not counts or set(counts) != set(calibration_correct) or
            not (0 < target <= 1) or type(min_per_family) is not int or min_per_family < 1):
        raise ValueError("gate")
    for k, n in counts.items():
        c = calibration_correct[k]
        if type(c) is not int or type(n) is not int or not 0 <= c <= n:
            raise ValueError("count")
    return all(n >= min_per_family and calibration_correct[k] / n >= target
               for k, n in counts.items())


def expansion_gate(*, capacity_evidence, retained, parent_correct, candidate_correct,
                   matched_budget, resource_admitted):
    """Admission recommendation only; never expands or promotes automatically."""
    if set(retained) != set(parent_correct) or set(candidate_correct) != set(parent_correct):
        raise ValueError("independent paired panel must match")
    if any(type(v) is not bool for d in (retained, parent_correct, candidate_correct)
           for v in d.values()):
        raise ValueError("boolean per-item results")
    return (capacity_evidence is True and matched_budget is True and resource_admitted is True
            and bool(parent_correct) and all(retained.values())
            and all(not old or candidate_correct[k] for k, old in parent_correct.items())
            and sum(candidate_correct.values()) > sum(parent_correct.values()))

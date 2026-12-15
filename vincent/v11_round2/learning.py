"""Curriculum, calibration, evaluation, and held-out selection for native runs."""

from collections import Counter
from dataclasses import dataclass, field
from itertools import product
import math
from statistics import mean
import time

import torch

from vincent.v11_research.eval_suite import holm_bonferroni_adjust, paired_bootstrap_diff_ci, wilson_ci
from .benchmark import DOMAINS, digest, verify
from .neural import prompt_difficulty


def rng_for(device, *identity):
    return torch.Generator(device=device).manual_seed(int(digest(identity)[:15], 16))


@dataclass
class Curriculum:
    """The archive's competence EMA and weak-domain sampling on public inputs."""

    tier: int = 1
    tier_hits: dict = field(default_factory=dict)
    tier_ema: dict = field(default_factory=dict)
    domain_ema: dict = field(default_factory=dict)

    def choose(self, rows, rng):
        eligible = [row for row in rows if prompt_difficulty(row.prompt) <= self.tier]
        if not eligible:
            self.tier = min(prompt_difficulty(row.prompt) for row in rows)
            eligible = [row for row in rows if prompt_difficulty(row.prompt) <= self.tier]
        weights = [.35 + 2.4 * (1.0 - self.domain_ema.get(row.domain, .25)) ** 1.5 for row in eligible]
        return rng.choices(eligible, weights=weights, k=1)[0]

    def record(self, row, success_rate):
        k = str(prompt_difficulty(row.prompt))
        self.tier_hits[k] = self.tier_hits.get(k, 0) + 1
        self.tier_ema[k] = .65 * self.tier_ema.get(k, .25) + .35 * success_rate
        self.domain_ema[row.domain] = .65 * self.domain_ema.get(row.domain, .25) + .35 * success_rate
        current = str(self.tier)
        if self.tier < 4 and self.tier_hits.get(current, 0) >= 6 and self.tier_ema[current] >= .68:
            self.tier += 1


@dataclass(frozen=True)
class Confidence:
    edges: tuple = (.25, .50, .65, .80, 1.01)
    buckets: tuple = ()

    @staticmethod
    def fit(greedy_results):
        default = Confidence()
        bins = [[0, 0] for _ in default.edges]
        for result in greedy_results:
            index = default.index(result["confidence"])
            bins[index][0] += int(result["passed"])
            bins[index][1] += 1
        return Confidence(buckets=tuple(tuple(pair) for pair in bins))

    def index(self, confidence):
        if not 0 <= confidence <= 1:
            raise ValueError("invalid sequence confidence")
        return next(i for i, edge in enumerate(self.edges) if confidence < edge)

    def bound(self, confidence):
        if not self.buckets:
            return 0.0
        correct, n = self.buckets[self.index(confidence)]
        return wilson_ci(correct, n)["ci_low"] if n >= 8 else 0.0


def reason(policy, prompt, meter, rng, calibration, *, trusted_check=None, mode="adaptive", max_rollouts=6):
    """Bounded sampling for a public prompt and optional trusted verifier.

    Without a verifier, a calibrated greedy result can be accepted. Repeated
    agreement on a new candidate never inherits the greedy calibration.
    """
    if mode not in ("adaptive", "fixed") or type(max_rollouts) is not int or not 1 <= max_rollouts <= 6:
        raise ValueError("invalid adaptive reasoning bounds")
    first = policy.generate(prompt, meter, rng, greedy=True)
    if trusted_check is None:
        accepted = first.complete and calibration.bound(first.confidence) >= .75
        return {"answer": first.text if accepted else None, "rollouts": 1, "verified": False}
    tier = prompt_difficulty(prompt)
    cap = max_rollouts if mode == "fixed" else min(max_rollouts, (2, 3, 4, 6)[tier-1])
    if mode == "adaptive" and calibration.bound(first.confidence) < .5:
        cap = min(max_rollouts, cap + 1)
    candidates = Counter()
    rejected = set()
    for index in range(cap):
        out = first if index == 0 else policy.generate(prompt, meter, rng)
        if out.complete:
            candidates[out.text.strip()] += 1
        if mode == "adaptive" and (index == 0 or candidates[out.text.strip()] >= 2):
            if out.complete and out.text.strip() not in rejected:
                meter.verifications += 1
                if trusted_check(out.text):
                    return {"answer": out.text, "rollouts": index + 1, "verified": True}
                rejected.add(out.text.strip())
    for text, _ in candidates.most_common():
        if text not in rejected:
            meter.verifications += 1
            if trusted_check(text):
                return {"answer": text, "rollouts": cap, "verified": True}
    return {"answer": None, "rollouts": cap, "verified": False}


@torch.no_grad()
def measure(policy, task, meter, seed, calibration=None, *, modes=(), include_nll=False):
    started = time.monotonic()
    before = meter.counters()
    first = policy.generate(task.prompt, meter, rng_for(policy.device, seed, task.task_id), greedy=True)
    row = {"id": task.task_id, "domain": task.domain, "confidence": first.confidence,
           "passed": policy.reward(task, first, meter), "complete": first.complete}
    row["greedy_cost"] = _cost(meter, before, started)
    if include_nll:
        prefix = policy.prefix(task.prompt)
        tokens = policy._tokens(task.prompt, task.gold)
        ids = prefix + tokens[:-1]
        meter.charge(len(ids))
        log_probs = policy.student(policy._ids(ids))["logits"][0, len(prefix) - 1:].float().log_softmax(-1)
        nll = -log_probs.gather(-1, policy._ids(tokens).T).mean()
        row["nll"] = float(nll)
        if not math.isfinite(row["nll"]):
            raise FloatingPointError("nonfinite evaluation NLL")
    for mode in modes:
        started = time.monotonic()
        before = meter.counters()
        result = reason(
            policy, task.prompt, meter, rng_for(policy.device, seed, task.task_id, "reason"),
            calibration, trusted_check=lambda text: verify(task, text), mode=mode,
        )
        row[mode] = {"passed": result["verified"], "abstained": result["answer"] is None,
                     "rollouts": result["rollouts"], **_cost(meter, before, started)}
    return row


def _cost(meter, before, started):
    return {**{k: v - before[k] for k, v in meter.counters().items()},
            "seconds": time.monotonic() - started}


def task_metrics(rows):
    per_domain = {}
    for domain in DOMAINS:
        subset = [row for row in rows if row["domain"] == domain]
        correct = sum(row["passed"] for row in subset)
        per_domain[domain] = {"correct": correct, "n": len(subset),
                              "accuracy": correct / len(subset) if subset else None}
    correct = sum(row["passed"] for row in rows)
    return {"correct": correct, "n": len(rows), "wilson_descriptive": wilson_ci(correct, len(rows)),
            "domains": per_domain, "mean_nll": mean(row["nll"] for row in rows) if rows and "nll" in rows[0] else None}


def retention_gate(parent_rows, candidate_rows, *, max_error_increase=.05, max_nll_increase=.20):
    if not parent_rows or [r["id"] for r in parent_rows] != [r["id"] for r in candidate_rows]:
        raise ValueError("retention requires aligned independent tasks")
    failures = []
    for domain in DOMAINS:
        pairs = [(a, b) for a, b in zip(parent_rows, candidate_rows) if a["domain"] == domain]
        if not pairs:
            raise ValueError("missing retention domain")
        accuracy_drop = mean(int(a["passed"]) - int(b["passed"]) for a, b in pairs)
        nll_increase = mean(b["nll"] - a["nll"] for a, b in pairs)
        if accuracy_drop > max_error_increase or nll_increase > max_nll_increase:
            failures.append({"domain": domain, "accuracy_drop": accuracy_drop, "nll_increase": nll_increase})
    return {"passed": not failures, "regressions": failures}


def paired_results(baseline, candidate):
    """The paired unit is an independently initialized seed, not pooled items."""
    if len(baseline) != len(candidate) or not 2 <= len(candidate) <= 10:
        raise ValueError("paired comparison requires aligned seeds")
    diffs = [c - b for b, c in zip(baseline, candidate)]
    delta = abs(sum(diffs))
    p = sum(abs(sum(sign * d for sign, d in zip(signs, diffs))) >= delta - 1e-12
            for signs in product((-1, 1), repeat=len(diffs))) / 2**len(diffs)
    return {**paired_bootstrap_diff_ci(baseline, candidate, n_resamples=2000),
            "paired_seed_signflip_p": p, "n_independent_seeds": len(diffs)}


def select_arms(seeds, *, tolerance=.15):
    """Reject negative transfer, unmatched work, and inconclusive evidence."""
    arms = set.intersection(*(set(result["arms"]) for result in seeds))
    if "sft" not in arms:
        raise ValueError("missing supervised comparison")
    sft = [result["arms"]["sft"] for result in seeds]
    comparisons = {}
    for name in sorted(arms - {"sft", "parent", "random", "majority", "heuristic", "supervised_1nn"}):
        other = [result["arms"][name] for result in seeds]
        acc = lambda row: row["test"]["correct"] / row["test"]["n"]
        stats = paired_results([acc(row) for row in sft], [acc(row) for row in other])
        ratios = [row["work"]["used"] / max(1, base["work"]["used"]) for row, base in zip(other, sft)]
        comparisons[name] = {**stats, "work_ratios": ratios,
                             "compute_matched": all(abs(ratio - 1) <= tolerance for ratio in ratios),
                             "retention_passed_all_seeds": all(row["retention_gate"]["passed"] for row in other)}
    adjusted = holm_bonferroni_adjust({n: v["paired_seed_signflip_p"] for n, v in comparisons.items()})
    for name, value in comparisons.items():
        value["holm_p"] = adjusted[name]
        value["decision"] = (
            "reject_retention_regression" if not value["retention_passed_all_seeds"] else
            "reject_negative_transfer" if value["mean_diff"] < 0 else
            "inconclusive_compute_mismatch" if not value["compute_matched"] else
            "research_followup_only" if value["holm_p"] < .05 and value["ci_low"] > .02 else
            "inconclusive"
        )
    return comparisons

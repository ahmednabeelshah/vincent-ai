"""Scientific evaluation primitives for native adaptive research.

Task accuracy and token-level retention cross-entropy are deliberately separate.
Paired-seed acceptance is fail-closed and never infers intelligence from MSE.
"""
from __future__ import annotations

import math
import random
import statistics
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class TaskMetrics:
    accuracy: float
    cross_entropy: float
    examples: int
    tokens: int


@dataclass(frozen=True)
class ReasoningTaskMetrics:
    accuracy: float
    correct: int
    total: int
    per_task: List[Dict[str, Any]]


@dataclass(frozen=True)
class InferenceMetrics:
    examples_per_second: float
    tokens_per_second: float
    mean_latency_ms: float
    p95_latency_ms: float
    peak_rss_bytes: int
    measurement_scope: str


@dataclass(frozen=True)
class SeedComparison:
    seed: int
    baseline_accuracy: float
    candidate_accuracy: float
    baseline_retention_ce: float
    candidate_retention_ce: float
    baseline_throughput: float
    candidate_throughput: float
    baseline_peak_rss_bytes: int
    candidate_peak_rss_bytes: int
    baseline_retention_accuracy: float = 1.0
    candidate_retention_accuracy: float = 1.0


def _validate_batches(batches: Sequence[Tuple[torch.Tensor, torch.Tensor]]) -> None:
    if not batches:
        raise ValueError("Evaluation batch set must not be empty")
    for logits_x, targets in batches:
        if targets.numel() == 0:
            raise ValueError("Evaluation target batch must not be empty")
        if logits_x.ndim < 2 or targets.ndim not in (1, 2):
            raise ValueError("Evaluation batches require feature tensors and 1-D class or 2-D token targets")
        if targets.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise TypeError("Targets must be integer class indices")


@torch.inference_mode()
def evaluate_task_accuracy(model: nn.Module, batches: Sequence[Tuple[torch.Tensor, torch.Tensor]]) -> TaskMetrics:
    """Exact top-1 task accuracy plus token/example CE on a frozen held-out suite."""
    _validate_batches(batches)
    model.eval()
    correct = total = examples = 0
    ce_sum = 0.0
    for inputs, targets in batches:
        logits = model(inputs)
        if targets.ndim == 1:
            if logits.ndim != 2 or logits.shape[0] != targets.shape[0]:
                raise ValueError("Classification model must return [batch, classes] logits")
            vocab = logits.shape[-1]
        else:
            if logits.ndim != 3 or logits.shape[:2] != targets.shape:
                raise ValueError("Language model must return [batch, sequence, vocabulary] logits")
            vocab = logits.shape[-1]
        if int(targets.max()) >= vocab or int(targets.min()) < 0:
            raise ValueError("Target class index outside model output vocabulary")
        flat_logits = logits.reshape(-1, vocab)
        flat_targets = targets.long().reshape(-1)
        ce_sum += float(F.cross_entropy(flat_logits, flat_targets, reduction="sum").item())
        correct += int((flat_logits.argmax(dim=-1) == flat_targets).sum().item())
        total += int(flat_targets.numel())
        examples += int(targets.shape[0])
    return TaskMetrics(accuracy=correct / total, cross_entropy=ce_sum / total, examples=examples, tokens=total)




def evaluate_reasoning_tasks(
    predict: Callable[[Any], str],
    tasks: Sequence[Dict[str, Any]],
    *,
    scorer: Callable[[str, str], bool] | None = None,
) -> ReasoningTaskMetrics:
    """Score frozen reasoning tasks by exact answer or an explicit rubric scorer.

    Each task must contain `input` and `expected`. The default scorer is strict
    case/whitespace-normalized exact match, not a language-model confidence proxy.
    """
    if not tasks:
        raise ValueError("Reasoning task suite must not be empty")
    score = scorer or (lambda actual, expected: " ".join(actual.casefold().split()) == " ".join(expected.casefold().split()))
    rows: List[Dict[str, Any]] = []
    correct = 0
    for index, task in enumerate(tasks):
        if not isinstance(task, dict) or "input" not in task or not isinstance(task.get("expected"), str):
            raise ValueError(f"Invalid reasoning task at index {index}")
        prediction = predict(task["input"])
        if not isinstance(prediction, str):
            raise TypeError("Reasoning predictor must return text")
        passed = bool(score(prediction, task["expected"]))
        correct += int(passed)
        rows.append({"task_id": str(task.get("id", index)), "correct": passed})
    return ReasoningTaskMetrics(accuracy=correct / len(tasks), correct=correct, total=len(tasks), per_task=rows)


def evaluate_retention_cross_entropy(
    model: nn.Module, batches: Sequence[Tuple[torch.Tensor, torch.Tensor]]
) -> TaskMetrics:
    """Independent retention suite: token-level CE and accuracy, never MSE."""
    return evaluate_task_accuracy(model, batches)


def benchmark_inference(
    model: nn.Module,
    batches: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    *,
    warmup: int = 2,
    repeats: int = 7,
    isolated_peak_rss: Callable[[nn.Module, Sequence[Tuple[torch.Tensor, torch.Tensor]]], int] | None = None,
) -> InferenceMetrics:
    """Measure latency/throughput; RSS is accepted only from an isolated arm runner."""
    if not batches or warmup < 0 or repeats < 3:
        raise ValueError("Benchmark requires batches, nonnegative warmup and at least 3 repeats")
    model.eval()
    sample = batches[0][0]
    with torch.inference_mode():
        for _ in range(warmup):
            model(sample)
        durations: List[float] = []
        examples = 0
        tokens = 0
        for _ in range(repeats):
            start = time.perf_counter()
            n = 0
            token_count = 0
            for inputs, _targets in batches:
                model(inputs)
                n += int(inputs.shape[0])
                token_count += int(inputs.shape[0] * inputs.shape[1]) if _targets.ndim == 2 and inputs.ndim >= 3 else (int(inputs.numel()) if _targets.ndim == 2 else int(inputs.shape[0]))
            durations.append(time.perf_counter() - start)
            examples = max(examples, n)
            tokens = max(tokens, token_count)
    ordered = sorted(durations)
    mean_s = statistics.mean(durations)
    p95_s = ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]
    if isolated_peak_rss is None:
        rss, scope = 0, "NOT_MEASURED_ISOLATED"
    else:
        rss = int(isolated_peak_rss(model, batches))
        if rss <= 0:
            raise ValueError("Isolated RSS runner must return a positive byte count")
        scope = "ISOLATED_ARM_PROCESS"
    return InferenceMetrics(
        examples_per_second=(examples * repeats) / max(sum(durations), 1e-12),
        tokens_per_second=(tokens * repeats) / max(sum(durations), 1e-12),
        mean_latency_ms=mean_s * 1000.0 / len(batches),
        p95_latency_ms=p95_s * 1000.0 / len(batches),
        peak_rss_bytes=rss,
        measurement_scope=scope,
    )


def _mean_ci(values: Sequence[float]) -> Tuple[float, float, float]:
    n = len(values)
    mean = statistics.mean(values)
    if n < 2:
        return mean, float("-inf"), float("inf")
    sd = statistics.stdev(values)
    # Two-sided 95% Student-t critical values; 2.05 is conservative beyond df 29.
    critical = {
        4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
        10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
        15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
        20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064,
        25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045,
    }.get(n - 1, 2.05)
    half = critical * sd / math.sqrt(n)
    return mean, mean - half, mean + half


def evaluate_paired_seed_acceptance(
    comparisons: Sequence[SeedComparison],
    *,
    minimum_accuracy_gain: float = 0.01,
    max_retention_ce_delta: float = 0.02,
    max_retention_accuracy_drop_threshold: float = 0.01,
    min_throughput_ratio: float = 0.75,
    max_peak_rss_ratio: float = 1.10,
    minimum_seeds: int = 5,
) -> Dict[str, object]:
    """Fail-closed paired-seed gate; no aggregate-only or missing-metric acceptance."""
    if len(comparisons) < minimum_seeds:
        return {"decision": "REJECT_INVALID_EVIDENCE", "reason": "INSUFFICIENT_PAIRED_SEEDS", "seed_count": len(comparisons)}
    seeds = [x.seed for x in comparisons]
    if len(set(seeds)) != len(seeds):
        return {"decision": "REJECT_INVALID_EVIDENCE", "reason": "DUPLICATE_SEEDS", "seed_count": len(comparisons)}
    numeric = []
    for x in comparisons:
        numeric.extend([
            x.baseline_accuracy, x.candidate_accuracy, x.baseline_retention_ce,
            x.candidate_retention_ce, x.baseline_throughput, x.candidate_throughput,
            x.baseline_retention_accuracy, x.candidate_retention_accuracy,
        ])
        if not (0.0 <= x.baseline_accuracy <= 1.0 and 0.0 <= x.candidate_accuracy <= 1.0
                and 0.0 <= x.baseline_retention_accuracy <= 1.0 and 0.0 <= x.candidate_retention_accuracy <= 1.0
                and x.baseline_retention_ce >= 0.0 and x.candidate_retention_ce >= 0.0):
            return {"decision": "REJECT_INVALID_EVIDENCE", "reason": "METRIC_OUT_OF_DOMAIN", "seed_count": len(comparisons)}
        if x.baseline_throughput <= 0 or x.candidate_throughput <= 0 or x.baseline_peak_rss_bytes <= 0 or x.candidate_peak_rss_bytes <= 0:
            return {"decision": "REJECT_INVALID_EVIDENCE", "reason": "MISSING_OR_NONPOSITIVE_RESOURCE_METRIC", "seed_count": len(comparisons)}
    if not all(math.isfinite(v) for v in numeric):
        return {"decision": "REJECT_INVALID_EVIDENCE", "reason": "NONFINITE_METRIC", "seed_count": len(comparisons)}
    gains = [x.candidate_accuracy - x.baseline_accuracy for x in comparisons]
    mean_gain, lower, upper = _mean_ci(gains)
    ce_deltas = [x.candidate_retention_ce - x.baseline_retention_ce for x in comparisons]
    throughput_ratios = [x.candidate_throughput / x.baseline_throughput for x in comparisons]
    rss_ratios = [x.candidate_peak_rss_bytes / x.baseline_peak_rss_bytes for x in comparisons]
    retention_delta = statistics.mean(ce_deltas)
    retention_accuracy_drops = [x.baseline_retention_accuracy - x.candidate_retention_accuracy for x in comparisons]
    max_retention_accuracy_drop = max(retention_accuracy_drops)
    throughput_ratio = statistics.mean(throughput_ratios)
    rss_ratio = statistics.mean(rss_ratios)
    checks = {
        "accuracy_effect": lower > 0.0 and mean_gain >= minimum_accuracy_gain,
        "retention_noninferiority": max(ce_deltas) <= max_retention_ce_delta and max_retention_accuracy_drop <= max_retention_accuracy_drop_threshold,
        "throughput_noninferiority": min(throughput_ratios) >= min_throughput_ratio,
        "memory_budget": max(rss_ratios) <= max_peak_rss_ratio,
    }
    return {
        "decision": "ACCEPT" if all(checks.values()) else "REJECT",
        "reason": "ALL_PRESPECIFIED_GATES_PASSED" if all(checks.values()) else "SCIENTIFIC_GATE_FAILED",
        "seed_count": len(comparisons),
        "accuracy_gain_mean": mean_gain,
        "accuracy_gain_ci95": [lower, upper],
        "retention_ce_delta_mean": retention_delta,
        "retention_accuracy_drop_max": max_retention_accuracy_drop,
        "throughput_ratio_mean": throughput_ratio,
        "peak_rss_ratio_mean": rss_ratio,
        "per_seed_accuracy_gains": gains,
        "gates": checks,
    }



def _seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass


def run_matched_seed_comparisons(
    seeds: Sequence[int],
    *,
    build_model: Callable[[int], nn.Module],
    train_arm: Callable[[nn.Module, int, str], None],
    heldout_batches: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    retention_batches: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    isolated_peak_rss: Callable[[nn.Module, int, str], int],
    reasoning_tasks: Sequence[Dict[str, Any]] | None = None,
    reasoning_predict: Callable[[nn.Module, Any], str] | None = None,
    reasoning_scorer: Callable[[str, str], bool] | None = None,
) -> List[SeedComparison]:
    """Run paired control/treatment arms from identical per-seed initialization.

    The supplied training callback must preserve equal data order, token/step
    budgets and runtime settings across arms. RSS is measured by a distinct
    process callback for each arm; missing measurements fail closed.
    """
    if len(seeds) < 5 or len(set(seeds)) != len(seeds):
        raise ValueError("At least five unique paired seeds are required")
    if (reasoning_tasks is None) != (reasoning_predict is None):
        raise ValueError("reasoning_tasks and reasoning_predict must be supplied together")
    rows: List[SeedComparison] = []
    for seed in seeds:
        _seed_all(int(seed))
        control = build_model(int(seed))
        _seed_all(int(seed))
        treatment = build_model(int(seed))
        control_state, treatment_state = control.state_dict(), treatment.state_dict()
        if control_state.keys() != treatment_state.keys() or any(
            not torch.equal(control_state[k].detach().cpu(), treatment_state[k].detach().cpu())
            for k in control_state
        ):
            raise ValueError(f"Matched arms do not share identical initialization for seed {seed}")
        _seed_all(int(seed))
        train_arm(control, int(seed), "control")
        _seed_all(int(seed))
        train_arm(treatment, int(seed), "treatment")
        if reasoning_tasks is not None and reasoning_predict is not None:
            control_task_accuracy = evaluate_reasoning_tasks(
                lambda prompt: reasoning_predict(control, prompt), reasoning_tasks, scorer=reasoning_scorer
            ).accuracy
            treatment_task_accuracy = evaluate_reasoning_tasks(
                lambda prompt: reasoning_predict(treatment, prompt), reasoning_tasks, scorer=reasoning_scorer
            ).accuracy
        else:
            control_task_accuracy = evaluate_task_accuracy(control, heldout_batches).accuracy
            treatment_task_accuracy = evaluate_task_accuracy(treatment, heldout_batches).accuracy
        control_retention = evaluate_retention_cross_entropy(control, retention_batches)
        treatment_retention = evaluate_retention_cross_entropy(treatment, retention_batches)
        control_bench = benchmark_inference(
            control, heldout_batches, isolated_peak_rss=lambda m, _b: isolated_peak_rss(m, int(seed), "control")
        )
        treatment_bench = benchmark_inference(
            treatment, heldout_batches, isolated_peak_rss=lambda m, _b: isolated_peak_rss(m, int(seed), "treatment")
        )
        rows.append(SeedComparison(
            seed=int(seed),
            baseline_accuracy=control_task_accuracy,
            candidate_accuracy=treatment_task_accuracy,
            baseline_retention_ce=control_retention.cross_entropy,
            candidate_retention_ce=treatment_retention.cross_entropy,
            baseline_throughput=control_bench.tokens_per_second,
            candidate_throughput=treatment_bench.tokens_per_second,
            baseline_peak_rss_bytes=control_bench.peak_rss_bytes,
            candidate_peak_rss_bytes=treatment_bench.peak_rss_bytes,
            baseline_retention_accuracy=control_retention.accuracy,
            candidate_retention_accuracy=treatment_retention.accuracy,
        ))
    return rows

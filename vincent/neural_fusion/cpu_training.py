"""CPU training runtime guards and staged, matched native-learning benchmarks.

This module measures training, not inference. It deliberately does not assume
that a faster forward pass makes an optimizer step faster or preserves the
training trajectory. Callers supply the real model, frozen data splits and
arm-specific train/evaluate callbacks; no dataset or checkpoint is opened here.
"""
from __future__ import annotations

import math
import statistics
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Iterable, Mapping, Sequence

import torch


ARM_SPECS = {
    "conventional_original": {"retention_aware": False, "optimized_runtime": False},
    "conventional_optimized": {"retention_aware": False, "optimized_runtime": True},
    "retention_aware_original": {"retention_aware": True, "optimized_runtime": False},
    "retention_aware_optimized": {"retention_aware": True, "optimized_runtime": True},
}


@dataclass(frozen=True)
class CpuRuntimeProfile:
    intraop_threads: int
    interop_threads: int
    cpu_capability: str
    mkldnn_available: bool
    bf16_autocast_available: bool


def configure_cpu_runtime(*, intraop_threads: int | None = None, interop_threads: int = 1) -> CpuRuntimeProfile:
    """Set bounded PyTorch CPU thread pools; never silently oversubscribe."""
    cores = max(1, int(torch.get_num_threads() if intraop_threads is None else intraop_threads))
    interop = max(1, int(interop_threads))
    if intraop_threads is not None and cores != intraop_threads:
        raise ValueError("intraop_threads must be a positive integer")
    if interop != interop_threads:
        raise ValueError("interop_threads must be a positive integer")
    torch.set_num_threads(cores)
    try:
        torch.set_num_interop_threads(interop)
    except RuntimeError:
        # PyTorch only permits changing inter-op threads before parallel work.
        # Report the effective value rather than failing an otherwise valid run.
        interop = int(torch.get_num_interop_threads())
    try:
        capability = str(torch.backends.cpu.get_cpu_capability())
    except Exception:
        capability = "UNKNOWN"
    mkldnn = bool(getattr(torch.backends, "mkldnn", None) and torch.backends.mkldnn.is_available())
    try:
        bf16_available = bool(torch.amp.autocast_mode.is_autocast_available("cpu"))
    except Exception:
        bf16_available = False
    return CpuRuntimeProfile(cores, interop, capability, mkldnn, bf16_available)


def make_cpu_adamw(parameters: Iterable[torch.nn.Parameter], *, lr: float, weight_decay: float = 0.01,
                   foreach: bool = True) -> torch.optim.AdamW:
    """Use PyTorch's vectorized CPU optimizer path when requested.

    The optimizer still updates FP32 master parameters. Fused/foreach execution
    is a runtime choice, not a change to the objective or optimizer algorithm.
    """
    if not math.isfinite(lr) or lr <= 0 or not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("invalid AdamW hyperparameters")
    params = list(parameters)
    if not params:
        raise ValueError("AdamW requires at least one parameter")
    if any(p.device.type != "cpu" for p in params):
        raise ValueError("CPU AdamW accepts CPU parameters only")
    try:
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, foreach=bool(foreach))
    except (TypeError, RuntimeError, NotImplementedError):
        if not foreach:
            raise
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, foreach=False)



def make_cpu_sgd(parameters: Iterable[torch.nn.Parameter], *, lr: float, momentum: float = 0.9,
                 weight_decay: float = 0.0, foreach: bool = True) -> torch.optim.SGD:
    """Use PyTorch's vectorized CPU SGD path with a scalar fallback."""
    if (not math.isfinite(lr) or lr <= 0 or not math.isfinite(momentum) or momentum < 0
            or not math.isfinite(weight_decay) or weight_decay < 0):
        raise ValueError("invalid SGD hyperparameters")
    params = list(parameters)
    if not params:
        raise ValueError("SGD requires at least one parameter")
    if any(p.device.type != "cpu" for p in params):
        raise ValueError("CPU SGD accepts CPU parameters only")
    try:
        return torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay,
                               foreach=bool(foreach))
    except (TypeError, RuntimeError, NotImplementedError):
        if not foreach:
            raise
        return torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay,
                               foreach=False)


@dataclass(frozen=True)
class BF16ParityReport:
    accepted: bool
    max_logit_abs_error: float
    relative_loss_error: float
    max_gradient_relative_error: float
    measured_speedup: float
    reasons: tuple[str, ...]



def restore_cpu_optimizer_state(optimizer: torch.optim.Optimizer, state: Mapping[str, Any]) -> None:
    """Restore moments while retaining the CPU foreach execution policy."""
    if not isinstance(optimizer, (torch.optim.AdamW, torch.optim.SGD)):
        raise TypeError("unsupported CPU optimizer type")
    foreach = optimizer.defaults.get("foreach")
    optimizer.load_state_dict(dict(state))
    if foreach is not None:
        for group in optimizer.param_groups:
            group["foreach"] = foreach


def measure_peak_rss_bytes() -> int:
    """Return process high-water RSS in bytes; not an isolated per-arm measurement."""
    try:
        import resource
        import sys
        value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return value if sys.platform == "darwin" else value * 1024
    except (ImportError, AttributeError, OSError, ValueError):
        return 0


def assess_bf16_candidate(
    *,
    reference_logits: torch.Tensor,
    candidate_logits: torch.Tensor,
    reference_loss: float,
    candidate_loss: float,
    reference_gradients: Mapping[str, torch.Tensor],
    candidate_gradients: Mapping[str, torch.Tensor],
    reference_seconds: float,
    candidate_seconds: float,
    max_logit_abs_error: float = 0.02,
    max_relative_loss_error: float = 0.005,
    max_gradient_relative_error: float = 0.02,
    min_speedup: float = 1.02,
) -> BF16ParityReport:
    """Admit BF16 only after finite-output, loss, gradient and speed checks."""
    reasons: list[str] = []
    numeric = (reference_loss, candidate_loss, reference_seconds, candidate_seconds)
    if not all(math.isfinite(float(v)) for v in numeric) or reference_seconds <= 0 or candidate_seconds <= 0:
        raise ValueError("BF16 comparison requires finite losses and positive timings")
    if reference_logits.shape != candidate_logits.shape:
        raise ValueError("BF16 logits shape mismatch")
    ref = reference_logits.detach().float()
    got = candidate_logits.detach().float()
    if not torch.isfinite(ref).all() or not torch.isfinite(got).all():
        reasons.append("NONFINITE_LOGITS")
        max_logit = float("inf")
    else:
        max_logit = float((ref - got).abs().max().item()) if ref.numel() else 0.0
        if max_logit > max_logit_abs_error:
            reasons.append("LOGIT_PARITY")
    loss_error = abs(float(reference_loss) - float(candidate_loss)) / max(abs(float(reference_loss)), 1e-8)
    if loss_error > max_relative_loss_error:
        reasons.append("LOSS_PARITY")
    if set(reference_gradients) != set(candidate_gradients):
        grad_error = float("inf")
        reasons.append("GRADIENT_INVENTORY")
    else:
        grad_error = 0.0
        for name in sorted(reference_gradients):
            a, b = reference_gradients[name], candidate_gradients[name]
            if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
                grad_error = float("inf")
                break
            denom = float(a.detach().float().norm().item())
            error = float((a.detach().float() - b.detach().float()).norm().item()) / max(denom, 1e-12)
            grad_error = max(grad_error, error)
        if grad_error > max_gradient_relative_error:
            reasons.append("GRADIENT_PARITY")
    speedup = float(reference_seconds) / float(candidate_seconds)
    if speedup < min_speedup:
        reasons.append("NO_MEASURED_SPEEDUP")
    return BF16ParityReport(not reasons, max_logit, loss_error, grad_error, speedup, tuple(reasons))


def cpu_bf16_autocast(report: BF16ParityReport | None):
    """Return BF16 autocast only after an accepted parity-and-speed receipt."""
    enabled = bool(report is not None and report.accepted)
    if not enabled:
        return nullcontext()
    return torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True)


@dataclass(frozen=True)
class ArmResult:
    arm: str
    seed: int
    stage: str
    steps: int
    training_seconds: float
    training_tokens_per_second: float
    peak_rss_bytes: int
    reasoning_accuracy: float
    heldout_performance: float
    retention_cross_entropy: float
    gradient_relative_error: float
    checkpoint_integrity: bool
    parent_digest: str
    data_order_digest: str
    rss_scope: str


def _as_arm_result(raw: Mapping[str, Any], *, arm: str, seed: int, stage: str, steps: int) -> ArmResult:
    numeric = ("training_seconds", "training_tokens_per_second", "peak_rss_bytes",
               "reasoning_accuracy", "heldout_performance", "retention_cross_entropy",
               "gradient_relative_error")
    required = numeric + ("checkpoint_integrity", "parent_digest", "data_order_digest", "rss_scope")
    if not isinstance(raw, Mapping) or any(k not in raw for k in required):
        raise ValueError("arm runner omitted a required training/evaluation receipt field")
    values = [float(raw[k]) for k in numeric]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("arm runner returned non-finite metrics")
    seconds, tps, rss, accuracy, heldout, retention_ce, grad_error = values
    if (seconds <= 0 or tps <= 0 or rss <= 0 or not 0 <= accuracy <= 1
            or not 0 <= heldout <= 1 or retention_ce < 0 or grad_error < 0):
        raise ValueError("arm runner returned out-of-domain metrics")
    if raw["checkpoint_integrity"] is not True:
        raise ValueError("checkpoint integrity verification failed")
    if raw["rss_scope"] != "ISOLATED_ARM":
        raise ValueError("per-arm peak RSS must come from an isolated arm process")
    for key in ("parent_digest", "data_order_digest"):
        value = raw[key]
        if (not isinstance(value, str) or len(value) != 64
                or any(ch not in "0123456789abcdef" for ch in value.lower())):
            raise ValueError(f"{key} must be a SHA-256 hex digest")
    return ArmResult(arm, int(seed), stage, int(steps), seconds, tps, int(rss),
                     accuracy, heldout, retention_ce, grad_error, True,
                     raw["parent_digest"].lower(), raw["data_order_digest"].lower(), raw["rss_scope"])


def _mean_familywise_ci(values: Sequence[float], comparisons: int = 3) -> tuple[float, float, float]:
    """Two-sided familywise 95% interval using Bonferroni-adjusted Student-t."""
    if not values:
        return 0.0, float("-inf"), float("inf")
    mean = statistics.mean(values)
    if len(values) < 2:
        return mean, float("-inf"), float("inf")
    sd = statistics.stdev(values)
    # t critical for alpha/(2*3), conservative for the three non-control arms.
    critical = {4: 3.961, 5: 3.534, 6: 3.287, 7: 3.128, 8: 3.016, 9: 2.933,
                10: 2.870, 11: 2.820, 12: 2.779, 13: 2.746, 14: 2.718,
                15: 2.694, 16: 2.673, 17: 2.655, 18: 2.639, 19: 2.625,
                20: 2.613, 21: 2.601, 22: 2.591, 23: 2.582, 24: 2.574,
                25: 2.566, 26: 2.559, 27: 2.552, 28: 2.546, 29: 2.541}.get(len(values) - 1, 2.54)
    half = critical * sd / math.sqrt(len(values))
    return mean, mean - half, mean + half


def profile_cpu_step(step: Callable[[], Any], *, warmup: int = 2, steps: int = 5) -> Dict[str, Any]:
    """Profile disposable CPU training-step state and return measured hot operators."""
    if warmup < 0 or steps < 1:
        raise ValueError("profile requires nonnegative warmup and at least one measured step")
    for _ in range(warmup):
        step()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU],
        record_shapes=True,
        profile_memory=True,
    ) as profiler:
        for _ in range(steps):
            with torch.profiler.record_function("vincent_optimizer_training_step"):
                step()
    rows = []
    for event in profiler.key_averages():
        rows.append({
            "operator": str(event.key),
            "self_cpu_seconds": float(event.self_cpu_time_total) / 1_000_000.0,
            "cpu_seconds": float(event.cpu_time_total) / 1_000_000.0,
            "calls": int(event.count),
        })
    rows.sort(key=lambda row: row["self_cpu_seconds"], reverse=True)
    return {"status": "PROFILED", "steps": steps, "top_operators": rows[:12]}


def run_staged_cpu_benchmark(
    run_arm: Callable[..., Mapping[str, Any]],
    *,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    screening_steps: int = 50,
    validation_steps: int = 250,
    max_retention_ce_increase: float = 0.02,
    max_gradient_relative_error: float = 0.02,
    max_peak_rss_ratio: float = 1.10,
    minimum_seeds: int = 5,
    profile: Callable[[], Mapping[str, Any]] | None = None,
) -> Dict[str, Any]:
    """Screen all four arms for 50 steps, then compare surviving arms on paired seeds.

    run_arm(arm=..., seed=..., steps=..., stage=...) must start each seed from
    the same immutable parent and matched data order. It returns measured
    training/evaluation metrics. No inference TPS is accepted as training TPS.
    """
    if screening_steps != 50:
        raise ValueError("screening stage is preregistered at exactly 50 optimizer steps")
    if validation_steps < screening_steps:
        raise ValueError("validation_steps must be at least screening_steps")
    if len(seeds) < minimum_seeds or len(set(seeds)) != len(seeds):
        raise ValueError("validation requires the configured number of unique matched seeds")
    if profile is None:
        return {"decision": "HOLD_PROFILE_REQUIRED", "profile": {}, "screening": {},
                "validation": {}, "rejected": {}, "winner": None}
    try:
        profile_receipt = dict(profile() or {})
    except Exception as exc:
        return {"decision": "HOLD_PROFILE_FAILED", "profile": {"error_type": type(exc).__name__},
                "screening": {}, "validation": {}, "rejected": {}, "winner": None}
    if profile_receipt.get("status") != "PROFILED" or not isinstance(profile_receipt.get("top_operators"), list):
        return {"decision": "HOLD_PROFILE_INVALID", "profile": profile_receipt,
                "screening": {}, "validation": {}, "rejected": {}, "winner": None}
    screening: dict[str, ArmResult] = {}
    rejected: dict[str, str] = {}
    for arm in ARM_SPECS:
        try:
            raw = run_arm(arm=arm, seed=int(seeds[0]), steps=screening_steps, stage="screen")
            screening[arm] = _as_arm_result(raw, arm=arm, seed=int(seeds[0]), stage="screen", steps=screening_steps)
            if screening[arm].gradient_relative_error > max_gradient_relative_error:
                rejected[arm] = "SCREEN_GRADIENT_PARITY"
        except Exception as exc:
            rejected[arm] = "SCREEN_" + type(exc).__name__
    baseline = screening.get("conventional_original")
    if baseline is None or "conventional_original" in rejected:
        return {"decision": "HOLD_BASELINE_INVALID", "profile": profile_receipt,
                "screening": {k: asdict(v) for k, v in screening.items()}, "rejected": rejected,
                "validation": {}, "winner": None}
    for arm, result in screening.items():
        if arm == "conventional_original" or arm in rejected:
            continue
        if (result.parent_digest != baseline.parent_digest
                or result.data_order_digest != baseline.data_order_digest):
            rejected[arm] = "SCREEN_PARENT_OR_DATA_ORDER_MISMATCH"
            continue
        if result.retention_cross_entropy - baseline.retention_cross_entropy > max_retention_ce_increase:
            rejected[arm] = "SCREEN_RETENTION_REGRESSION"

    validation: dict[str, list[ArmResult]] = {}
    for arm in ARM_SPECS:
        if arm in rejected:
            continue
        rows = []
        for seed in seeds:
            try:
                raw = run_arm(arm=arm, seed=int(seed), steps=validation_steps, stage="validate")
                item = _as_arm_result(raw, arm=arm, seed=int(seed), stage="validate", steps=validation_steps)
                if item.gradient_relative_error > max_gradient_relative_error:
                    raise ValueError("GRADIENT_PARITY")
                rows.append(item)
            except Exception as exc:
                rejected[arm] = "VALIDATION_" + type(exc).__name__
                rows = []
                break
        if rows:
            validation[arm] = rows
    base_rows = validation.get("conventional_original")
    if not base_rows or len(base_rows) < minimum_seeds:
        return {"decision": "HOLD_BASELINE_VALIDATION_INCOMPLETE", "profile": profile_receipt,
                "screening": {k: asdict(v) for k, v in screening.items()},
                "validation": {k: [asdict(v) for v in v] for k, v in validation.items()},
                "rejected": rejected, "winner": None}

    by_seed = {r.seed: r for r in base_rows}
    candidates = []
    summaries: dict[str, Any] = {}
    for arm, rows in validation.items():
        if arm == "conventional_original":
            continue
        matched = [(by_seed[r.seed], r) for r in rows if r.seed in by_seed]
        if len(matched) < minimum_seeds:
            rejected[arm] = "UNMATCHED_SEEDS"
            continue
        if any(a.parent_digest != b.parent_digest or a.data_order_digest != b.data_order_digest for a, b in matched):
            rejected[arm] = "PARENT_OR_DATA_ORDER_MISMATCH"
            continue
        accuracy_delta = [b.reasoning_accuracy - a.reasoning_accuracy for a, b in matched]
        heldout_delta = [b.heldout_performance - a.heldout_performance for a, b in matched]
        retention_delta = [b.retention_cross_entropy - a.retention_cross_entropy for a, b in matched]
        quality_delta = [(x + y) / 2.0 for x, y in zip(accuracy_delta, heldout_delta)]
        mean_gain, ci_low, ci_high = _mean_familywise_ci(quality_delta)
        mean_ce = statistics.mean(retention_delta)
        max_ce = max(retention_delta)
        mean_seconds = statistics.mean(r.training_seconds for _, r in matched)
        cpu_hours = mean_seconds / 3600.0
        score = mean_gain / max(cpu_hours, 1e-12)
        # Runtime variants compare with the original runtime for the same learning
        # objective. The separate time ratio captures retention-objective overhead.
        learning_mode = ARM_SPECS[arm]["retention_aware"]
        optimized_runtime = ARM_SPECS[arm]["optimized_runtime"]
        runtime_reference_arm = ("retention_aware_original" if learning_mode else "conventional_original")
        runtime_reference_rows = validation.get(runtime_reference_arm, [])
        runtime_reference_by_seed = {r.seed: r for r in runtime_reference_rows}
        runtime_pairs = [(runtime_reference_by_seed[r.seed], r) for _, r in matched if r.seed in runtime_reference_by_seed]
        runtime_speedup = (statistics.mean(a.training_seconds / b.training_seconds for a, b in runtime_pairs)
                           if optimized_runtime and runtime_pairs else (1.0 if not optimized_runtime else 0.0))
        rss_ratio = (statistics.mean(b.peak_rss_bytes / max(a.peak_rss_bytes, 1) for a, b in runtime_pairs)
                     if runtime_pairs else float("inf"))
        conventional_by_seed = {r.seed: r for r in base_rows}
        conventional_pairs = [(conventional_by_seed[r.seed], r) for _, r in matched if r.seed in conventional_by_seed]
        time_ratio = (statistics.mean(a.training_seconds / b.training_seconds for a, b in conventional_pairs)
                      if conventional_pairs else 0.0)
        # Runtime-only changes must also preserve the paired learning trajectory.
        if optimized_runtime and runtime_pairs:
            trajectory_error = max((abs(a.reasoning_accuracy - b.reasoning_accuracy) for a, b in runtime_pairs), default=0.0)
        else:
            trajectory_error = 0.0
        speed_gate = (not optimized_runtime) or runtime_speedup > 1.0
        accepted = (ci_low > 0.0 and mean_ce <= max_retention_ce_increase
                    and max_ce <= max_retention_ce_increase and speed_gate
                    and rss_ratio <= max_peak_rss_ratio
                    and trajectory_error <= max_gradient_relative_error
                    and all(r.checkpoint_integrity for _, r in matched))
        summaries[arm] = {
            "seed_count": len(matched), "reasoning_accuracy_gain_mean": statistics.mean(accuracy_delta),
            "heldout_gain_mean": statistics.mean(heldout_delta), "quality_gain_mean": mean_gain,
            "quality_gain_familywise_95ci": [ci_low, ci_high], "retention_ce_delta_mean": mean_ce,
            "retention_ce_delta_max": max_ce, "runtime_speedup": runtime_speedup,
            "training_time_ratio_vs_conventional": time_ratio,
            "peak_rss_ratio": rss_ratio, "mean_training_seconds": mean_seconds,
            "intelligence_gain_per_cpu_hour": score,
            "trajectory_accuracy_max_abs_delta": trajectory_error, "scientifically_accepted": accepted,
        }
        if accepted:
            candidates.append((score, arm))
        else:
            rejected.setdefault(arm, "NO_POSITIVE_CONFIDENT_GAIN_OR_GATE_FAILURE")
    winner = max(candidates, default=(0.0, None), key=lambda item: item[0])[1]
    return {
        "decision": "ACCEPT" if winner else "INCONCLUSIVE",
        "profile": profile_receipt,
        "screening": {k: asdict(v) for k, v in screening.items()},
        "validation": {k: [asdict(v) for v in v] for k, v in validation.items()},
        "summaries": summaries, "rejected": rejected, "winner": winner,
        "selection_objective": "positive paired reasoning/held-out gain per measured CPU-hour; Bonferroni familywise 95% CI; speed alone cannot win",
    }



class FoldedCPUTrainer:
    """Optimizer-step wrapper that folds frozen peer branches and restores bridge gradients.

    loss_closure may accumulate several micro-batches, but must return one scalar
    objective. The folder is refreshed from updated bridge weights on the next
    forward. The caller retains ownership of data order, scheduler and checkpoint
    persistence.
    """
    def __init__(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer, *,
                 max_grad_norm: float | None = 1.0, compute_dtype: torch.dtype | None = None,
                 activation_checkpoint: bool = False, artifact_store: Any = None):
        if not isinstance(model, torch.nn.Module) or not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError("FoldedCPUTrainer requires a torch model and optimizer")
        if any(p.device.type != "cpu" for p in model.parameters()) or any(b.device.type != "cpu" for b in model.buffers()):
            raise ValueError("FoldedCPUTrainer is CPU-only")
        if not any(p.requires_grad for p in model.parameters()):
            raise ValueError("FoldedCPUTrainer requires at least one trainable parameter")
        if max_grad_norm is not None and (not math.isfinite(max_grad_norm) or max_grad_norm <= 0):
            raise ValueError("max_grad_norm must be positive and finite or None")
        from .bridge_fold import BridgeFolder
        self.model, self.optimizer = model, optimizer
        self.max_grad_norm = max_grad_norm
        self.folder = BridgeFolder(model, compute_dtype=compute_dtype,
                                   activation_checkpoint=activation_checkpoint,
                                   artifact_store=artifact_store)
        self.closed = False

    def train_step(self, loss_closure: Callable[[], torch.Tensor]) -> Dict[str, Any]:
        if self.closed:
            raise RuntimeError("FoldedCPUTrainer is closed")
        if not callable(loss_closure):
            raise TypeError("loss_closure must be callable")
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        try:
            loss = loss_closure()
            if (not isinstance(loss, torch.Tensor) or loss.ndim != 0 or not loss.requires_grad
                    or not torch.isfinite(loss)):
                raise ValueError("training closure must return a finite scalar tensor with a gradient graph")
            loss.backward()
            self.folder.unfold()
            params = [p for p in self.model.parameters() if p.grad is not None]
            if not params or any(not torch.isfinite(p.grad).all() for p in params):
                raise FloatingPointError("non-finite or missing folded training gradients")
            if self.max_grad_norm is None:
                norm = torch.linalg.vector_norm(torch.stack([p.grad.detach().norm() for p in params]))
            else:
                norm = torch.nn.utils.clip_grad_norm_(params, self.max_grad_norm)
            if not torch.isfinite(norm):
                raise FloatingPointError("non-finite gradient norm")
            self.optimizer.step()
            return {
                "loss": float(loss.detach().item()),
                "gradient_norm": float(norm.detach().item()),
                "folded_branch_count": len(self.folder.entries),
                "optimizer_step_completed": True,
            }
        except Exception:
            self.optimizer.zero_grad(set_to_none=True)
            self.folder.close()
            self.closed = True
            raise

    def close(self) -> None:
        if not self.closed:
            self.folder.close()
            self.closed = True

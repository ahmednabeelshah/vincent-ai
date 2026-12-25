import math

import pytest
import torch

from vincent.neural_fusion.cpu_training import (
    ARM_SPECS, assess_bf16_candidate, configure_cpu_runtime, profile_cpu_step,
    make_cpu_adamw, run_staged_cpu_benchmark,
)


def test_four_arm_matrix_and_fixed_fifty_step_screen():
    assert set(ARM_SPECS) == {
        "conventional_original", "conventional_optimized",
        "retention_aware_original", "retention_aware_optimized",
    }
    calls = []
    def run_arm(*, arm, seed, steps, stage):
        calls.append((arm, seed, steps, stage))
        quality = {
            "conventional_original": 0.70,
            "conventional_optimized": 0.70,
            "retention_aware_original": 0.75,
            "retention_aware_optimized": 0.80,
        }[arm]
        seconds = (20.0 if arm == "retention_aware_original" else
                   5.0 if ARM_SPECS[arm]["optimized_runtime"] else 10.0)
        return {
            "training_seconds": seconds, "training_tokens_per_second": 1000.0 / seconds,
            "peak_rss_bytes": 64 * 1024 * 1024, "reasoning_accuracy": quality,
            "heldout_performance": quality, "retention_cross_entropy": 0.45 if ARM_SPECS[arm]["retention_aware"] else 0.50,
            "gradient_relative_error": 0.001, "checkpoint_integrity": True,
        }
    result = run_staged_cpu_benchmark(run_arm, seeds=(0, 1, 2, 3, 4), validation_steps=100, profile=lambda: {"status": "PROFILED", "top_operators": [{"operator": "aten::mm", "self_cpu_seconds": 0.1}]})
    assert result["decision"] == "ACCEPT"
    assert result["winner"] == "retention_aware_optimized"
    assert len([c for c in calls if c[3] == "screen" and c[2] == 50]) == 4
    assert len([c for c in calls if c[3] == "validate" and c[2] == 100]) == 20
    assert result["summaries"]["retention_aware_optimized"]["training_speedup"] == 4.0


def test_speed_alone_never_wins_without_intelligence_gain():
    def run_arm(*, arm, seed, steps, stage):
        return {
            "training_seconds": 10.0 if not ARM_SPECS[arm]["optimized_runtime"] else 2.0,
            "training_tokens_per_second": 500.0, "peak_rss_bytes": 1000,
            "reasoning_accuracy": 0.5, "heldout_performance": 0.5,
            "retention_cross_entropy": 0.4, "gradient_relative_error": 0.0,
            "checkpoint_integrity": True,
        }
    result = run_staged_cpu_benchmark(run_arm, validation_steps=50, profile=lambda: {"status": "PROFILED", "top_operators": [{"operator": "aten::mm", "self_cpu_seconds": 0.1}]})
    assert result["decision"] == "INCONCLUSIVE"
    assert result["winner"] is None


def test_retention_regression_and_checkpoint_corruption_are_rejected():
    def run_arm(*, arm, seed, steps, stage):
        return {
            "training_seconds": 10.0, "training_tokens_per_second": 10.0,
            "peak_rss_bytes": 1000, "reasoning_accuracy": 0.8,
            "heldout_performance": 0.8,
            "retention_cross_entropy": 0.9 if ARM_SPECS[arm]["retention_aware"] else 0.4,
            "gradient_relative_error": 0.0,
            "checkpoint_integrity": arm != "retention_aware_optimized",
        }
    result = run_staged_cpu_benchmark(run_arm, validation_steps=50)
    assert result["winner"] is None
    assert "retention_aware_optimized" in result["rejected"]


def test_bf16_gate_requires_numerical_parity_and_real_speedup():
    ref = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    grads = {"w": torch.tensor([1.0, -2.0])}
    good = assess_bf16_candidate(
        reference_logits=ref, candidate_logits=ref + 1e-4,
        reference_loss=1.0, candidate_loss=1.001,
        reference_gradients=grads, candidate_gradients={"w": grads["w"] + 1e-4},
        reference_seconds=2.0, candidate_seconds=1.5,
    )
    assert good.accepted
    bad = assess_bf16_candidate(
        reference_logits=ref, candidate_logits=ref + 0.5,
        reference_loss=1.0, candidate_loss=1.2,
        reference_gradients=grads, candidate_gradients={"w": grads["w"] + 0.5},
        reference_seconds=2.0, candidate_seconds=1.0,
    )
    assert not bad.accepted
    assert {"LOGIT_PARITY", "LOSS_PARITY", "GRADIENT_PARITY"} <= set(bad.reasons)


def test_bf16_gate_rejects_slower_or_nonfinite_candidates():
    ref = torch.ones((2, 2))
    grads = {"w": torch.ones(2)}
    slow = assess_bf16_candidate(
        reference_logits=ref, candidate_logits=ref, reference_loss=1.0, candidate_loss=1.0,
        reference_gradients=grads, candidate_gradients=grads,
        reference_seconds=1.0, candidate_seconds=1.2,
    )
    assert not slow.accepted and "NO_MEASURED_SPEEDUP" in slow.reasons
    with pytest.raises(ValueError):
        assess_bf16_candidate(
            reference_logits=ref, candidate_logits=ref, reference_loss=float("nan"), candidate_loss=1.0,
            reference_gradients=grads, candidate_gradients=grads,
            reference_seconds=1.0, candidate_seconds=0.5,
        )


def test_cpu_runtime_and_foreach_adamw_keep_fp32_master_weights():
    old = torch.get_num_threads()
    profile = configure_cpu_runtime(intraop_threads=1, interop_threads=1)
    assert profile.intraop_threads == 1
    p = torch.nn.Parameter(torch.tensor([1.0, -1.0], dtype=torch.float32))
    opt = make_cpu_adamw([p], lr=1e-3, foreach=True)
    assert p.dtype == torch.float32
    (p.square().sum()).backward()
    opt.step()
    assert torch.isfinite(p).all()
    torch.set_num_threads(old)



def test_profiler_reports_measured_cpu_operators():
    weight = torch.nn.Parameter(torch.ones((8, 8)))
    opt = torch.optim.SGD([weight], lr=0.01)
    def step():
        opt.zero_grad(set_to_none=True)
        weight.square().sum().backward()
        opt.step()
    report = profile_cpu_step(step, warmup=1, steps=2)
    assert report["status"] == "PROFILED"
    assert report["steps"] == 2
    assert report["top_operators"]
    assert all(row["self_cpu_seconds"] >= 0 for row in report["top_operators"])


def test_staged_benchmark_holds_without_a_profile_receipt():
    def run_arm(**kwargs):
        raise AssertionError("screening must not begin without a profile")
    result = run_staged_cpu_benchmark(run_arm, validation_steps=50)
    assert result["decision"] == "HOLD_PROFILE_REQUIRED"

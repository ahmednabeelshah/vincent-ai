import copy
import hashlib
import math
import resource
import time

import pytest
import torch
import torch.nn.functional as F

from vincent.neural_fusion.cpu_training import (
    ARM_SPECS, assess_bf16_candidate, configure_cpu_runtime, profile_cpu_step,
    make_cpu_adamw, make_cpu_sgd, restore_cpu_optimizer_state, run_staged_cpu_benchmark,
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
            "retention_aware_original": 0.80,
            "retention_aware_optimized": 0.80,
        }[arm]
        seconds = (20.0 if arm == "retention_aware_original" else
                   5.0 if ARM_SPECS[arm]["optimized_runtime"] else 10.0)
        return {
            "training_seconds": seconds, "training_tokens_per_second": 1000.0 / seconds,
            "peak_rss_bytes": 64 * 1024 * 1024, "reasoning_accuracy": quality,
            "heldout_performance": quality, "retention_cross_entropy": 0.45 if ARM_SPECS[arm]["retention_aware"] else 0.50,
            "gradient_relative_error": 0.001, "checkpoint_integrity": True,
            "parent_digest": "a" * 64, "data_order_digest": f"{seed:064x}", "rss_scope": "ISOLATED_ARM",
        }
    result = run_staged_cpu_benchmark(run_arm, seeds=(0, 1, 2, 3, 4), validation_steps=100, profile=lambda: {"status": "PROFILED", "top_operators": [{"operator": "aten::mm", "self_cpu_seconds": 0.1}]})
    assert result["decision"] == "ACCEPT"
    assert result["winner"] == "retention_aware_optimized"
    assert len([c for c in calls if c[3] == "screen" and c[2] == 50]) == 4
    assert len([c for c in calls if c[3] == "validate" and c[2] == 100]) == 20
    assert result["summaries"]["retention_aware_optimized"]["runtime_speedup"] == 4.0
    assert result["summaries"]["retention_aware_original"]["runtime_speedup"] == 1.0


def test_speed_alone_never_wins_without_intelligence_gain():
    def run_arm(*, arm, seed, steps, stage):
        return {
            "training_seconds": 10.0 if not ARM_SPECS[arm]["optimized_runtime"] else 2.0,
            "training_tokens_per_second": 500.0, "peak_rss_bytes": 1000,
            "reasoning_accuracy": 0.5, "heldout_performance": 0.5,
            "retention_cross_entropy": 0.4, "gradient_relative_error": 0.0,
            "checkpoint_integrity": True, "parent_digest": "a" * 64,
            "data_order_digest": f"{seed:064x}", "rss_scope": "ISOLATED_ARM",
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
            "parent_digest": "a" * 64, "data_order_digest": f"{seed:064x}", "rss_scope": "ISOLATED_ARM",
        }
    result = run_staged_cpu_benchmark(run_arm, validation_steps=50, profile=lambda: {"status": "PROFILED", "top_operators": [{"operator": "aten::mm", "self_cpu_seconds": 0.1}]})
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



def test_real_tiny_cpu_training_arms_run_fifty_step_screen_and_matched_seeds():
    def make_data(seed, rows=48):
        generator = torch.Generator().manual_seed(seed)
        x = torch.randn(rows, 8, generator=generator)
        teacher = torch.tensor([
            [1.0, -0.5, 0.2], [0.4, 0.8, -0.7], [-0.6, 0.3, 0.9],
            [0.7, -0.2, 0.5], [-0.3, 0.9, -0.4], [0.8, 0.1, -0.6],
            [0.2, -0.8, 0.7], [-0.5, 0.6, 0.3],
        ])
        y = (x @ teacher).argmax(dim=-1)
        return x, y

    def run_arm(*, arm, seed, steps, stage):
        optimized = ARM_SPECS[arm]["optimized_runtime"]
        retention = ARM_SPECS[arm]["retention_aware"]
        train_x, train_y = make_data(seed + 1)
        held_x, held_y = make_data(seed + 101)
        ret_x, ret_y = make_data(seed + 201)
        torch.manual_seed(seed)
        initial = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 3))
        ref = copy.deepcopy(initial)
        candidate = copy.deepcopy(initial)
        def objective(model):
            loss = F.cross_entropy(model(train_x[:16]), train_y[:16])
            if retention:
                loss = loss + 0.2 * F.cross_entropy(model(ret_x[:16]), ret_y[:16])
            return loss
        torch.set_num_threads(2)
        objective(ref).backward()
        ref_grads = [p.grad.detach().clone() for p in ref.parameters()]
        torch.set_num_threads(1 if optimized else 2)
        objective(candidate).backward()
        grad_error = max(
            float((a - b.grad).norm()) / max(float(a.norm()), 1e-12)
            for a, b in zip(ref_grads, candidate.parameters())
        )
        model = copy.deepcopy(initial)
        optimizer = make_cpu_adamw(model.parameters(), lr=0.02, foreach=optimized)
        train_rng = torch.Generator().manual_seed(seed + 1000)
        retention_rng = torch.Generator().manual_seed(seed + 2000)
        train_batches = [torch.randint(0, train_x.shape[0], (16,), generator=train_rng) for _ in range(steps)]
        retention_batches = [torch.randint(0, ret_x.shape[0], (16,), generator=retention_rng) for _ in range(steps)]
        order_hash = hashlib.sha256(b"".join(x.numpy().tobytes() for x in train_batches + retention_batches)).hexdigest()
        parent_hash = hashlib.sha256(b"".join(k.encode() + v.detach().cpu().contiguous().numpy().tobytes()
                                                for k, v in initial.state_dict().items())).hexdigest()
        started = time.perf_counter()
        for step_index in range(steps):
            idx = train_batches[step_index]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(train_x[idx]), train_y[idx])
            if retention:
                ridx = retention_batches[step_index]
                loss = loss + 0.2 * F.cross_entropy(model(ret_x[ridx]), ret_y[ridx])
            loss.backward()
            optimizer.step()
        elapsed = max(time.perf_counter() - started, 1e-9)
        model.eval()
        with torch.no_grad():
            held_logits = model(held_x)
            ret_logits = model(ret_x)
            accuracy = float((held_logits.argmax(-1) == held_y).float().mean())
            ret_ce = float(F.cross_entropy(ret_logits, ret_y))
        restored = copy.deepcopy(initial)
        restored.load_state_dict(model.state_dict())
        integrity = all(torch.equal(model.state_dict()[k], restored.state_dict()[k]) for k in model.state_dict())
        rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
        return {
            "training_seconds": elapsed,
            "training_tokens_per_second": (steps * 16 * 8) / elapsed,
            "peak_rss_bytes": max(rss, 1),
            "reasoning_accuracy": accuracy,
            "heldout_performance": accuracy,
            "retention_cross_entropy": ret_ce,
            "gradient_relative_error": grad_error,
            "checkpoint_integrity": integrity, "parent_digest": parent_hash,
            "data_order_digest": order_hash, "rss_scope": "PROCESS_FIXTURE_HIGH_WATER",
        }

    probe = torch.nn.Parameter(torch.ones((4, 4)))
    probe_opt = torch.optim.SGD([probe], lr=0.01)
    def profile_step():
        probe_opt.zero_grad(set_to_none=True)
        (probe @ probe).sum().backward()
        probe_opt.step()
    profile = lambda: profile_cpu_step(profile_step, warmup=1, steps=2)
    result = run_staged_cpu_benchmark(
        run_arm, seeds=(0, 1, 2, 3, 4), validation_steps=50, profile=profile,
    )
    assert result["decision"] == "HOLD_BASELINE_INVALID"
    assert result["validation"] == {}
    assert set(result["rejected"]) == set(ARM_SPECS)
    assert all(reason == "SCREEN_ValueError" for reason in result["rejected"].values())
    assert result["profile"]["status"] == "PROFILED"



def test_folded_cpu_trainer_integrates_fold_unfold_and_optimizer_step():
    from experiments.v9b_r3.cpu_inference_bench import build_bench_model
    from vincent.neural_fusion.cpu_training import FoldedCPUTrainer
    from vincent.neural_fusion.vincent_native.architecture import HeterogeneousPeerBranch

    model, _ = build_bench_model(scale=0.03, seed=91, vocab_size=64, max_seq_len=64)
    model = model.double().train().requires_grad_(True)
    optimizer = make_cpu_adamw(model.parameters(), lr=1e-3, foreach=True)
    trainer = FoldedCPUTrainer(model, optimizer, max_grad_norm=1.0)
    branch = next(m for m in model.modules() if isinstance(m, HeterogeneousPeerBranch))
    before = branch.in_bridge.weight.detach().clone()
    tokens = torch.randint(1, 64, (2, 8), dtype=torch.long)
    receipt = trainer.train_step(lambda: model(tokens, labels=tokens)["loss"])
    assert receipt["optimizer_step_completed"]
    assert receipt["folded_branch_count"] > 0
    assert math.isfinite(receipt["loss"])
    assert not torch.equal(before, branch.in_bridge.weight.detach())
    trainer.close()
    assert not any("forward" in m.__dict__ for m in model.modules() if isinstance(m, HeterogeneousPeerBranch))



def test_folded_cpu_trainer_rejects_frozen_model():
    model = torch.nn.Linear(2, 2).requires_grad_(False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    from vincent.neural_fusion.cpu_training import FoldedCPUTrainer
    with pytest.raises(ValueError, match="trainable parameter"):
        FoldedCPUTrainer(model, optimizer)



def test_staged_benchmark_rejects_unmatched_parent_identity():
    def run_arm(*, arm, seed, steps, stage):
        return {
            "training_seconds": 10.0, "training_tokens_per_second": 10.0,
            "peak_rss_bytes": 1000, "reasoning_accuracy": 0.8 if arm != "conventional_original" else 0.7,
            "heldout_performance": 0.8 if arm != "conventional_original" else 0.7,
            "retention_cross_entropy": 0.4, "gradient_relative_error": 0.0,
            "checkpoint_integrity": True,
            "parent_digest": ("b" if arm == "conventional_optimized" else "a") * 64,
            "data_order_digest": f"{seed:064x}", "rss_scope": "ISOLATED_ARM",
        }
    result = run_staged_cpu_benchmark(
        run_arm, validation_steps=50,
        profile=lambda: {"status": "PROFILED", "top_operators": [{"operator": "aten::mm", "self_cpu_seconds": 0.1}]},
    )
    assert result["rejected"]["conventional_optimized"] == "SCREEN_PARENT_OR_DATA_ORDER_MISMATCH"
    assert "conventional_optimized" not in result["validation"]



def test_cpu_sgd_foreach_optimizer_is_available():
    p = torch.nn.Parameter(torch.tensor([1.0, -1.0]))
    opt = make_cpu_sgd([p], lr=0.01, momentum=0.9, foreach=True)
    assert opt.defaults["foreach"] is True
    (p.square().sum()).backward()
    opt.step()
    assert torch.isfinite(p).all()



def test_optimizer_state_restore_preserves_cpu_foreach_policy():
    p = torch.nn.Parameter(torch.tensor([1.0, -1.0]))
    scalar = torch.optim.AdamW([p], lr=1e-3, foreach=False)
    saved = scalar.state_dict()
    optimized = make_cpu_adamw([p], lr=1e-3, foreach=True)
    restore_cpu_optimizer_state(optimized, saved)
    assert all(group["foreach"] is True for group in optimized.param_groups)



def test_benchmark_rejects_process_highwater_as_per_arm_rss():
    def run_arm(*, arm, seed, steps, stage):
        return {
            "training_seconds": 1.0, "training_tokens_per_second": 100.0,
            "peak_rss_bytes": 1024, "reasoning_accuracy": 0.8,
            "heldout_performance": 0.8, "retention_cross_entropy": 0.2,
            "gradient_relative_error": 0.0, "checkpoint_integrity": True,
            "parent_digest": "a" * 64, "data_order_digest": f"{seed:064x}",
            "rss_scope": "PROCESS_HIGH_WATER_NOT_ISOLATED",
        }
    result = run_staged_cpu_benchmark(
        run_arm, validation_steps=50,
        profile=lambda: {"status": "PROFILED", "top_operators": [{"operator": "aten::mm", "self_cpu_seconds": 0.1}]},
    )
    assert result["decision"] == "HOLD_BASELINE_INVALID"
    assert "conventional_original" in result["rejected"]

def test_folded_cpu_trainer_preserves_multistep_adamw_trajectory():
    """The folded path must preserve the original bridge-parameter AdamW trajectory."""
    from experiments.v9b_r3.cpu_inference_bench import build_bench_model
    from vincent.neural_fusion.cpu_training import FoldedCPUTrainer

    for seed in (11, 29, 47):
        torch.manual_seed(seed)
        reference, _ = build_bench_model(scale=0.03, seed=seed, vocab_size=64, max_seq_len=64)
        reference = reference.double().train().requires_grad_(True)
        folded = copy.deepcopy(reference)
        reference_optimizer = make_cpu_adamw(reference.parameters(), lr=1e-4, foreach=False)
        folded_optimizer = make_cpu_adamw(folded.parameters(), lr=1e-4, foreach=False)
        trainer = FoldedCPUTrainer(folded, folded_optimizer, max_grad_norm=None)
        generator = torch.Generator(device="cpu").manual_seed(seed + 1000)

        try:
            for step in range(10):
                tokens = torch.randint(1, 64, (2, 8), generator=generator, dtype=torch.long)
                rng_state = torch.random.get_rng_state()
                reference_optimizer.zero_grad(set_to_none=True)
                reference_loss = reference(tokens, labels=tokens)["loss"]
                reference_loss.backward()
                reference_gradients = {
                    name: None if parameter.grad is None else parameter.grad.detach().clone()
                    for name, parameter in reference.named_parameters()
                }
                reference_optimizer.step()
                reference_rng_after = torch.random.get_rng_state()

                torch.random.set_rng_state(rng_state)
                folded_loss = {}
                def closure():
                    value = folded(tokens, labels=tokens)["loss"]
                    folded_loss["value"] = value.detach().clone()
                    return value

                receipt = trainer.train_step(closure)
                assert receipt["optimizer_step_completed"]
                torch.testing.assert_close(
                    folded_loss["value"], reference_loss.detach(), rtol=1e-8, atol=1e-9,
                    msg=f"loss mismatch at seed={seed}, step={step}",
                )
                assert torch.equal(torch.random.get_rng_state(), reference_rng_after), (
                    f"RNG consumption mismatch at seed={seed}, step={step}"
                )

                for (name, reference_parameter), (_, folded_parameter) in zip(
                    reference.named_parameters(), folded.named_parameters()
                ):
                    expected_gradient = reference_gradients[name]
                    actual_gradient = folded_parameter.grad
                    assert (expected_gradient is None) == (actual_gradient is None), (
                        f"gradient inventory mismatch for {name}, seed={seed}, step={step}"
                    )
                    if expected_gradient is not None:
                        torch.testing.assert_close(
                            actual_gradient, expected_gradient, rtol=1e-7, atol=1e-8,
                            msg=f"gradient mismatch for {name}, seed={seed}, step={step}",
                        )
                    torch.testing.assert_close(
                        folded_parameter.detach(), reference_parameter.detach(),
                        rtol=1e-7, atol=1e-8,
                        msg=f"parameter update mismatch for {name}, seed={seed}, step={step}",
                    )
        finally:
            trainer.close()


"""Unit and integration tests for Vincent AI V9 zero-forgetting, generator eval, and capacity expansion."""
from __future__ import annotations

from pathlib import Path

import torch

from tests.test_v7_one_billion import _tiny_vincent_model
from tests.test_v8_self_improving import _TinyTokenizer
from vincent.optimization_engine.v7_one_billion import (
    AdafactorFactoredOptimizer,
    V7RetentionProtector,
    build_v7_one_billion_model,
)
from vincent.optimization_engine.v8_self_improving import ResearchExperienceMemory
from vincent.optimization_engine.v9_autonomous_intelligence import (
    build_v9_tight_frontier,
    choose_adaptive_trust_lr,
    compute_margin_aware_retention_weights,
    evaluate_hypothesis_generators,
    expand_v7_capacity_preserving_weights,
    run_v9_autonomous_cycle,
)


def test_margin_aware_weights_and_adaptive_lr() -> None:
    w_safe = compute_margin_aware_retention_weights(0.5, 0)
    w_tight = compute_margin_aware_retention_weights(0.003, 10)
    assert w_tight["kl_weight"] > w_safe["kl_weight"]
    assert w_tight["margin_weight"] > w_safe["margin_weight"]
    assert choose_adaptive_trust_lr(1e-5, 10) < 1e-5
    assert choose_adaptive_trust_lr(1e-5, 0) > 1e-5


def test_dynamic_capacity_expansion_preserves_logits_exact() -> None:
    torch.manual_seed(3)
    base = _tiny_vincent_model()
    sample = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    v7, _ = build_v7_one_billion_model(base, d_reason=32, d_ff=64, num_blocks=2, sample_ids=sample)
    v7.eval()
    with torch.inference_mode():
        before_logits = v7(sample)["logits"].clone()
    exp = expand_v7_capacity_preserving_weights(v7, add_blocks=2)
    assert exp["new_num_blocks"] == 4
    assert exp["params_added"] > 0
    assert exp["frozen_params"] == 0
    v7.eval()
    with torch.inference_mode():
        after_logits = v7(sample)["logits"]
    assert float((before_logits - after_logits).abs().max().item()) == 0.0


def test_evaluate_hypothesis_generators_flags_likelihood_limit(tmp_path: Path) -> None:
    mem = ResearchExperienceMemory.load(tmp_path / "m.json")
    frontier = build_v9_tight_frontier(1e-6)
    ev = evaluate_hypothesis_generators(
        frontier[0],
        frontier,
        mem,
        actual_outcome="PASS",
        actual_forgetting=0,
        actual_ce_delta=-0.05,
        tokens_per_sec=12.0,
        previous_forgetting=10,
    )
    assert ev["likelihood_only_insufficient"] is True
    assert ev["failure_correction_delta_forgetting"] == 10
    assert ev["actual_forgetting_count"] == 0


def test_v9_cycle_updates_full_network_and_records_eval(tmp_path: Path) -> None:
    torch.manual_seed(9)
    base = _tiny_vincent_model()
    v7, report = build_v7_one_billion_model(base, d_reason=32, d_ff=64, num_blocks=2)
    tok = _TinyTokenizer()
    panels = {
        "train": [[1, 2, 3, 4, 5, 6, 7], [2, 3, 4, 5, 6, 7, 8]],
        "development": [[1, 2, 3, 4, 5, 6]],
        "retention": [[3, 4, 5, 6, 7, 8]],
        "independent": [[4, 5, 6, 7, 8, 9]],
    }
    protector = V7RetentionProtector(kl_weight=8.0, margin_weight=16.0, margin_ratio=0.95)
    protector.capture_references(v7, panels["retention"])
    opt = AdafactorFactoredOptimizer(v7.parameters(), lr=1e-6)
    mem = ResearchExperienceMemory.load(tmp_path / "mem.json")
    rec = run_v9_autonomous_cycle(
        v7, opt, tok, panels, protector, mem, run_id="v9-t1", max_candidates_score=4, steps_per_cycle=2
    )
    assert rec["external_ai_used"] is False
    assert rec["independent_generator_eval"]["likelihood_only_insufficient"] is True
    assert rec["steps"][-1]["tensors_with_nonzero_grad"] == rec["steps"][-1]["total_tensors"]
    assert rec["steps"][-1]["params_changed"] == report["parameter_audit"]["total_semantic_params"]
    assert rec["total_memory_records"] == 1

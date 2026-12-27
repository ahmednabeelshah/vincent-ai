"""Unit and integration tests for Vincent AI V8 autonomous self-improving loop."""
from __future__ import annotations

from pathlib import Path

import torch

from tests.test_v7_one_billion import _tiny_vincent_model
from vincent.optimization_engine.v7_one_billion import (
    AdafactorFactoredOptimizer,
    V7RetentionProtector,
    build_v7_one_billion_model,
)
from vincent.optimization_engine.v8_self_improving import (
    NativeHypothesisEngine,
    ResearchExperienceMemory,
    build_hypothesis_frontier,
    run_v8_autonomous_cycle,
)


class _TinyTokenizer:
    def encode(self, text: str):
        return [ord(c) % 64 for c in text][:28]

    def decode(self, ids, skip_special_tokens: bool = True):
        return "".join(chr(65 + (i % 26)) for i in ids)


def test_native_hypothesis_ranking_uses_model_logits() -> None:
    torch.manual_seed(7)
    base = _tiny_vincent_model()
    v7, _ = build_v7_one_billion_model(base, d_reason=32, d_ff=64, num_blocks=2)
    tok = _TinyTokenizer()
    eng = NativeHypothesisEngine(v7, tok)
    frontier = build_hypothesis_frontier()[:4]
    res = eng.rank_hypotheses("STATE v8 test", frontier, top_k=2, generate_preview=True)
    assert res["external_ai_used"] is False
    assert res["candidates_evaluated"] == 4
    assert len(res["selected"]) == 2
    assert res["selected"][0]["native_log_prob"] >= res["selected"][1]["native_log_prob"]
    assert res["native_generation_preview"]["generated_tokens"] > 0


def test_research_memory_dedup_and_experience_conversion(tmp_path: Path) -> None:
    mp = tmp_path / "mem.json"
    mem = ResearchExperienceMemory.load(mp)
    h = build_hypothesis_frontier()[0]
    mem.record_outcome(h, outcome="PASS", forgetting_count=0, dev_ce_delta=-0.1, ret_ce_delta=0.0, native_log_prob=-2.5, run_id="r1")
    mem.record_outcome(h, outcome="PASS", forgetting_count=0, dev_ce_delta=-0.1, ret_ce_delta=0.0, native_log_prob=-2.5, run_id="r1")
    assert len(mem.records) == 1
    mem.save_atomic()
    mem2 = ResearchExperienceMemory.load(mp)
    assert len(mem2.records) == 1
    texts = mem2.to_learning_texts()
    assert len(texts) == 1 and "RESEARCH KEEP" in texts[0]


def test_v8_autonomous_cycle_updates_all_params_and_tracks_hyp_delta(tmp_path: Path) -> None:
    torch.manual_seed(11)
    base = _tiny_vincent_model()
    v7, report = build_v7_one_billion_model(base, d_reason=32, d_ff=64, num_blocks=2)
    tok = _TinyTokenizer()
    panels = {
        "train": [[1, 2, 3, 4, 5, 6, 7], [2, 3, 4, 5, 6, 7, 8]],
        "development": [[1, 2, 3, 4, 5, 6]],
        "retention": [[3, 4, 5, 6, 7, 8]],
        "independent": [[4, 5, 6, 7, 8, 9]],
    }
    protector = V7RetentionProtector()
    protector.capture_references(v7, panels["retention"])
    opt = AdafactorFactoredOptimizer(v7.parameters(), lr=1e-5)
    mem = ResearchExperienceMemory.load(tmp_path / "mem.json")
    rec = run_v8_autonomous_cycle(
        v7, opt, tok, panels, protector, mem, run_id="t1", max_candidates_score=4
    )
    assert rec["external_ai_used"] is False
    assert rec["steps"][-1]["step_completed"] is True
    assert rec["steps"][-1]["tensors_with_nonzero_grad"] == rec["steps"][-1]["total_tensors"]
    assert rec["steps"][-1]["params_changed"] == report["parameter_audit"]["total_semantic_params"]
    assert "lp_delta" in rec["hypothesis_quality_delta"]
    assert rec["total_memory_records"] == 1

"""Adversarial & integration tests for Vincent AI V11 reproducible benchmarks."""
from __future__ import annotations

import json
from types import SimpleNamespace

import torch

from vincent.neural_fusion.v11_benchmarks import (
    audit_benchmark_contamination,
    build_v11_benchmark_suite,
    compare_v11_models,
    mcnemar_exact_p,
    run_v11_benchmark,
)
from vincent.neural_fusion.vincent_native.architecture import build_vincent_native_model
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer


def _oracle_for(tasks):
    def _respond(prompt: str) -> str:
        for t in tasks:
            if t["prompt"] != prompt:
                continue
            tid = t["id"]
            if tid == "v11_code_sharpe":
                return (
                    "```python\n"
                    "def sharpe_ratio(returns):\n"
                    "    if len(returns) < 2: return 0.0\n"
                    "    m = sum(returns) / len(returns)\n"
                    "    var = sum((x - m) ** 2 for x in returns) / len(returns)\n"
                    "    return 0.0 if var == 0 else m / (var ** 0.5)\n"
                    "```"
                )
            if tid == "v11_code_ewma":
                return (
                    "```python\n"
                    "def ewma(values, alpha):\n"
                    "    if not values or not (0 < alpha <= 1): raise ValueError('bad')\n"
                    "    cur = float(values[0])\n"
                    "    for v in values[1:]: cur = alpha * float(v) + (1.0 - alpha) * cur\n"
                    "    return cur\n"
                    "```"
                )
            if tid == "v11_json_constraint":
                return json.dumps({"decision": "hold", "confidence": 0.91, "verified": True})
            return f"ANSWER: {t['expected']}"
        return ""

    return _respond


def test_benchmark_determinism_contamination_audit_and_mcnemar():
    t1, meta1 = build_v11_benchmark_suite(seed=42)
    t2, meta2 = build_v11_benchmark_suite(seed=42)
    assert t1 == t2 and meta1["suite_sha256"] == meta2["suite_sha256"]
    assert len({t["domain"] for t in t1}) == 5

    assert audit_benchmark_contamination(t1, ["Unrelated training sentence about coffee."])["contamination_clean"] is True
    leaked = audit_benchmark_contamination(t1, [t1[0]["prompt"]])
    assert leaked["contamination_clean"] is False and leaked["contaminated_count"] >= 1

    assert mcnemar_exact_p(0, 0) == 1.0
    assert mcnemar_exact_p(10, 0) < 0.005


def test_comparative_benchmark_with_peer_retention_audit():
    tasks, _ = build_v11_benchmark_suite(seed=99)
    tok = VincentNeutralTokenizer.train(["Net PnL profit factor sharpe ratio"], num_merges=24)
    g = torch.Generator().manual_seed(5)
    peers = [
        SimpleNamespace(
            repo=f"peer/p{i}",
            revision=f"{i:040x}",
            kind="matrix_proj",
            quant_format="F32",
            tensors={"weight": torch.randn(10, 12, generator=g) * 0.2},
            source_hashes={"w": "a" * 64},
            rights={"resolution_category": "FIXTURE"},
        )
        for i in range(4)
    ]
    model, _ = build_vincent_native_model(
        peers, vocab_size=tok.vocab_size, d_model=16, num_heads=2, kv_latent_dim=8, num_layers=2, max_seq_len=64
    )
    probe_x = torch.randint(0, tok.vocab_size, (2, 10), generator=g)
    probe_y = probe_x.clone()
    probe_y[:, :2] = -100

    base_rep = run_v11_benchmark("baseline_empty", lambda _: "no answer", tasks=tasks)
    cand_rep = run_v11_benchmark(
        "candidate_oracle",
        _oracle_for(tasks),
        tasks=tasks,
        model=model,
        probe_ids=probe_x,
        probe_labels=probe_y,
    )
    assert base_rep["overall"]["rate"] == 0.0
    assert cand_rep["overall"]["rate"] == 1.0
    assert cand_rep["peer_retention"]["peer_retention_passed"] is True

    cmp = compare_v11_models(base_rep, cand_rep)
    assert cmp["paired"]["wins"] == len(tasks) - len(cand_rep["unscored_tasks"]) and cmp["paired"]["regressions"] == 0
    assert cmp["paired"]["mcnemar_exact_p"] == round(2 ** (1 - cmp["paired"]["wins"]), 6)
    assert cmp["gates"]["phase_1_trading_accepted"] is True
    assert cand_rep["unscored_tasks"]
    assert cmp["gates"]["phase_2_general_accepted"] is False


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")

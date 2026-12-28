"""Regression, security, quota, loader-compatibility, and recovery tests for frontier dataset pipeline."""
from __future__ import annotations

import json
import random
from pathlib import Path

from vincent.datafactory.frontier_pipeline import (
    FRONTIER_DOMAINS,
    FrontierDatasetPipeline,
    LOCAL_GENERATORS,
    audit_frontier_directory,
    generate_deepseek_frontier_examples,
    load_frontier_examples,
    normalize_frontier_record,
    verify_and_repair_example,
    verify_example,
)
from vincent.external_coding.quota import DailyTokenLedger, ProviderTelemetry


def test_all_six_frontier_domains_generate_and_verify() -> None:
    rng = random.Random(42)
    for i, dom in enumerate(FRONTIER_DOMAINS):
        ex = LOCAL_GENERATORS[dom](rng, i + 10)
        ok, rec, status = verify_and_repair_example(ex)
        assert ok, f"{dom} failed: {status}"
        assert rec["domain"] == dom
        assert rec["verification"]["status"] == "PASS"
        assert rec["verifier"] == "sandboxed_python"
        assert len(rec["response"]) >= 80


def test_loader_compatibility_across_all_schemas(tmp_path: Path) -> None:
    # Batch 1-20 schema
    b1 = {
        "id": "frontier-v1-001",
        "domain": "maths",
        "task": "math_mod",
        "prompt": "Compute modular recurrence trace of matrix M^10 mod 1009 using Cayley-Hamilton.",
        "response": "By Cayley-Hamilton the recurrence is linear mod 1009. Final answer: 42.",
        "answer": 42,
        "verifier": "exact_crosscheck",
        "provenance": {"source": "synthetic"},
    }
    # Batch 21-40 schema
    b25 = {
        "id": "b25_001",
        "domain": "olympiad_math",
        "topic": "lte",
        "prompt": "Find v_11(34^(11^4)-1)+v_5(76^(5^3)-1)-v_2(17^(2^7)-1) using Lifting The Exponent Lemma.",
        "solution": "LTE: 5+5-11=-1.",
        "answer": "-1",
        "verified": True,
    }
    # Batch 41-60 Claude academic schema
    b41 = {
        "id": "MATH-0001",
        "domain": "computer science and programming",
        "topic": "graph algorithms",
        "template": "max_flow",
        "difficulty": "advanced",
        "problem": "Compute the maximum s-t flow in the given directed capacitated network with 8 vertices.",
        "solution": "Using Edmonds-Karp augmenting paths we saturate the min-cut of capacity 19 across edges.",
        "final_answer": "19",
        "verification": {"method": "Edmonds-Karp", "code": "result=19", "expected": 19},
    }
    (tmp_path / "batch_1.jsonl").write_text(json.dumps(b1) + "\n", encoding="utf-8")
    (tmp_path / "batch_25.jsonl").write_text(json.dumps(b25) + "\n", encoding="utf-8")
    (tmp_path / "batch_41.jsonl").write_text(json.dumps(b41) + "\n", encoding="utf-8")

    loaded = load_frontier_examples(tmp_path)
    assert len(loaded) == 3
    assert [r["domain"] for r in loaded] == ["mathematics", "mathematics", "coding"]
    assert all(r["prompt"] and r["response"] and r["answer"] is not None for r in loaded)
    assert all(r["verified"] is True for r in loaded)

    audit = audit_frontier_directory(tmp_path)
    assert audit["total_examples"] == 3
    assert audit["exact_duplicates"] == 0
    assert audit["empty_answers"] == 0


def test_sandbox_blocks_network_credentials_filesystem_and_eval() -> None:
    rng = random.Random(7)
    valid = LOCAL_GENERATORS["mathematics"](rng, 0)

    malicious_verifiers = [
        ("import socket; socket.socket(); print(1)", "FORBIDDEN_IMPORT"),
        ("import os; print(os.environ.get('INFERAFT_API_KEY'))", "FORBIDDEN_IMPORT"),
        ("open('/etc/passwd').read(); print(1)", "FORBIDDEN_SYMBOL"),
        ("eval('1+1'); print(1)", "FORBIDDEN_SYMBOL"),
        ("print((1).__class__.__bases__)", "FORBIDDEN_ATTR"),
    ]
    for code, expected_prefix in malicious_verifiers:
        res = verify_example(dict(valid, verifier_code=code))
        assert not res.passed and expected_prefix in res.reason, f"Expected {expected_prefix}, got {res.reason}"

    # Infinite loop must time out cleanly.
    timeout_res = verify_example(dict(valid, verifier_code="while True: pass"), timeout_seconds=1.0)
    assert not timeout_res.passed and "VERIFIER_TIMEOUT" in timeout_res.reason


def test_difficulty_and_diversity_gates_reject_elementary_and_repetitive() -> None:
    rng = random.Random(9)
    valid = LOCAL_GENERATORS["mathematics"](rng, 0)

    # Elementary prompt rejected
    elem = dict(valid, prompt="What is 2 + 2?", answer=4)
    res1 = verify_example(elem)
    assert not res1.passed and res1.reason in ("PROMPT_TOO_SHORT", "ELEMENTARY_PROMPT")

    elem_long = dict(valid, prompt="Compute 2 + 2                                        ")
    res1b = verify_example(elem_long)
    assert not res1b.passed and res1b.reason == "ELEMENTARY_PROMPT"

    # Repetitive low-vocabulary solution rejected
    rep = dict(valid, response="repeat " * 20 + f"Final answer: {valid['answer']}.")
    res2 = verify_example(rep)
    assert not res2.passed and res2.reason == "REPETITIVE_SOLUTION"

    # Structural duplicate limit enforced
    p = FrontierDatasetPipeline(
        Path(f"/tmp/test_div_{random.randint(1000, 999999)}"),
        start_batch=61,
        batch_size=10,
        allow_structural_reuse_limit=2,
    )
    try:
        cands = [LOCAL_GENERATORS["logical_reasoning"](random.Random(i), 1) for i in range(5)]
        res = p.ingest_candidates(cands)
        assert res["accepted"] == 2 and res["rejected"] == 3
        assert p.state["rejection_counts"]["STRUCTURAL_DUPLICATE"] == 3
    finally:
        p.close()


def test_preserves_batches_1_to_60_and_prevents_overwrite(tmp_path: Path) -> None:
    # Pre-create batch_60.jsonl and batch_61.jsonl; pipeline must preserve them and write batch_62.jsonl.
    sentinel_60 = '{"id":"CLAUDE-60"}\n'
    sentinel_61 = '{"id":"EXISTING-61"}\n'
    (tmp_path / "batch_60.jsonl").write_text(sentinel_60, encoding="utf-8")
    (tmp_path / "batch_61.jsonl").write_text(sentinel_61, encoding="utf-8")

    p1 = FrontierDatasetPipeline(tmp_path, start_batch=61, batch_size=6, target_total=100)
    assert p1.state["next_batch_number"] == 62

    # Partial crash + resume
    r1 = p1.generate_local_batch(4, seed=200)
    assert r1["accepted"] == 4 and r1["partial_count"] == 4
    p1.close()

    p2 = FrontierDatasetPipeline(tmp_path, start_batch=61, batch_size=6, target_total=100)
    r2 = p2.generate_local_batch(2, seed=200)
    assert r2["accepted"] == 2
    assert r2["batches_finalized"] == ["batch_62.jsonl"]
    assert p2.state["next_batch_number"] == 63
    p2.close()

    assert (tmp_path / "batch_60.jsonl").read_text(encoding="utf-8") == sentinel_60
    assert (tmp_path / "batch_61.jsonl").read_text(encoding="utf-8") == sentinel_61
    assert len((tmp_path / "batch_62.jsonl").read_text(encoding="utf-8").splitlines()) == 6


def test_confirmed_surplus_quota_enforcement(tmp_path: Path) -> None:
    ledger = DailyTokenLedger(tmp_path / "quota")
    called = {"n": 0}

    def fake_transport(url, payload, key, timeout):
        called["n"] += 1
        return {"choices": [{"message": {"content": json.dumps({"examples": []})}}], "usage": {"prompt_tokens": 10, "completion_tokens": 10}}

    # 1. Local accounting only (no provider telemetry) -> fail closed as skipped_unconfirmed_surplus.
    ex1, meta1 = generate_deepseek_frontier_examples(
        domain="mathematics",
        count=4,
        api_key="test-key",
        quota_ledger=ledger,
        transport=fake_transport,
    )
    assert ex1 == [] and meta1["status"] == "skipped_unconfirmed_surplus" and called["n"] == 0

    # 2. Provider telemetry confirms <= 5M remaining (autonomous coding allocation) -> skipped_quota_reserve.
    r = ledger.reserve(1000, run_id="coding-1", task_id="t1")
    ledger.reconcile(
        r,
        prompt_tokens=500,
        completion_tokens=500,
        telemetry=ProviderTelemetry(limit_tokens=5_000_000, remaining_tokens=4_500_000),
    )
    ex2, meta2 = generate_deepseek_frontier_examples(
        domain="mathematics",
        count=4,
        api_key="test-key",
        quota_ledger=ledger,
        autonomous_coding_daily_alloc=5_000_000,
        autonomous_coding_5h_alloc=2_000_000,
        transport=fake_transport,
    )
    assert ex2 == [] and meta2["status"] == "skipped_quota_reserve" and called["n"] == 0

    # 3. Provider telemetry confirms genuine surplus above 5M/day & 2M/5h -> allowed.
    ledger2 = DailyTokenLedger(
        tmp_path / "quota_surplus",
        daily_allowance=6_000_000,
        vincent_cap=6_000_000,
        rolling_5h_cap=3_000_000,
    )
    r2 = ledger2.reserve(1000, run_id="coding-2", task_id="t2")
    ledger2.reconcile(
        r2,
        prompt_tokens=500,
        completion_tokens=500,
        telemetry=ProviderTelemetry(limit_tokens=6_000_000, remaining_tokens=5_900_000),
    )
    ex3, meta3 = generate_deepseek_frontier_examples(
        domain="mathematics",
        count=4,
        api_key="test-key",
        quota_ledger=ledger2,
        autonomous_coding_daily_alloc=5_000_000,
        autonomous_coding_5h_alloc=2_000_000,
        transport=fake_transport,
    )
    assert meta3["status"] == "ok" and called["n"] == 1

"""Regression, negative verification, and recovery tests for frontier dataset pipeline."""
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
    verify_and_repair_example,
    verify_example,
)
from vincent.external_coding.quota import DailyTokenLedger


def test_all_six_frontier_domains_generate_and_verify() -> None:
    rng = random.Random(42)
    for i, dom in enumerate(FRONTIER_DOMAINS):
        ex = LOCAL_GENERATORS[dom](rng, i + 10)
        ok, rec, status = verify_and_repair_example(ex)
        assert ok, f"{dom} failed: {status}"
        assert rec["domain"] == dom
        assert rec["verification"]["status"] == "PASS"
        assert rec["verifier"] == "executable_python"
        assert len(rec["response"]) >= 60


def test_negative_verification_rejects_unverified_and_tampered() -> None:
    rng = random.Random(7)
    valid = LOCAL_GENERATORS["mathematics"](rng, 0)

    # 1. Model agreement alone without executable verifier must be rejected.
    no_exec = dict(valid)
    no_exec.pop("verifier_code", None)
    no_exec["model_agreed"] = True
    res = verify_example(no_exec)
    assert not res.passed and res.reason == "NO_EXECUTABLE_VERIFIER"

    # 2. Wrong answer must be rejected even if verifier_code runs.
    wrong_ans = dict(valid, answer=-999999)
    res2 = verify_example(wrong_ans)
    assert not res2.passed and res2.reason == "ANSWER_MISMATCH"

    # 3. Terse/low-depth solution must be rejected.
    terse = dict(valid, response="42. Final answer: 42.")
    res3 = verify_example(terse)
    assert not res3.passed and res3.reason == "LOW_DEPTH_SOLUTION"

    # 4. Forbidden verifier token must be blocked.
    unsafe = dict(valid, verifier_code="import subprocess; print(1)")
    res4 = verify_example(unsafe)
    assert not res4.passed and "FORBIDDEN_VERIFIER_TOKEN" in res4.reason

    # 5. Debugging example with identical buggy and fixed code must be rejected.
    dbg = LOCAL_GENERATORS["debugging"](rng, 0)
    bad_dbg = dict(dbg, fixed_code=dbg["buggy_code"])
    res5 = verify_example(bad_dbg)
    assert not res5.passed and res5.reason == "DEBUGGING_MISSING_DIFF"


def test_auto_repair_fixes_missing_marker_and_uses_repair_callback() -> None:
    rng = random.Random(11)
    ex = LOCAL_GENERATORS["neural_architecture"](rng, 0)
    # Strip Final answer marker -> deterministic repair restores it.
    no_marker = dict(ex, response="Detailed derivation of GQA KV cache bytes and SwiGLU parameters exceeding sixty chars.")
    ok, rec, _ = verify_and_repair_example(no_marker)
    assert ok and "Final answer:" in rec["response"]

    # Corrupt answer + response -> repair_fn fixes it and re-verifies.
    broken = dict(ex, answer="WRONG", response="Detailed derivation of GQA KV cache bytes and SwiGLU parameters. Final answer: WRONG.")
    ok2, rec2, status2 = verify_and_repair_example(
        broken,
        repair_fn=lambda cand, _res: dict(ex),
    )
    assert ok2 and status2 == "PASS"


def test_resumable_batch_finalization_and_dedupe(tmp_path: Path) -> None:
    # Use batch_size=10 to test partial checkpointing, crash recovery, and manifest creation.
    p1 = FrontierDatasetPipeline(tmp_path / "out", start_batch=41, batch_size=10, target_total=100)
    r1 = p1.generate_local_batch(6, seed=100)
    assert r1["accepted"] == 6
    assert r1["partial_count"] == 6
    assert (tmp_path / "out/batch_41.partial.jsonl").exists()
    assert not (tmp_path / "out/batch_41.jsonl").exists()
    p1.close()

    # Simulate restart/resume.
    p2 = FrontierDatasetPipeline(tmp_path / "out", start_batch=41, batch_size=10, target_total=100)
    r2 = p2.generate_local_batch(4, seed=100)
    assert r2["accepted"] == 4
    assert r2["batches_finalized"] == ["batch_41.jsonl"]
    assert r2["next_batch_number"] == 42
    assert not (tmp_path / "out/batch_41.partial.jsonl").exists()

    lines = (tmp_path / "out/batch_41.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 10
    manifest = json.loads((tmp_path / "out/verification_manifest.json").read_text(encoding="utf-8"))
    assert manifest["total"] == 10
    assert manifest["batches"][0]["file"] == "batch_41.jsonl"

    # Re-ingesting an existing prompt must be rejected as EXACT_DUPLICATE.
    dup_rec = json.loads(lines[0])
    r3 = p2.ingest_candidates([dup_rec])
    assert r3["accepted"] == 0 and r3["rejected"] == 1
    assert p2.state["rejection_counts"]["EXACT_DUPLICATE"] == 1
    p2.close()

    audit = audit_frontier_directory(tmp_path / "out")
    assert audit["total_examples"] == 10
    assert audit["exact_duplicates"] == 0
    assert audit["short_solutions"] == 0


def test_deepseek_frontier_respects_shared_quota_ledger(tmp_path: Path) -> None:
    ledger = DailyTokenLedger(tmp_path / "quota")
    # Exhaust rolling 5h window close to cap so autonomous coding reserve is protected.
    res = ledger.reserve(1_600_000, run_id="coding-1", task_id="t1")
    ledger.reconcile(res, prompt_tokens=1_000_000, completion_tokens=600_000)

    called = {"n": 0}

    def fake_transport(url, payload, key, timeout):
        called["n"] += 1
        return {"choices": [{"message": {"content": "{}"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 10}}

    examples, meta = generate_deepseek_frontier_examples(
        domain="mathematics",
        count=4,
        api_key="test-key",
        quota_ledger=ledger,
        autonomous_coding_reserve=1_000_000,
        rolling_5h_reserve=500_000,
        transport=fake_transport,
    )
    assert examples == []
    assert meta["status"] == "skipped_quota_reserve"
    assert called["n"] == 0

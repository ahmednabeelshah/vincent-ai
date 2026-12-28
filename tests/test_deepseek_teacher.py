"""DeepSeek teacher lane tests: bounds, token receipt, fail-open."""
from __future__ import annotations

import json

from vincent.optimization_engine.deepseek_teacher import (
    generate_teacher_batch,
    validate_teacher_payload,
)


def test_validate_bounds_and_texts() -> None:
    out = validate_teacher_payload(
        {
            "candidates": [{"lr": 1.0, "kl_weight": 999, "margin_weight": 0, "max_grad_norm": 9}],
            "training_texts": ["  short   reasoning text here  ", "x"],
        }
    )
    cand = out["candidates"][0]
    assert cand["lr"] == 2e-5 and cand["kl_weight"] == 64.0
    assert cand["margin_weight"] == 1.0 and cand["max_grad_norm"] == 1.0
    assert out["training_texts"] == ["short reasoning text here"]


def test_generate_with_fake_transport_records_tokens() -> None:
    def fake(url, payload, key, timeout):
        assert payload["model"] == "deepseek-v4.1-flash"
        assert key == "test-key"
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "candidates": [{"lr": 1e-6, "kl_weight": 8, "margin_weight": 16}],
                                "training_texts": ["Water is H2O and boils at 100C at sea level."],
                            }
                        )
                    }
                }
            ],
            "usage": {"total_tokens": 123, "prompt_tokens": 100, "completion_tokens": 23},
        }

    rec = generate_teacher_batch("ctx", [], api_key="test-key", transport=fake)
    assert rec["status"] == "ok"
    assert rec["tokens_used"] == 123
    assert len(rec["candidates"]) == 1 and len(rec["training_texts"]) == 1


def test_retry_recovers_from_transient_failure() -> None:
    calls = {"n": 0}

    def flaky(url, payload, key, timeout):
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("429 rate limited")
        return {
            "choices": [{"message": {"content": json.dumps({"candidates": [], "training_texts": []})}}],
            "usage": {"total_tokens": 10},
        }

    rec = generate_teacher_batch("ctx", [], api_key="k", transport=flaky)
    assert rec["status"] == "ok" and rec["attempts"] == 3


def test_fail_open_without_key_and_on_error() -> None:
    assert generate_teacher_batch("ctx", [], api_key="")["status"] == "skipped_no_api_key"

    def boom(url, payload, key, timeout):
        raise RuntimeError("network down")

    rec = generate_teacher_batch("ctx", [], api_key="k", transport=boom)
    assert rec["status"] == "error" and rec["candidates"] == []


def test_salvage_truncated_json_prevents_zero_texts() -> None:
    truncated = (
        '{"training_texts": ['
        '"Prove sqrt(2) is irrational by infinite descent on p^2=2q^2. Final answer: irrational.", '
        '"Use CRT on x=1 mod 3 and x=2 mod 5 to get x=7 mod 15. Final answer: 7."'
        '], "candidates": [{"lr": 1e-6, "kl_weight": 8, "margin_weight": 16}, {"lr": 2e-'
    )

    def trunc_transport(url, payload, key, timeout):
        return {
            "choices": [{"message": {"content": truncated}}],
            "usage": {"total_tokens": 500, "prompt_tokens": 100, "completion_tokens": 400},
        }

    rec = generate_teacher_batch("ctx", [], api_key="k", transport=trunc_transport)
    assert rec["status"] == "ok"
    assert rec["salvaged_from_truncated_json"] is True
    assert len(rec["training_texts"]) == 2
    assert len(rec["candidates"]) == 1


def test_dict_training_texts_and_zero_text_fallback() -> None:
    out = validate_teacher_payload(
        {
            "texts": [
                {"prompt": "Compute 12^2 mod 7.", "solution": "144 = 20*7 + 4.", "answer": 4}
            ]
        }
    )
    assert len(out["training_texts"]) == 1
    assert "Final answer: 4" in out["training_texts"][0]

    calls = {"n": 0}

    def zero_then_text(url, payload, key, timeout):
        calls["n"] += 1
        if calls["n"] == 1:
            return {
                "choices": [{"message": {"content": json.dumps({"candidates": [{"lr": 1e-6}], "training_texts": []})}}],
                "usage": {"total_tokens": 200, "prompt_tokens": 100, "completion_tokens": 100},
            }
        return {
            "choices": [{"message": {"content": json.dumps({"training_texts": ["Solve x^2=1 mod 15 -> 1,4,11,14. Final answer: 4 roots."]})}}],
            "usage": {"total_tokens": 150, "prompt_tokens": 50, "completion_tokens": 100},
        }

    rec = generate_teacher_batch("ctx", [], api_key="k", transport=zero_then_text)
    assert rec["status"] == "ok"
    assert rec["text_fallback_used"] is True
    assert len(rec["training_texts"]) == 1
    assert rec["tokens_used"] == 350


def test_teacher_respects_shared_quota_reserve(tmp_path) -> None:
    from vincent.external_coding.quota import DailyTokenLedger

    ledger = DailyTokenLedger(tmp_path, daily_allowance=50_000, vincent_cap=50_000, rolling_5h_cap=50_000)
    called = {"n": 0}

    def transport(url, payload, key, timeout):
        called["n"] += 1
        return {"choices": [{"message": {"content": "{}"}}], "usage": {"total_tokens": 10}}

    rec = generate_teacher_batch(
        "ctx",
        [],
        api_key="k",
        transport=transport,
        quota_ledger=ledger,
        autonomous_coding_reserve=45_000,
    )
    assert rec["status"] == "skipped_quota_reserve"
    assert called["n"] == 0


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

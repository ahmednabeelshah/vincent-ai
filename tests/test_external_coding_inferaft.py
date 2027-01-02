"""Comprehensive offline tests for Inferaft integration, quota ledger, and fallback routing."""
from __future__ import annotations

import concurrent.futures
import io
import json
import os
import subprocess
import tempfile
import unittest
import urllib.error
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from vincent.external_coding import (
    AuthenticationError,
    CodingEngineError,
    ConfigurationError,
    ContextWindowError,
    DailyTokenLedger,
    FallbackCodingClient,
    FreeOpenAICompatClient,
    INFERAFT_BASE_URL,
    INFERAFT_CONTEXT_WINDOW,
    INFERAFT_DAILY_FREE_ALLOWANCE,
    INFERAFT_DEFAULT_VINCENT_CAP,
    INFERAFT_MAX_OUTPUT_TOKENS,
    INFERAFT_MODEL,
    INFERAFT_PERSONAL_RESERVE,
    InferaftClient,
    ProviderError,
    ProviderTelemetry,
    QuotaExceededError,
    REASONING_PROFILES,
    SAFE_READONLY_TOOLS,
    SafeToolExecutor,
    build_default_coding_client,
    optimize_context_messages,
    parse_quota_headers,
    parse_sse_stream,
    standing,
)
from vincent.external_coding.client import ModelResponse, TemporaryProviderUnavailableError
from vincent.external_coding.worker import (
    command_claim,
    command_quota_status,
    command_record,
)


def _fake_http_response(body: dict | list, *, status: int = 200, headers: dict | None = None):
    raw = json.dumps(body).encode("utf-8")
    resp = MagicMock()
    resp.status = status
    resp.headers = headers or {"Content-Type": "application/json"}
    resp.read.return_value = raw
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


def _fake_sse_response(chunks: list[str], *, status: int = 200, headers: dict | None = None):
    data = [c.encode("utf-8") for c in chunks]
    resp = MagicMock()
    resp.status = status
    resp.headers = headers or {"Content-Type": "text/event-stream"}
    resp.__iter__.return_value = iter(data)
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


def _fake_http_error(code: int, body: dict | str, headers: dict | None = None):
    raw = body if isinstance(body, str) else json.dumps(body)
    return urllib.error.HTTPError(
        url=INFERAFT_BASE_URL + "/chat/completions",
        code=code,
        msg="err",
        hdrs=headers or {},
        fp=io.BytesIO(raw.encode("utf-8")),
    )


class DailyTokenLedgerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.state = Path(self.tmp.name)
        self.now = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc).timestamp()

    def _ledger(self, **kwargs):
        return DailyTokenLedger(self.state, clock=lambda: self.now, **kwargs)

    def test_defaults_enforce_3m_vincent_cap_and_2m_personal_reserve(self):
        led = self._ledger()
        snap = led.snapshot()
        self.assertEqual(snap["daily_allowance"], 5_000_000)
        self.assertEqual(snap["vincent_cap"], 5_000_000)
        self.assertEqual(snap["personal_reserve"], 0)
        self.assertEqual(snap["rolling_5h_cap"], 2_000_000)
        self.assertEqual(snap["safe_remaining_tokens"], 2_000_000)
        # Adaptive budget scales above 100K for complex tasks with no fixed ceiling.
        self.assertGreater(led.adaptive_cycle_budget(complexity=2.5), 100_000)
        self.assertLessEqual(led.adaptive_cycle_budget(complexity=10.0), 2_000_000)

    def test_rolling_5h_window_enforces_cap_and_recovers(self):
        t = [1_798_200_000.0]
        led = DailyTokenLedger(self.state, clock=lambda: t[0])
        r = led.reserve(1_900_000, run_id="burst-1")
        led.reconcile(r, prompt_tokens=1_000_000, completion_tokens=900_000)
        self.assertEqual(led.snapshot()["rolling_5h_used_tokens"], 1_900_000)
        self.assertEqual(led.snapshot()["safe_remaining_tokens"], 100_000)
        with self.assertRaises(QuotaExceededError):
            led.reserve(200_000, run_id="burst-2")
        # Advance 5h + 1s: rolling window releases, 5M/day cap leaves 2M/5h available.
        t[0] += 5 * 3600 + 1
        snap = led.snapshot()
        self.assertEqual(snap["rolling_5h_used_tokens"], 0)
        self.assertEqual(snap["safe_remaining_tokens"], 2_000_000)

    def test_midnight_rollover_preserves_rolling_5h_and_reservations(self):
        # 2026-12-24T23:00:00Z
        before_midnight = 1_798_153_200.0
        t = [before_midnight]
        led = DailyTokenLedger(self.state, clock=lambda: t[0])
        # Completed usage 1h before midnight
        r1 = led.reserve(600_000, run_id="late-run")
        led.reconcile(r1, prompt_tokens=400_000, completion_tokens=200_000)
        # Active reservation expiring AFTER midnight
        r_active = led.reserve(100_000, run_id="cross-midnight")
        # Stale reservation expiring BEFORE check after midnight
        r_stale = led.reserve(50_000, run_id="stale-pre-midnight")
        # Manually age r_stale expiration inside file to just after midnight
        data = json.loads((self.state / "inferaft-quota.json").read_text(encoding="utf-8"))
        data["reservations"][r_stale.reservation_id]["expires_at"] = before_midnight + 1800
        data["reservations"][r_active.reservation_id]["expires_at"] = before_midnight + 7200
        (self.state / "inferaft-quota.json").write_text(json.dumps(data), encoding="utf-8")

        # Advance to 2026-12-25T00:30:00Z (90m later: inside 5h window)
        t[0] = before_midnight + 5400
        snap = led.snapshot()
        self.assertEqual(snap["date_utc"], "2026-12-25")
        self.assertEqual(snap["expired_uncertain_tokens"], 50_000)
        self.assertEqual(snap["active_reserved_tokens"], 100_000)
        # 600k completed + 50k reclaimed uncertain remain inside rolling 5h window
        self.assertEqual(snap["rolling_5h_used_tokens"], 650_000)
        self.assertEqual(snap["safe_remaining_tokens"], 2_000_000 - 650_000 - 100_000)

    def test_historical_v1_migration_does_not_undercount_rolling_5h(self):
        now = 1_798_200_000.0
        legacy = {
            "schema_version": 1,
            "provider": "inferaft",
            "date_utc": "2026-12-25",
            "reset_at_epoch": 1_798_243_200,
            "vincent_used_tokens": 800_000,
            "vincent_prompt_tokens": 500_000,
            "vincent_completion_tokens": 300_000,
            "external_used_tokens": 0,
            "expired_uncertain_tokens": 0,
            "request_count": 4,
            "billing_blocked": False,
            "reservations": {},
            "last_updated_at": now - 600,
        }
        (self.state / "inferaft-quota.json").write_text(json.dumps(legacy), encoding="utf-8")
        led = DailyTokenLedger(self.state, clock=lambda: now)
        snap = led.snapshot()
        self.assertEqual(snap["rolling_5h_used_tokens"], 800_000)
        self.assertEqual(snap["safe_remaining_tokens"], 1_200_000)

    def test_malformed_rolling_records_fail_closed(self):
        now = 1_798_200_000.0
        for bad_events in (
            "not-a-list",
            [[now]],
            [[now, -5]],
            [[now, True]],
            [["bad-ts", 100]],
        ):
            payload = {
                "schema_version": 2,
                "provider": "inferaft",
                "date_utc": "2026-12-25",
                "vincent_used_tokens": 0,
                "vincent_prompt_tokens": 0,
                "vincent_completion_tokens": 0,
                "external_used_tokens": 0,
                "expired_uncertain_tokens": 0,
                "request_count": 0,
                "billing_blocked": False,
                "reservations": {},
                "rolling_events": bad_events,
            }
            (self.state / "inferaft-quota.json").write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(QuotaExceededError) as ctx:
                DailyTokenLedger(self.state, clock=lambda: now).snapshot()
            self.assertEqual(ctx.exception.code, "QUOTA_STATE_UNAVAILABLE")

    def test_claim_enforces_15m_deepseek_cadence_zero_tokens(self):
        import argparse
        import time as _time
        from vincent.external_coding import worker
        now = _time.time()
        led = DailyTokenLedger(self.state)
        r = led.reserve(100, run_id="seed")
        led.reconcile(r, failed_before_send=True)
        (self.state / "journal.json").write_text(
            json.dumps({"schema_version": 1, "entries": {}, "active": None, "last_deepseek_claim_at": now - 120}),
            encoding="utf-8",
        )
        (self.state / "queue.json").write_text(
            json.dumps({"schema_version": 1, "tasks": [{"task_id": "t-cadence", "status": "QUEUED"}]}),
            encoding="utf-8",
        )
        args = argparse.Namespace(state_dir=str(self.state), run_id="run-too-soon", lease_seconds=900)
        with patch.dict("os.environ", {"GITHUB_OUTPUT": "", "VINCENT_DEEPSEEK_MIN_INTERVAL_SECONDS": "900"}):
            rc = worker.command_claim(args)
        self.assertEqual(rc, 0)
        j = json.loads((self.state / "journal.json").read_text(encoding="utf-8"))
        self.assertIsNone(j["active"])

    def test_inferaft_client_enforces_cycle_token_budget(self):
        client = InferaftClient(api_key="test-key", ledger=self._ledger())
        client.cycle_token_budget = 500
        client.cycle_tokens_used = 450
        with self.assertRaises(QuotaExceededError) as ctx:
            client._post_with_compat_and_backoff(
                {"model": "deepseek-v4.1-flash", "messages": []},
                timeout=5.0,
                stream=False,
                estimated_tokens=100,
                deadline=None,
            )
        self.assertEqual(ctx.exception.code, "CYCLE_BUDGET_REACHED")

    def test_rejects_cap_plus_reserve_exceeding_allowance(self):
        with self.assertRaises(ValueError):
            DailyTokenLedger(self.state, daily_allowance=5_000_000, vincent_cap=3_500_000, personal_reserve=2_000_000)

    def test_quota_exhaustion_blocks_further_reservations(self):
        led = self._ledger(daily_allowance=500, vincent_cap=300, personal_reserve=200)
        r1 = led.reserve(250, run_id="r1", task_id="t1")
        led.reconcile(r1, prompt_tokens=150, completion_tokens=100)
        self.assertEqual(led.snapshot()["safe_remaining_tokens"], 50)
        with self.assertRaises(QuotaExceededError) as ctx:
            led.reserve(100, run_id="r2", task_id="t2")
        self.assertEqual(ctx.exception.code, "QUOTA_OR_RATE_LIMIT")
        self.assertTrue(ctx.exception.retry_eligible)

    def test_automatic_utc_midnight_reset(self):
        led = self._ledger(daily_allowance=500, vincent_cap=300, personal_reserve=200)
        r1 = led.reserve(300, run_id="r1", task_id="t1")
        led.reconcile(r1, prompt_tokens=200, completion_tokens=100)
        self.assertEqual(led.snapshot()["safe_remaining_tokens"], 0)
        # Advance across 00:00 UTC
        self.now = datetime(2026, 12, 25, 0, 0, 1, tzinfo=timezone.utc).timestamp()
        snap = led.snapshot()
        self.assertEqual(snap["date_utc"], "2026-12-25")
        self.assertEqual(snap["vincent_used_tokens"], 0)
        self.assertEqual(snap["safe_remaining_tokens"], 300)
        # Fresh reservation works after reset
        r2 = led.reserve(200, run_id="r2", task_id="t2")
        self.assertEqual(r2.date_utc, "2026-12-25")

    def test_shared_external_usage_telemetry_protects_personal_reserve(self):
        led = self._ledger(daily_allowance=5_000_000, vincent_cap=3_000_000, personal_reserve=2_000_000)
        r1 = led.reserve(10_000, run_id="r1", task_id="t1")
        # Suppose external personal usage already consumed 2.5M tokens -> remaining 2.5M
        telemetry = parse_quota_headers(
            {"X-RateLimit-Limit-Tokens": "5000000", "X-RateLimit-Remaining-Tokens": "2500000"},
            now=self.now,
        )
        res = led.reconcile(r1, prompt_tokens=5_000, completion_tokens=5_000, telemetry=telemetry)
        self.assertEqual(res["external_used_tokens"], 2_490_000)
        # Safe remaining = 2.5M - 2M personal reserve = 500k
        self.assertEqual(res["safe_remaining_tokens"], 500_000)
        with self.assertRaises(QuotaExceededError):
            led.reserve(600_000, run_id="r2", task_id="t2")

    def test_malformed_telemetry_and_corrupt_ledger_fail_closed(self):
        led = self._ledger()
        r1 = led.reserve(100)
        bad_tel = parse_quota_headers({"X-RateLimit-Remaining-Tokens": "not-a-number"}, now=self.now)
        self.assertTrue(bad_tel.header_malformed)
        led.reconcile(r1, prompt_tokens=50, completion_tokens=50, telemetry=bad_tel)
        with self.assertRaises(QuotaExceededError) as ctx:
            led.reserve(10)
        self.assertEqual(ctx.exception.code, "QUOTA_UNKNOWN_FAIL_CLOSED")

        # Corrupt ledger file directly
        led.path.write_text("{corrupt json", encoding="utf-8")
        with self.assertRaises(QuotaExceededError) as ctx2:
            led.reserve(10)
        self.assertEqual(ctx2.exception.code, "QUOTA_STATE_UNAVAILABLE")

    def test_expired_reservation_charged_conservatively(self):
        led = self._ledger(daily_allowance=500, vincent_cap=300, personal_reserve=200, reservation_ttl_seconds=60)
        led.reserve(120, run_id="crash", task_id="t1")
        self.now += 120
        snap = led.snapshot()
        self.assertEqual(snap["expired_uncertain_tokens"], 120)
        self.assertEqual(snap["vincent_used_tokens"], 120)
        self.assertEqual(snap["active_reserved_tokens"], 0)
        self.assertEqual(snap["safe_remaining_tokens"], 180)

    def test_concurrent_reservations_never_overcommit(self):
        led = self._ledger(daily_allowance=500, vincent_cap=300, personal_reserve=200)

        def attempt(i: int) -> bool:
            try:
                led.reserve(100, run_id=f"c{i}", task_id="t")
                return True
            except QuotaExceededError:
                return False

        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
            outcomes = list(pool.map(attempt, range(10)))
        self.assertEqual(sum(outcomes), 3)
        self.assertEqual(led.snapshot()["active_reserved_tokens"], 300)
        self.assertEqual(led.snapshot()["safe_remaining_tokens"], 0)

    def test_billing_block_persists_across_midnight_reset(self):
        led = self._ledger()
        led.record_billing_block()
        with self.assertRaises(QuotaExceededError) as ctx:
            led.reserve(10)
        self.assertEqual(ctx.exception.code, "BILLING_REQUIRED")
        self.now = datetime(2026, 12, 25, 1, 0, 0, tzinfo=timezone.utc).timestamp()
        self.assertTrue(led.snapshot()["billing_blocked"])
        self.assertEqual(led.snapshot()["safe_remaining_tokens"], 0)

    def test_merge_snapshot_never_reduces_usage(self):
        led = self._ledger()
        r1 = led.reserve(1000)
        led.reconcile(r1, prompt_tokens=600, completion_tokens=400)
        state_copy = json.loads(led.path.read_text(encoding="utf-8"))
        # Simulate another worker reporting higher usage
        state_copy["vincent_used_tokens"] = 5000
        state_copy["request_count"] = 3
        merged = led.merge_snapshot(state_copy)
        self.assertEqual(merged["vincent_used_tokens"], 5000)
        self.assertEqual(merged["request_count"], 3)
        # Smaller snapshot must not roll back usage
        state_copy["vincent_used_tokens"] = 100
        merged2 = led.merge_snapshot(state_copy)
        self.assertEqual(merged2["vincent_used_tokens"], 5000)


class InferaftClientTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.state = Path(self.tmp.name)

    def test_constants_match_verified_provider_spec(self):
        self.assertEqual(INFERAFT_BASE_URL, "https://inferaft.com/v1")
        self.assertEqual(INFERAFT_MODEL, "deepseek-v4.1-flash")
        self.assertEqual(INFERAFT_CONTEXT_WINDOW, 1_048_560)
        self.assertEqual(INFERAFT_MAX_OUTPUT_TOKENS, 393_216)
        self.assertEqual(INFERAFT_DAILY_FREE_ALLOWANCE, 5_000_000)
        self.assertEqual(INFERAFT_DEFAULT_VINCENT_CAP, 5_000_000)
        self.assertEqual(INFERAFT_PERSONAL_RESERVE, 0)

    def test_streaming_sse_strips_hidden_reasoning_and_tracks_usage(self):
        chunks = [
            'data: {"model":"deepseek-v4.1-flash","choices":[{"delta":{"reasoning_content":"secret thoughts"}}]}\n\n',
            'data: {"model":"deepseek-v4.1-flash","choices":[{"delta":{"content":"HELLO "}}]}\n\n',
            'data: {"model":"deepseek-v4.1-flash","choices":[{"delta":{"content":"WORLD"},"finish_reason":"stop"}]}\n\n',
            'data: {"model":"deepseek-v4.1-flash","choices":[],"usage":{"prompt_tokens":12,"completion_tokens":4}}\n\n',
            'data: [DONE]\n\n',
        ]
        parsed = parse_sse_stream(chunks)
        self.assertEqual(parsed["choices"][0]["message"]["content"], "HELLO WORLD")
        self.assertEqual(parsed["choices"][0]["message"]["reasoning_content"], "[REDACTED]")
        self.assertEqual(parsed["usage"]["completion_tokens"], 4)

        ledger = DailyTokenLedger(self.state)
        client = InferaftClient(api_key="test-key", ledger=ledger)
        with patch("urllib.request.urlopen", return_value=_fake_sse_response(chunks)):
            resp = client.complete(
                INFERAFT_MODEL,
                [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
                stream=True,
            )
        self.assertEqual(resp.text, "HELLO WORLD")
        self.assertTrue(resp.reasoning_present)
        self.assertNotIn("secret thoughts", resp.text)
        self.assertEqual(ledger.snapshot()["vincent_used_tokens"], 16)

    def test_structured_output_and_reasoning_profile_applied(self):
        ledger = DailyTokenLedger(self.state)
        client = InferaftClient(api_key="test-key", ledger=ledger)
        captured = {}

        def fake_open(req, timeout=None):
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _fake_http_response(
                {
                    "model": INFERAFT_MODEL,
                    "choices": [{"message": {"content": '{"verdict":"PASS","findings":[]}'}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                }
            )

        with patch("urllib.request.urlopen", side_effect=fake_open):
            resp = client.complete_role(
                "verification",
                [{"role": "system", "content": "sys"}, {"role": "user", "content": "review"}],
                response_format={"type": "json_object"},
            )
        self.assertTrue(resp.structured_valid)
        self.assertEqual(captured["body"]["reasoning_effort"], REASONING_PROFILES["verification"]["reasoning_effort"])
        self.assertEqual(captured["body"]["response_format"], {"type": "json_object"})

    def test_auth_failure_raises_without_charging_tokens(self):
        ledger = DailyTokenLedger(self.state)
        client = InferaftClient(api_key="bad-key", ledger=ledger)
        with patch("urllib.request.urlopen", side_effect=_fake_http_error(401, {"error": {"message": "invalid key"}})):
            with self.assertRaises(AuthenticationError) as ctx:
                client.complete_role("coding", [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])
        self.assertEqual(ctx.exception.code, "AUTH_OR_PERMISSION")
        self.assertEqual(ledger.snapshot()["vincent_used_tokens"], 0)
        self.assertEqual(ledger.snapshot()["active_reserved_tokens"], 0)

    def test_http_429_retries_bounded_then_succeeds(self):
        sleeps = []
        ledger = DailyTokenLedger(self.state)
        client = InferaftClient(api_key="k", ledger=ledger, sleep_fn=sleeps.append, max_rate_limit_retries=2)
        side_effects = [
            _fake_http_error(429, {"error": {"message": "rate limit exceeded"}}, headers={"Retry-After": "1"}),
            _fake_http_response(
                {
                    "model": INFERAFT_MODEL,
                    "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                }
            ),
        ]
        with patch("urllib.request.urlopen", side_effect=side_effects):
            resp = client.complete_role("coding", [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])
        self.assertEqual(resp.text, "OK")
        self.assertEqual(sleeps, [1.0])
        self.assertEqual(ledger.snapshot()["vincent_used_tokens"], 7)

    def test_timeout_records_uncertain_consumption_and_fails_closed(self):
        ledger = DailyTokenLedger(self.state)
        client = InferaftClient(api_key="k", ledger=ledger)
        with patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
            with self.assertRaises(ProviderError) as ctx:
                client.complete_role("coding", [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])
        self.assertEqual(ctx.exception.code, "TIMEOUT")
        self.assertGreater(ledger.snapshot()["expired_uncertain_tokens"], 0)

    def test_http_402_billing_error_blocks_ledger(self):
        ledger = DailyTokenLedger(self.state)
        client = InferaftClient(api_key="k", ledger=ledger)
        with patch("urllib.request.urlopen", side_effect=_fake_http_error(402, {"error": {"message": "Payment required"}})):
            with self.assertRaises(ProviderError) as ctx:
                client.complete_role("coding", [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])
        self.assertEqual(ctx.exception.code, "BILLING_REQUIRED")
        self.assertTrue(ledger.snapshot()["billing_blocked"])

    def test_tool_calling_round_trip_and_protected_path_rejection(self):
        repo = self.state / "repo"
        repo.mkdir()
        subprocess.check_call(["git", "init", "-q"], cwd=repo)
        (repo / "vincent").mkdir()
        (repo / "vincent" / "sample.py").write_text("def hello():\n    return 1\n", encoding="utf-8")
        (repo / "AGENTS.md").write_text("secret rules", encoding="utf-8")
        subprocess.check_call(["git", "add", "."], cwd=repo)

        executor = SafeToolExecutor(repo, max_calls=4)
        # Protected path denied
        denied = json.loads(executor.execute("read_public_file", {"path": "AGENTS.md"}))
        self.assertEqual(denied["error"], "ACCESS_DENIED")

        # Round-trip tool call through InferaftClient
        responses = [
            _fake_http_response(
                {
                    "model": INFERAFT_MODEL,
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "inspect_ast_symbols", "arguments": '{"path":"vincent/sample.py"}'},
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 8},
                }
            ),
            _fake_http_response(
                {
                    "model": INFERAFT_MODEL,
                    "choices": [{"message": {"content": "Found hello"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 25, "completion_tokens": 5},
                }
            ),
        ]
        client = InferaftClient(api_key="k")
        with patch("urllib.request.urlopen", side_effect=responses):
            resp = client.complete(
                INFERAFT_MODEL,
                [{"role": "system", "content": "sys"}, {"role": "user", "content": "inspect"}],
                tools=SAFE_READONLY_TOOLS,
                tool_executor=executor,
            )
        self.assertEqual(resp.text, "Found hello")
        self.assertEqual(resp.requests, 2)
        self.assertEqual(resp.tool_calls[0]["name"], "inspect_ast_symbols")

    def test_context_optimization_dedups_and_enforces_window(self):
        big = "paragraph text\n\n\n\n" * 60
        msgs = [
            {"role": "system", "content": "system rule"},
            {"role": "user", "content": big},
            {"role": "user", "content": big},
            {"role": "user", "content": "final instruction"},
        ]
        opt = optimize_context_messages(msgs, max_context_tokens=5000, reserve_output_tokens=1000)
        self.assertEqual(len(opt), 3)
        self.assertEqual(opt[-1]["content"], "final instruction")
        with self.assertRaises(ContextWindowError):
            optimize_context_messages(
                [{"role": "system", "content": "x" * 1000}, {"role": "user", "content": "y" * 1000}],
                max_context_tokens=200,
                reserve_output_tokens=100,
            )


class FallbackRouterAndStandingTests(unittest.TestCase):
    def test_fallback_switches_from_inferaft_to_authorized_fallback_on_quota(self):
        class Exhausted:
            provider_name = "inferaft"
            verified_free = True
            supports_extended_options = True
            request_diagnostics = []
            current_stage = "init"
            last_http_status = 429
            request_guard = None

            def __enter__(self): return self
            def __exit__(self, *_): pass
            def close(self): pass
            def complete_role(self, *_a, **_kw):
                raise QuotaExceededError("exhausted", 429, "QUOTA_OR_RATE_LIMIT")

        class Backup:
            provider_name = "databricks"
            verified_free = False
            request_diagnostics = [{"stage": "generation", "model": "system.ai.qwen35-122b-a10b", "http_status": 200, "input_tokens": 1, "output_tokens": 1, "completion_status": "COMPLETED", "error_category": None}]
            current_stage = "init"
            last_http_status = 200
            request_guard = None
            research_coding_model = None

            def __enter__(self): return self
            def __exit__(self, *_): pass
            def close(self): pass
            def complete_role(self, *_a, **_kw):
                return ModelResponse("system.ai.qwen35-122b-a10b", "BACKUP_OK", 1, 1, 1)

        with FallbackCodingClient([Exhausted(), Backup()]) as router:
            router.current_stage = "generation"
            resp = router.complete_role("coding", [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])
        self.assertEqual(resp.text, "BACKUP_OK")
        self.assertEqual(router.active_provider, "databricks")
        self.assertEqual(len(router.fallback_events), 1)
        self.assertEqual(router.fallback_events[0]["from_provider"], "inferaft")
        self.assertEqual(router.fallback_events[0]["to_provider"], "databricks")

    def test_request_guard_failure_never_falls_back(self):
        called = []

        class First:
            provider_name = "inferaft"
            request_diagnostics = []
            current_stage = "init"
            last_http_status = None
            request_guard = None

            def __enter__(self): return self
            def __exit__(self, *_): pass
            def close(self): pass
            def complete_role(self, *_a, **_kw):
                called.append("first")
                self.request_guard()

        class Second:
            provider_name = "databricks"
            request_diagnostics = []
            current_stage = "init"
            last_http_status = None
            request_guard = None
            research_coding_model = None

            def __enter__(self): return self
            def __exit__(self, *_): pass
            def close(self): pass
            def complete_role(self, *_a, **_kw):
                called.append("second")
                return ModelResponse("m", "no", 1, 1, 1)

        with FallbackCodingClient([First(), Second()]) as router:
            router.request_guard = lambda: (_ for _ in ()).throw(CodingEngineError("revoked"))
            with self.assertRaises(CodingEngineError):
                router.complete_role("coding", [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])
        self.assertEqual(called, ["first"])

    def test_openrouter_rejects_paid_models(self):
        with self.assertRaises(ConfigurationError):
            FreeOpenAICompatClient(
                "openrouter",
                api_key="k",
                base_url="https://openrouter.ai/api/v1",
                model="openai/gpt-4o",
                context_window=128000,
                max_output_tokens=4096,
                verified_free=True,
            )

    def test_build_default_coding_client_prefers_inferaft_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            router = build_default_coding_client(
                state_dir=tmp,
                environ={"INFERAFT_API_KEY": "ik", "DATABRICKS_TOKEN": "dk", "OPENROUTER_API_KEY": "ok"},
            )
            names = [getattr(p, "provider_name", "databricks") for p in router.providers]
            self.assertEqual(names, ["inferaft", "openrouter"])

    def test_standing_live_verified_accepts_inferaft_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            fp, digest, base = "a" * 64, "b" * 64, "c" * 40
            branch = "research/databricks-candidate-validation-aaaaaaaaaa"
            policy = {
                "schema_version": 2,
                "policy_id": standing.POLICY_ID,
                "enabled": True,
                "owner_authorized": True,
                "billing_status": "VERIFIED_FREE",
                "cost_risk_accepted": True,
                "validation_task_id": standing.VALIDATION_TASK,
                "discovery_scope": "public-research-python",
            }
            queue = {
                "schema_version": 1,
                "tasks": [
                    {
                        "task_id": standing.VALIDATION_TASK,
                        "status": "AWAITING_HUMAN_REVIEW",
                        "logical_base_sha": base,
                        "owner_authorized_live_cycles_started": 1,
                        "owner_authorization": {"allow_cpu_self_correction": True},
                    }
                ],
            }
            journal = {
                "schema_version": 1,
                "active": None,
                "entries": {
                    fp: {
                        "status": "AWAITING_HUMAN_REVIEW",
                        "task_id": standing.VALIDATION_TASK,
                        "patch_sha256": digest,
                        "candidate_branch": branch,
                        "base_sha": base,
                        "candidate_commit": "d" * 40,
                    }
                },
            }
            (state / "receipts").mkdir()
            (state / "receipts" / "r1.json").write_text(
                json.dumps(
                    {
                        "task_id": standing.VALIDATION_TASK,
                        "status": "AWAITING_HUMAN_REVIEW",
                        "fingerprint": fp,
                        "patch_sha256": digest,
                        "test_passed": True,
                        "candidate_branch": branch,
                        "test_metrics": {"wall_seconds": 0.4, "os_isolation": "docker-network-none-read-only"},
                        "execution_diagnostics": {
                            "generation_completed": True,
                            "review_completed": True,
                            "requests": [
                                {"stage": s, "model": INFERAFT_MODEL, "http_status": 200, "completion_status": "COMPLETED"}
                                for s in ("analysis", "generation", "review")
                            ],
                        },
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(standing.standing_status(state, queue, journal, standing.validate_policy(policy)), "ACTIVE")

    def test_worker_quota_status_and_record_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            command_quota_status(SimpleNamespace(state_dir=str(state)))
            cand_dir = state / "cand"
            cand_dir.mkdir()
            exp_led = DailyTokenLedger(cand_dir)
            r = exp_led.reserve(2500)
            exp_led.reconcile(r, prompt_tokens=1500, completion_tokens=1000)
            (state / "queue.json").write_text(
                json.dumps({"schema_version": 1, "tasks": [{"task_id": "t1", "status": "QUEUED"}]}),
                encoding="utf-8",
            )
            (state / "journal.json").write_text(
                json.dumps({"schema_version": 1, "entries": {}, "active": {"task_id": "t1", "run_id": "run1"}}),
                encoding="utf-8",
            )
            command_record(
                SimpleNamespace(
                    state_dir=str(state),
                    task_id="t1",
                    run_id="run1",
                    candidate_dir=str(cand_dir),
                    test_result=None,
                    published=None,
                    failure=None,
                )
            )
            merged = DailyTokenLedger(state).snapshot()
            self.assertEqual(merged["vincent_used_tokens"], 2500)

    def test_cycle_budget_accounts_failed_retries_timeouts_uncertain_without_double_counting(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            client = InferaftClient(
                api_key="test-key",
                state_dir=state,
                max_rate_limit_retries=1,
                sleep_fn=lambda _s: None,
            )
            client.cycle_token_budget = 5000
            client.cycle_tokens_used = 0

            # 1) Timeout (uncertain charge): must count estimated_tokens once against cycle_tokens_used.
            with patch.object(client, "_http_request", side_effect=ProviderError("timed out", code="TIMEOUT")):
                with self.assertRaises(ProviderError):
                    client._post_with_compat_and_backoff(
                        {"model": INFERAFT_MODEL, "messages": []},
                        timeout=5.0,
                        stream=False,
                        estimated_tokens=1200,
                        deadline=None,
                    )
            self.assertEqual(client.cycle_tokens_used, 1200)
            self.assertEqual(client.ledger.snapshot()["expired_uncertain_tokens"], 1200)

            # 2) 429 retry followed by 200 success: retry charges estimated_tokens (1000), success charges actual (150).
            side_effects = [
                QuotaExceededError("rate limit", status_code=429, code="QUOTA_OR_RATE_LIMIT", retry_after_seconds=0.0, retry_eligible=True),
                ({"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 100, "completion_tokens": 50}}, ProviderTelemetry()),
            ]
            with patch.object(client, "_http_request", side_effect=side_effects):
                data, _ = client._post_with_compat_and_backoff(
                    {"model": INFERAFT_MODEL, "messages": []},
                    timeout=5.0,
                    stream=False,
                    estimated_tokens=1000,
                    deadline=None,
                )
            self.assertEqual(data["choices"][0]["message"]["content"], "ok")
            self.assertEqual(client.cycle_tokens_used, 1200 + 1000 + 150)

            # 3) Next request exceeding cycle_token_budget (2350 + 2700 > 5000) is blocked before HTTP.
            with patch.object(client, "_http_request") as mock_http:
                with self.assertRaises(QuotaExceededError) as ctx:
                    client._post_with_compat_and_backoff(
                        {"model": INFERAFT_MODEL, "messages": []},
                        timeout=5.0,
                        stream=False,
                        estimated_tokens=2700,
                        deadline=None,
                    )
                self.assertEqual(ctx.exception.code, "CYCLE_BUDGET_REACHED")
                mock_http.assert_not_called()

    def test_fallback_router_syncs_cycle_budget_across_providers_no_double_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            p1 = InferaftClient(api_key="k1", state_dir=state, sleep_fn=lambda _s: None)
            p2 = FreeOpenAICompatClient(
                "openrouter",
                api_key="k2",
                base_url="https://openrouter.ai/api/v1",
                model="openrouter/free",
                context_window=131_072,
                max_output_tokens=8_192,
                verified_free=True,
            )
            router = FallbackCodingClient([p1, p2], require_verified_free=True)
            router.cycle_token_budget = 80_000
            router.cycle_tokens_used = 0

            with (
                patch.object(p1, "_http_request", side_effect=TemporaryProviderUnavailableError("503", 503, "TEMPORARY_UNAVAILABLE")),
                patch.object(
                    p2,
                    "_http_request",
                    return_value=(
                        {"choices": [{"message": {"content": "fallback-ok"}}], "usage": {"prompt_tokens": 200, "completion_tokens": 100}},
                        ProviderTelemetry(),
                    ),
                ),
            ):
                resp = router.complete_role("coding", [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}])

            self.assertEqual(resp.text, "fallback-ok")
            used_after_first = router.cycle_tokens_used
            self.assertGreater(used_after_first, 300)
            # Calling _sync_from again must not double count.
            router._sync_from(p1)
            router._sync_from(p2)
            self.assertEqual(router.cycle_tokens_used, used_after_first)
            # Exhaust remaining budget and verify router blocks before calling any provider.
            router.cycle_tokens_used = 80_000
            with patch.object(p1, "_http_request") as m1, patch.object(p2, "_http_request") as m2:
                with self.assertRaises(QuotaExceededError) as ctx:
                    router.complete_role("coding", [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}])
                self.assertEqual(ctx.exception.code, "CYCLE_BUDGET_REACHED")
                m1.assert_not_called()
                m2.assert_not_called()

    def test_command_propose_fails_closed_when_quota_or_budget_init_fails(self):
        from vincent.external_coding import worker

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            state = root / "state"
            out_dir = root / "out"
            fail_file = root / "failure.json"
            repo.mkdir()
            state.mkdir()
            (repo / "vincent").mkdir()
            (repo / "vincent" / "mod.py").write_text("def f(x):\n    return x\n", encoding="utf-8")
            (repo / "tests").mkdir()
            (repo / "tests" / "test_mod.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
            subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

            task = {
                "task_id": "t-fail-closed-budget",
                "status": "QUEUED",
                "task": "Improve vincent/mod.py",
                "target_branch": "main",
                "context_paths": ["vincent/mod.py"],
                "editable_paths": ["vincent/mod.py"],
                "test_command": ["python3", "-m", "unittest"],
                "generate_independent_acceptance_test": True,
                "owner_authorized_live_cycles_started": 1,
                "owner_authorization": {
                    "owner_authorized": True,
                    "authorized_task_id": "t-fail-closed-budget",
                    "maximum_live_cycles": 1,
                    "billing_status": "VERIFIED_FREE",
                },
            }
            (state / "queue.json").write_text(json.dumps({"schema_version": 1, "tasks": [task]}), encoding="utf-8")
            (state / "journal.json").write_text(
                json.dumps({
                    "schema_version": 1,
                    "entries": {},
                    "active": {
                        "task_id": "t-fail-closed-budget",
                        "run_id": "run-fc-1",
                        "claimed_at": 1_800_000_000,
                        "expires_at": 4_102_444_800,
                    },
                }),
                encoding="utf-8",
            )
            # Corrupt inferaft-quota.json so quota/budget initialization must fail closed.
            (state / "inferaft-quota.json").write_text("{corrupt-json", encoding="utf-8")

            with (
                patch.dict("os.environ", {"INFERAFT_API_KEY": "test-key", "GITHUB_RUN_ID": "run-fc-1", "GITHUB_OUTPUT": ""}),
                patch("vincent.external_coding.inferaft.InferaftClient._http_request") as mock_http,
            ):
                rc = worker.main([
                    "propose",
                    "--repo", str(repo),
                    "--state-dir", str(state),
                    "--task-id", "t-fail-closed-budget",
                    "--output-dir", str(out_dir),
                    "--failure-output", str(fail_file),
                ])
            self.assertEqual(rc, 1)
            mock_http.assert_not_called()
            failure = json.loads(fail_file.read_text(encoding="utf-8"))
            self.assertEqual(failure["status"], "FAILED")
            self.assertEqual(failure["code"], "QUOTA_STATE_UNAVAILABLE")


    def test_fallback_router_does_not_failover_on_cycle_budget_or_deadline(self):
        class BudgetExhaustedProvider:
            provider_name = "inferaft"
            verified_free = True
            supports_extended_options = True
            request_diagnostics = []
            cycle_tokens_used = 100
            cycle_token_budget = 100

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def close(self):
                pass

            def complete_role(self, *args, **kwargs):
                raise QuotaExceededError("budget", status_code=429, code="CYCLE_BUDGET_REACHED", retry_eligible=False)

        class FallbackShouldNotRun:
            provider_name = "openrouter"
            verified_free = True
            supports_extended_options = True
            request_diagnostics = []
            called = False

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def close(self):
                pass

            def complete_role(self, *args, **kwargs):
                self.called = True
                raise AssertionError("Fallback provider must not be called on CYCLE_BUDGET_REACHED")

        fb = FallbackShouldNotRun()
        router = FallbackCodingClient([BudgetExhaustedProvider(), fb], require_verified_free=True)
        with router:
            with self.assertRaises(QuotaExceededError) as ctx:
                router.complete_role("coding", [{"role": "user", "content": "hi"}])
        self.assertEqual(ctx.exception.code, "CYCLE_BUDGET_REACHED")
        self.assertFalse(fb.called)
        self.assertEqual(router.fallback_events, [])

    def test_verification_role_is_bounded_and_never_continues(self):
        client = InferaftClient(api_key="test-key")
        with patch.object(client, "complete", return_value=SimpleNamespace(text='{"verdict":"PASS"}')) as complete:
            client.complete_role(
                "verification",
                [{"role": "user", "content": "Return a compact JSON verdict."}],
                allow_continuations=True,
                max_output_tokens=8_192,
            )
        self.assertEqual(complete.call_args.kwargs["max_output_tokens"], 2_048)
        self.assertFalse(complete.call_args.kwargs["allow_continuations"])

    def test_non_verification_role_keeps_explicit_continuations(self):
        client = InferaftClient(api_key="test-key")
        with patch.object(client, "complete", return_value=SimpleNamespace(text="done")) as complete:
            client.complete_role(
                "coding",
                [{"role": "user", "content": "Return code."}],
                allow_continuations=True,
                max_output_tokens=1_024,
            )
        self.assertEqual(complete.call_args.kwargs["max_output_tokens"], 1_024)
        self.assertTrue(complete.call_args.kwargs["allow_continuations"])

    def test_inferaft_clamps_max_tokens_to_remaining_cycle_budget(self):
        seen_payloads = []

        def fake_http(path, payload, *, method="POST", timeout=30.0, stream=False):
            seen_payloads.append(dict(payload))
            data = {
                "id": "cmp-clamp",
                "model": "deepseek-v4.1-flash",
                "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
            }
            return data, ProviderTelemetry()

        client = InferaftClient(api_key="test-key", ledger=None, min_request_interval_seconds=0.0)
        client.cycle_token_budget = 2_000
        client.cycle_tokens_used = 1_000  # remaining = 1,000
        with patch.object(client, "_http_request", side_effect=fake_http):
            client._post_with_compat_and_backoff(
                {"model": "deepseek-v4.1-flash", "messages": [{"role": "user", "content": "x"}], "max_tokens": 4_000},
                timeout=30.0,
                stream=False,
                estimated_tokens=4_100,  # est_prompt = 100 -> clamped_max = 900 (>= 512)
                deadline=None,
            )
        self.assertEqual(len(seen_payloads), 1)
        self.assertEqual(seen_payloads[0]["max_tokens"], 900)

    def test_pipeline_regeneration_adds_rule_specific_hints(self):
        prompts = []

        class StubClient:
            supports_extended_options = True
            current_stage = "init"

            def __init__(self):
                self.calls = 0

            def complete_role(self, role, messages, **kwargs):
                self.calls += 1
                prompts.append(messages[-1]["content"])
                if role == "reasoning":
                    return ModelResponse(model="m", text="analysis", requests=1, prompt_tokens=1, completion_tokens=1)
                if role == "verification":
                    return ModelResponse(model="m", text='{"verdict":"PASS","findings":[],"corrections":[]}', requests=1, prompt_tokens=1, completion_tokens=1)
                if self.calls == 2:
                    return ModelResponse(model="m", text="", requests=1, prompt_tokens=1, completion_tokens=1, finish_reason="stop")
                return ModelResponse(
                    model="m",
                    text="def f(x):\n    return x + 2\n# VINCENT_FUNCTION_END\n",
                    requests=1,
                    prompt_tokens=1,
                    completion_tokens=1,
                    finish_reason="stop",
                )

        from vincent.external_coding.pipeline import ExternalCodingPipeline
        pipe = ExternalCodingPipeline(StubClient())
        src = "def f(x):\n    return x + 1\n"
        cand = pipe.propose(
            task_id="t-hint",
            task="Improve f",
            context=src,
            base_sha="a" * 40,
            editable_paths=["pkg/mod.py"],
            fingerprint="b" * 64,
            regenerate_malformed=True,
            function_replacement={"source": src, "path": "pkg/mod.py", "function": "f"},
        )
        self.assertEqual(cand.review_verdict, "PASS")
        self.assertTrue(any("concise and minimal" in p for p in prompts))

    def test_inferaft_budget_boundary_511_raises_512_clamps(self):
        client = InferaftClient(api_key="test-key", ledger=None, min_request_interval_seconds=0.0)
        # est_prompt = 4100 - 4000 = 100. Remaining = 611 -> clamped_max = 511 (< 512) -> must raise.
        client.cycle_token_budget = 1_611
        client.cycle_tokens_used = 1_000
        with self.assertRaises(QuotaExceededError) as ctx:
            client._post_with_compat_and_backoff(
                {"model": "deepseek-v4.1-flash", "messages": [{"role": "user", "content": "x"}], "max_tokens": 4_000},
                timeout=30.0,
                stream=False,
                estimated_tokens=4_100,
                deadline=None,
            )
        self.assertEqual(ctx.exception.code, "CYCLE_BUDGET_REACHED")

        # Remaining = 612 -> clamped_max = 512 (>= 512) -> must clamp cleanly to 512.
        seen_payloads = []
        def fake_http(path, payload, *, method="POST", timeout=30.0, stream=False):
            seen_payloads.append(dict(payload))
            data = {
                "id": "cmp-512",
                "model": "deepseek-v4.1-flash",
                "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
            }
            return data, ProviderTelemetry()

        client.cycle_token_budget = 1_612
        client.cycle_tokens_used = 1_000
        with patch.object(client, "_http_request", side_effect=fake_http):
            client._post_with_compat_and_backoff(
                {"model": "deepseek-v4.1-flash", "messages": [{"role": "user", "content": "x"}], "max_tokens": 4_000},
                timeout=30.0,
                stream=False,
                estimated_tokens=4_100,
                deadline=None,
            )
        self.assertEqual(len(seen_payloads), 1)
        self.assertEqual(seen_payloads[0]["max_tokens"], 512)

    def test_fallback_router_does_not_failover_on_cycle_deadline(self):
        class DeadlineProvider:
            provider_name = "inferaft"
            verified_free = True
            supports_extended_options = True
            request_diagnostics = []
            cycle_tokens_used = 0
            cycle_token_budget = 10_000

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def close(self):
                pass

            def complete_role(self, *args, **kwargs):
                raise ProviderError("deadline", code="CYCLE_DEADLINE")

        class FallbackShouldNotRun:
            provider_name = "openrouter"
            verified_free = True
            supports_extended_options = True
            request_diagnostics = []
            called = False

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def close(self):
                pass

            def complete_role(self, *args, **kwargs):
                self.called = True
                raise AssertionError("Fallback provider must not be called on CYCLE_DEADLINE")

        fb = FallbackShouldNotRun()
        router = FallbackCodingClient([DeadlineProvider(), fb], require_verified_free=True)
        with router:
            with self.assertRaises(ProviderError) as ctx:
                router.complete_role("coding", [{"role": "user", "content": "hi"}])
        self.assertEqual(ctx.exception.code, "CYCLE_DEADLINE")
        self.assertFalse(fb.called)
        self.assertEqual(router.fallback_events, [])


if __name__ == "__main__":
    unittest.main()

"""Inferaft OpenAI-compatible provider client for Vincent AI external coding.

Primary model: deepseek-v4.1-flash (DeepSeek V4.1 Flash 1214)
Context: 1,048,560 tokens | Max output: 393,216 tokens
Free allowance: 5M tokens/day (UTC 00:00 reset) | Vincent cap: 3M tokens/day

Supports:
- Task-dependent reasoning effort & output budgets
- Non-lossy context optimization
- Structured JSON responses (response_format)
- Streaming SSE parsing with hidden reasoning stripping
- Safe bounded read-only tool calling (no shell, writes, network, or secrets)
- Durable daily token accounting with atomic quota reservations
- Rate-limit backoff and billing fail-closed guards
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable, Mapping, Sequence

from .client import (
    AuthenticationError,
    CodingEngineError,
    ConfigurationError,
    ContextWindowError,
    EmptyModelResponse,
    ModelResponse,
    ModelUnavailableError,
    ProviderError,
    QuotaExceededError,
    TemporaryProviderUnavailableError,
    _retry_metadata,
    _safe_error,
    assert_public_text,
    estimate_tokens,
)
from .quota import (
    INFERAFT_DAILY_FREE_ALLOWANCE,
    INFERAFT_DEFAULT_VINCENT_CAP,
    INFERAFT_PERSONAL_RESERVE,
    DailyTokenLedger,
    ProviderTelemetry,
    parse_quota_headers,
)

INFERAFT_BASE_URL = "https://inferaft.com/v1"
INFERAFT_MODEL = "deepseek-v4.1-flash"
INFERAFT_CHECKPOINT = "DeepSeek V4.1 Flash 1214"
INFERAFT_CONTEXT_WINDOW = 1_048_560
INFERAFT_MAX_OUTPUT_TOKENS = 393_216

INFERAFT_MODEL_REGISTRY: dict[str, str] = {
    "reasoning": INFERAFT_MODEL,
    "coding": INFERAFT_MODEL,
    "debugging": INFERAFT_MODEL,
    "verification": INFERAFT_MODEL,
    "research": INFERAFT_MODEL,
}

# Task-dependent automatic reasoning effort, temperature, and default output budgets.
REASONING_PROFILES: dict[str, dict[str, Any]] = {
    "reasoning": {"reasoning_effort": "high", "temperature": 0.2, "max_tokens": 16_384},
    "debugging": {"reasoning_effort": "high", "temperature": 0.1, "max_tokens": 16_384},
    "coding": {"reasoning_effort": "medium", "temperature": 0.1, "max_tokens": 32_768},
    "verification": {"reasoning_effort": "low", "temperature": 0.0, "max_tokens": 2_048},
    "research": {"reasoning_effort": "high", "temperature": 0.3, "max_tokens": 16_384},
}

DEFAULT_MAX_RATE_LIMIT_RETRIES = 2
MAX_INLINE_RETRY_SLEEP_SECONDS = 15.0
DEFAULT_MAX_TOOL_ROUNDS = 4
DEFAULT_MAX_TOOL_CALLS = 6
MAX_TOOL_OUTPUT_CHARS = 12_000


def _looks_like_billing_error(status: int | None, text: str) -> bool:
    if status == 402:
        return True
    low = (text or "").lower()
    return any(
        phrase in low
        for phrase in (
            "billing required",
            "payment required",
            "insufficient credits",
            "credit balance",
            "upgrade plan",
            "upgrade your plan",
            "paid plan required",
            "subscription required",
        )
    )


def _collapse_non_code_whitespace(text: str) -> str:
    """Collapse excessive blank lines and trailing spaces while preserving code lines."""
    if "### " in text or "def " in text or "class " in text or "diff --git " in text:
        # Preserve exact source/diff bytes so line-addressed code & patches never drift.
        return text
    lines = [line.rstrip() for line in text.splitlines()]
    collapsed = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    return collapsed.strip()


def optimize_context_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    max_context_tokens: int = INFERAFT_CONTEXT_WINDOW,
    reserve_output_tokens: int = 32_768,
) -> list[dict[str, Any]]:
    """Optimize conversation context safely without altering source code or system rules.

    - Preserves system message and the latest user message verbatim (whitespace-safe).
    - Deduplicates repeated identical non-system user blocks.
    - Drops oldest non-essential intermediate turns only if exceeding the budget.
    - Fails closed with ContextWindowError if mandatory content still overflows.
    """
    budget = max_context_tokens - max(0, int(reserve_output_tokens))
    if budget <= 0:
        raise ContextWindowError("Output reservation exhausts provider context window")

    normalized: list[dict[str, Any]] = []
    seen_user_hashes: set[str] = set()
    total = len(messages)
    for idx, msg in enumerate(messages):
        item = dict(msg)
        role = str(item.get("role", "user"))
        content = item.get("content")
        if isinstance(content, str) and role != "system" and idx < total - 1:
            content = _collapse_non_code_whitespace(content)
            # Deduplicate identical large intermediate user context turns.
            if role == "user" and len(content) > 256:
                import hashlib
                digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
                if digest in seen_user_hashes:
                    continue
                seen_user_hashes.add(digest)
            item["content"] = content
        normalized.append(item)

    def count_tokens(items: Sequence[Mapping[str, Any]]) -> int:
        parts = []
        for m in items:
            c = m.get("content")
            if isinstance(c, str):
                parts.append(c)
            elif isinstance(c, list):
                parts.append(json.dumps(c, separators=(",", ":")))
            if m.get("tool_calls"):
                parts.append(json.dumps(m["tool_calls"], separators=(",", ":")))
        return estimate_tokens("\n".join(parts))

    # Drop oldest intermediate turns (never system[0] and never final message) until under budget.
    while len(normalized) > 2 and count_tokens(normalized) > budget:
        normalized.pop(1)

    if count_tokens(normalized) > budget:
        raise ContextWindowError("Prompt context exceeds Inferaft safe input window")
    return normalized


SAFE_READONLY_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_public_files",
            "description": "List tracked public non-protected Python files under an optional prefix.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prefix": {"type": "string", "description": "Relative directory prefix, e.g. vincent/benchmarks/"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_public_file",
            "description": "Read a line slice of a tracked public non-protected file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_ast_symbols",
            "description": "List top-level class and function declarations in a public Python file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
]


class SafeToolExecutor:
    """Strictly read-only, allowlisted tool executor for public repository inspection."""

    def __init__(self, repo_root: Path | str, *, max_calls: int = DEFAULT_MAX_TOOL_CALLS):
        self.repo_root = Path(repo_root).resolve()
        self.max_calls = max(1, int(max_calls))
        self.call_count = 0

    def _validate_public_file(self, rel_path: str) -> Path:
        from .pipeline import safe_path, validate_context_paths

        rel = safe_path(rel_path)
        validate_context_paths([rel])
        candidate = self.repo_root / rel
        cursor = self.repo_root
        for part in PurePosixPath(rel).parts:
            cursor = cursor / part
            if cursor.is_symlink():
                raise CodingEngineError("Tool refused symlink path")
        if not candidate.is_file() or not candidate.resolve().is_relative_to(self.repo_root):
            raise CodingEngineError("Tool refused missing or escaping path")
        return candidate

    def execute(self, name: str, raw_arguments: str | Mapping[str, Any]) -> str:
        self.call_count += 1
        if self.call_count > self.max_calls:
            return json.dumps({"error": "TOOL_CALL_LIMIT_EXCEEDED"})
        try:
            args = json.loads(raw_arguments) if isinstance(raw_arguments, str) else dict(raw_arguments or {})
            if not isinstance(args, dict):
                return json.dumps({"error": "INVALID_ARGUMENTS"})
        except (ValueError, TypeError):
            return json.dumps({"error": "INVALID_JSON_ARGUMENTS"})

        try:
            if name == "list_public_files":
                prefix = str(args.get("prefix", "") or "").lstrip("/")
                if ".." in prefix or "\\" in prefix:
                    return json.dumps({"error": "UNSAFE_PREFIX"})
                limit = min(100, max(1, int(args.get("limit", 50) or 50)))
                from .pipeline import validate_context_paths

                out = subprocess.check_output(["git", "ls-files", "-z"], cwd=self.repo_root, timeout=10)
                files = []
                for entry in out.decode("utf-8", "replace").split("\0"):
                    if not entry or (prefix and not entry.startswith(prefix)):
                        continue
                    try:
                        validate_context_paths([entry])
                    except CodingEngineError:
                        continue
                    files.append(entry)
                    if len(files) >= limit:
                        break
                return json.dumps({"files": files})

            if name == "read_public_file":
                target = self._validate_public_file(str(args.get("path", "")))
                text = target.read_text(encoding="utf-8")
                assert_public_text(text, "tool read")
                lines = text.splitlines()
                start = max(1, int(args.get("start_line", 1) or 1))
                end = min(len(lines), int(args.get("end_line", min(len(lines), start + 199)) or len(lines)))
                if end < start:
                    return json.dumps({"error": "INVALID_LINE_RANGE"})
                snippet = "\n".join(f"{i}: {lines[i - 1]}" for i in range(start, end + 1))
                return json.dumps({"path": str(args["path"]), "start_line": start, "end_line": end, "content": snippet[:MAX_TOOL_OUTPUT_CHARS]})

            if name == "inspect_ast_symbols":
                target = self._validate_public_file(str(args.get("path", "")))
                text = target.read_text(encoding="utf-8")
                assert_public_text(text, "tool ast")
                tree = ast.parse(text)
                symbols = [
                    {"kind": "class" if isinstance(n, ast.ClassDef) else "function", "name": n.name, "lineno": n.lineno}
                    for n in tree.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                ]
                return json.dumps({"path": str(args["path"]), "symbols": symbols[:100]})

            return json.dumps({"error": "UNKNOWN_TOOL"})
        except CodingEngineError:
            return json.dumps({"error": "ACCESS_DENIED"})
        except (OSError, ValueError, SyntaxError, subprocess.SubprocessError):
            return json.dumps({"error": "TOOL_EXECUTION_FAILED"})


def parse_sse_stream(lines: Iterable[bytes | str], *, deadline: float | None = None) -> dict[str, Any]:
    """Parse OpenAI-compatible Server-Sent Events into a standard chat completion dict."""
    content_parts: list[str] = []
    reasoning_present = False
    tool_calls_by_index: dict[int, dict[str, Any]] = {}
    finish_reason = "stop"
    usage: dict[str, Any] = {}
    model = ""

    for raw in lines:
        if deadline is not None and time.monotonic() >= deadline:
            raise ProviderError("Cycle continuation deadline reached during stream", code="CYCLE_DEADLINE")
        line = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
        line = line.strip()
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue
        payload_str = line[5:].strip()
        if payload_str == "[DONE]":
            break
        try:
            chunk = json.loads(payload_str)
        except ValueError as exc:
            raise ProviderError("Malformed SSE chunk JSON", code="MALFORMED_RESPONSE") from exc
        if not isinstance(chunk, Mapping):
            continue
        if chunk.get("model"):
            model = str(chunk["model"])
        if isinstance(chunk.get("usage"), Mapping):
            usage = dict(chunk["usage"])
        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices:
            continue
        choice = choices[0]
        if not isinstance(choice, Mapping):
            continue
        if choice.get("finish_reason"):
            finish_reason = str(choice["finish_reason"])
        delta = choice.get("delta")
        if not isinstance(delta, Mapping):
            continue
        if delta.get("reasoning_content") or delta.get("reasoning"):
            reasoning_present = True
        text = delta.get("content")
        if isinstance(text, str):
            content_parts.append(text)
        tc_list = delta.get("tool_calls")
        if isinstance(tc_list, list):
            for tc in tc_list:
                if not isinstance(tc, Mapping):
                    continue
                idx = int(tc.get("index", 0) or 0)
                slot = tool_calls_by_index.setdefault(
                    idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                )
                if tc.get("id"):
                    slot["id"] = str(tc["id"])
                fn = tc.get("function")
                if isinstance(fn, Mapping):
                    if fn.get("name"):
                        slot["function"]["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += str(fn["arguments"])

    message: dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
    if reasoning_present:
        # Boolean marker only; hidden reasoning text is never retained.
        message["reasoning_content"] = "[REDACTED]"
    if tool_calls_by_index:
        message["tool_calls"] = [tool_calls_by_index[k] for k in sorted(tool_calls_by_index)]

    return {
        "model": model or INFERAFT_MODEL,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": usage,
    }


@dataclass
class ExtendedModelResponse(ModelResponse):
    provider: str = "inferaft"
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    latency_seconds: float = 0.0
    reasoning_present: bool = False
    structured_valid: bool | None = None


class InferaftClient:
    """OpenAI-compatible Inferaft client with quota ledger, streaming, tools, and reasoning."""

    provider_name = "inferaft"
    verified_free = True
    supports_extended_options = True

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = INFERAFT_BASE_URL,
        model: str = INFERAFT_MODEL,
        timeout: float = 120.0,
        ledger: DailyTokenLedger | None = None,
        state_dir: Path | str | None = None,
        run_id: str = "",
        task_id: str = "",
        max_rate_limit_retries: int = DEFAULT_MAX_RATE_LIMIT_RETRIES,
        sleep_fn: Callable[[float], None] = time.sleep,
        default_stream: bool = False,
        context_window: int = INFERAFT_CONTEXT_WINDOW,
        max_output_tokens: int = INFERAFT_MAX_OUTPUT_TOKENS,
        min_request_interval_seconds: float | None = None,
        max_request_interval_seconds: float = 30.0,
    ):
        self._token = api_key if api_key is not None else os.environ.get("INFERAFT_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = max(1.0, float(timeout))
        self.context_window = int(context_window)
        self.max_output_tokens = int(max_output_tokens)
        self.max_rate_limit_retries = max(0, int(max_rate_limit_retries))
        self._sleep = sleep_fn
        self.default_stream = bool(default_stream)
        self.run_id = run_id
        self.task_id = task_id
        if ledger is not None:
            self.ledger: DailyTokenLedger | None = ledger
        elif state_dir is not None:
            self.ledger = DailyTokenLedger(
                state_dir,
                provider="inferaft",
                daily_allowance=INFERAFT_DAILY_FREE_ALLOWANCE,
                vincent_cap=INFERAFT_DEFAULT_VINCENT_CAP,
                personal_reserve=INFERAFT_PERSONAL_RESERVE,
            )
        else:
            self.ledger = None
        self.request_diagnostics: list[dict[str, Any]] = []
        self.current_stage = "initialization"
        self.last_http_status: int | None = None
        self.last_telemetry: ProviderTelemetry | None = None
        self.request_guard: Callable[[], None] | None = None
        self.research_coding_model: str | None = None
        self.cycle_token_budget: int | None = None
        self.cycle_tokens_used: int = 0
        raw_interval = (
            min_request_interval_seconds
            if min_request_interval_seconds is not None
            else float(os.environ.get("INFERAFT_MIN_REQUEST_INTERVAL_SECONDS", "12.0") or "12.0")
        )
        self.min_request_interval_seconds = max(0.0, float(raw_interval))
        self.max_request_interval_seconds = max(self.min_request_interval_seconds, float(max_request_interval_seconds))
        self._adaptive_interval_seconds: float = self.min_request_interval_seconds
        self._last_request_completed_at: float | None = None

    def __enter__(self):
        if not self._token:
            raise ConfigurationError("INFERAFT_API_KEY is not configured")
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._token = ""

    def _headers(self, *, stream: bool = False) -> dict[str, str]:
        return {
            "Authorization": "Bearer " + self._token,
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
            "User-Agent": "vincent-external-coding-engine/2.0",
        }

    def _http_request(
        self,
        endpoint: str,
        payload: Mapping[str, Any] | None,
        *,
        method: str = "POST",
        timeout: float,
        stream: bool = False,
    ) -> tuple[dict[str, Any], ProviderTelemetry]:
        if self.request_guard is not None:
            self.request_guard()
        if not self._token:
            raise ConfigurationError("INFERAFT_API_KEY is not configured")

        data_bytes = (
            json.dumps(payload, separators=(",", ":")).encode("utf-8")
            if payload is not None
            else None
        )
        req = urllib.request.Request(
            self.base_url + endpoint,
            data=data_bytes,
            headers=self._headers(stream=stream),
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=max(1.0, timeout)) as resp:
                self.last_http_status = getattr(resp, "status", 200)
                telemetry = parse_quota_headers(getattr(resp, "headers", None))
                self.last_telemetry = telemetry
                if stream:
                    content_type = str(getattr(resp, "headers", {}).get("Content-Type", "")).lower()
                    if "text/event-stream" in content_type or not content_type:
                        data = parse_sse_stream(resp, deadline=time.monotonic() + max(1.0, timeout))
                    else:
                        data = json.loads(resp.read().decode("utf-8"))
                else:
                    data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            self.last_http_status = exc.code
            raw = exc.read(4096).decode("utf-8", "replace")
            telemetry = parse_quota_headers(exc.headers)
            self.last_telemetry = telemetry
            try:
                body = json.loads(raw)
                err = body.get("error", body)
                code = (
                    str(err.get("code") or err.get("type") or err.get("error_code") or "")
                    if isinstance(err, Mapping)
                    else ""
                )
                message = _safe_error(err.get("message", code) if isinstance(err, Mapping) else err)
            except (ValueError, TypeError):
                body, err, code, message = {}, {}, "", _safe_error(raw)
            retry_after, retry_at = _retry_metadata(exc.headers, err)
            combined = code + " " + message
            low = combined.lower()
            if _looks_like_billing_error(exc.code, combined):
                if self.ledger is not None:
                    self.ledger.record_billing_block()
                raise ProviderError("Provider billing gate", exc.code, "BILLING_REQUIRED") from None
            if exc.code in (401, 403):
                raise AuthenticationError(message, exc.code, "AUTH_OR_PERMISSION") from None
            if exc.code == 429 or "quota" in low or "rate_limit" in low or "rate limit" in low or "resource_exhausted" in low:
                retry_eligible = (
                    retry_after is not None
                    or retry_at is not None
                    or "rate_limit" in low
                    or "rate limit" in low
                    or "too many requests" in low
                )
                raise QuotaExceededError(
                    message, exc.code, "QUOTA_OR_RATE_LIMIT", retry_after, retry_at, retry_eligible
                ) from None
            if exc.code == 404 and "model" in low:
                raise ModelUnavailableError(message, exc.code, "MODEL_NOT_FOUND") from None
            if exc.code in (500, 502, 503) or "temporarily_unavailable" in low:
                raise TemporaryProviderUnavailableError(
                    message, exc.code, "TEMPORARY_UNAVAILABLE", retry_after, retry_at, True
                ) from None
            if exc.code == 504:
                raise ProviderError(message, exc.code, "TIMEOUT") from None
            raise ProviderError(message, exc.code, "HTTP_PROVIDER_ERROR") from None
        except TimeoutError:
            self.last_http_status = None
            raise ProviderError("Inferaft request timed out", code="TIMEOUT") from None
        except (urllib.error.URLError, OSError) as exc:
            self.last_http_status = None
            reason = getattr(exc, "reason", None)
            if isinstance(reason, TimeoutError):
                raise ProviderError("Inferaft request timed out", code="TIMEOUT") from None
            raise ProviderError(_safe_error(type(exc).__name__), code="TRANSPORT_ERROR") from None
        except ValueError as exc:
            raise ProviderError("Malformed JSON response", code="MALFORMED_RESPONSE") from exc

        if not isinstance(data, Mapping):
            raise ProviderError("Malformed JSON response", code="MALFORMED_RESPONSE")
        return dict(data), telemetry

    def check_auth_and_eligibility(self, *, timeout: float = 30.0) -> dict[str, Any]:
        """Sanitized live check of authentication, model listing, and free-plan eligibility."""
        started = time.monotonic()
        models_ok = False
        model_found = False
        telemetry: ProviderTelemetry | None = None
        http_status: int | None = None
        error_code: str | None = None
        try:
            data, telemetry = self._http_request("/models", None, method="GET", timeout=timeout)
            http_status = self.last_http_status
            models_ok = True
            items = data.get("data") if isinstance(data.get("data"), list) else []
            ids = {str(x.get("id", "")) for x in items if isinstance(x, Mapping)}
            model_found = self.model in ids or not ids
        except ProviderError as exc:
            http_status = exc.status_code
            error_code = exc.code
            if exc.code in ("AUTH_OR_PERMISSION", "BILLING_REQUIRED"):
                return {
                    "provider": self.provider_name,
                    "model": self.model,
                    "authenticated": False,
                    "free_plan_eligible": exc.code != "BILLING_REQUIRED",
                    "models_endpoint_ok": False,
                    "model_found": False,
                    "http_status": http_status,
                    "error_code": error_code,
                    "latency_seconds": round(time.monotonic() - started, 3),
                }
        return {
            "provider": self.provider_name,
            "model": self.model,
            "authenticated": models_ok or (error_code not in ("AUTH_OR_PERMISSION", "BILLING_REQUIRED", "TRANSPORT_ERROR", "TIMEOUT")),
            "free_plan_eligible": error_code != "BILLING_REQUIRED",
            "models_endpoint_ok": models_ok,
            "model_found": model_found,
            "http_status": http_status,
            "error_code": error_code,
            "telemetry": telemetry.to_dict() if telemetry else None,
            "latency_seconds": round(time.monotonic() - started, 3),
        }

    def _record_diag(
        self,
        *,
        model: str,
        http_status: int | None,
        input_tokens: int,
        output_tokens: int,
        completion_status: str,
        error_category: str | None = None,
    ) -> None:
        from .diagnostics import safe_request_record

        rec = safe_request_record(
            stage=self.current_stage,
            model=model,
            http_status=http_status,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            completion_status=completion_status,
            error_category=error_category,
        )
        rec["provider"] = self.provider_name
        self.request_diagnostics.append(rec)

    def _post_with_compat_and_backoff(
        self,
        payload: dict[str, Any],
        *,
        timeout: float,
        stream: bool,
        estimated_tokens: int,
        deadline: float | None,
    ) -> tuple[dict[str, Any], ProviderTelemetry]:
        """Post with atomic ledger reservation, optional-field downgrade, and bounded 429 retry."""
        attempt = 0
        stripped_optional: set[str] = set()
        while True:
            if deadline is not None and time.monotonic() >= deadline:
                raise ProviderError("Cycle continuation deadline reached", code="CYCLE_DEADLINE")
            req_timeout = timeout if deadline is None else min(timeout, max(1.0, deadline - time.monotonic()))
            cycle_budget = getattr(self, "cycle_token_budget", None)
            cycle_used = int(getattr(self, "cycle_tokens_used", 0) or 0)
            if cycle_budget is not None and cycle_used + estimated_tokens > int(cycle_budget):
                remaining = int(cycle_budget) - cycle_used
                current_max = payload.get("max_tokens")
                if isinstance(current_max, int) and current_max > 0:
                    est_prompt = max(0, int(estimated_tokens) - current_max)
                    clamped_max = remaining - est_prompt
                    if clamped_max >= 512:
                        payload = dict(payload)
                        payload["max_tokens"] = clamped_max
                        estimated_tokens = est_prompt + clamped_max
                    else:
                        raise QuotaExceededError(
                            "Adaptive cycle token budget reached",
                            status_code=429,
                            code="CYCLE_BUDGET_REACHED",
                            retry_eligible=False,
                        )
                else:
                    raise QuotaExceededError(
                        "Adaptive cycle token budget reached",
                        status_code=429,
                        code="CYCLE_BUDGET_REACHED",
                        retry_eligible=False,
                    )
            if attempt == 0 and self._last_request_completed_at is not None and self._adaptive_interval_seconds > 0:
                gap = self._adaptive_interval_seconds - (time.monotonic() - self._last_request_completed_at)
                if gap > 0:
                    if deadline is not None and time.monotonic() + gap >= deadline:
                        raise ProviderError("Cycle continuation deadline reached during pacing", code="CYCLE_DEADLINE")
                    self._sleep(gap)
            reservation = None
            if self.ledger is not None:
                reservation = self.ledger.reserve(
                    estimated_tokens,
                    run_id=self.run_id or os.environ.get("GITHUB_RUN_ID", ""),
                    task_id=self.task_id,
                )
            attempt_charged = False
            try:
                from vincent.datafactory.shared_runtime import enabled, SharedQuota, AdmissionError
                def send():
                    return self._http_request(
                        "/chat/completions", payload, method="POST", timeout=req_timeout, stream=stream
                    )
                try:
                    data, telemetry = SharedQuota().invoke("coding", payload, send) if enabled() else send()
                except AdmissionError as exc:
                    raise QuotaExceededError(str(exc), code="SHARED_QUOTA_HOLD", retry_eligible=False) from None
            except ProviderError as exc:
                self._last_request_completed_at = time.monotonic()
                if reservation is not None and self.ledger is not None:
                    # 401/403/402/404/400 did not consume tokens; timeouts/5xx are uncertain.
                    before_send = exc.status_code in (400, 401, 402, 403, 404, 422, 429)
                    self.ledger.reconcile(
                        reservation,
                        telemetry=self.last_telemetry,
                        failed_before_send=before_send,
                        uncertain_consumption=not before_send,
                        billing_blocked=(exc.code == "BILLING_REQUIRED"),
                    )
                if not attempt_charged:
                    charged_attempt = int(
                        reservation.reserved_tokens if reservation is not None else estimated_tokens
                    )
                    self.cycle_tokens_used = int(getattr(self, "cycle_tokens_used", 0) or 0) + charged_attempt
                    attempt_charged = True
                # Gracefully strip optional OpenAI-extension fields once if HTTP 400 rejects them.
                if exc.status_code == 400:
                    for opt in ("reasoning_effort", "stream_options", "response_format"):
                        if opt in payload and opt not in stripped_optional:
                            payload.pop(opt, None)
                            stripped_optional.add(opt)
                            break
                    else:
                        raise
                    continue
                # Adaptive backoff on transient HTTP 429: widen inter-request interval and honor Retry-After.
                if isinstance(exc, QuotaExceededError) and exc.status_code == 429:
                    base = max(self.min_request_interval_seconds, 2.0)
                    self._adaptive_interval_seconds = min(
                        self.max_request_interval_seconds,
                        max(base, self._adaptive_interval_seconds * 2.0),
                    )
                if (
                    isinstance(exc, QuotaExceededError)
                    and exc.retry_eligible
                    and attempt < self.max_rate_limit_retries
                    and (exc.retry_after_seconds is None or exc.retry_after_seconds <= MAX_INLINE_RETRY_SLEEP_SECONDS)
                ):
                    wait_s = (
                        exc.retry_after_seconds
                        if exc.retry_after_seconds is not None
                        else min(MAX_INLINE_RETRY_SLEEP_SECONDS, 5.0 * (2.0 ** attempt))
                    )
                    if deadline is not None and time.monotonic() + wait_s >= deadline:
                        raise
                    attempt += 1
                    self._sleep(max(0.0, float(wait_s)))
                    continue
                raise
            except Exception:
                self._last_request_completed_at = time.monotonic()
                if reservation is not None and self.ledger is not None:
                    self.ledger.reconcile(reservation, failed_before_send=True)
                if not attempt_charged:
                    charged_attempt = int(
                        reservation.reserved_tokens if reservation is not None else estimated_tokens
                    )
                    self.cycle_tokens_used = int(getattr(self, "cycle_tokens_used", 0) or 0) + charged_attempt
                    attempt_charged = True
                raise

            self._last_request_completed_at = time.monotonic()
            if self._adaptive_interval_seconds > self.min_request_interval_seconds:
                self._adaptive_interval_seconds = max(
                    self.min_request_interval_seconds,
                    self._adaptive_interval_seconds * 0.8,
                )
            usage = data.get("usage") if isinstance(data.get("usage"), Mapping) else {}
            p_tok = int(usage.get("prompt_tokens") or 0)
            c_tok = int(usage.get("completion_tokens") or 0)
            if reservation is not None and self.ledger is not None:
                self.ledger.reconcile(
                    reservation,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    telemetry=telemetry,
                )
            if not attempt_charged:
                used_now = p_tok + c_tok
                self.cycle_tokens_used = int(getattr(self, "cycle_tokens_used", 0) or 0) + (
                    used_now if used_now > 0 else int(estimated_tokens)
                )
                attempt_charged = True
            return data, telemetry

    def complete(
        self,
        model: str | None,
        messages: Sequence[Mapping[str, Any]],
        *,
        deadline: float | None = None,
        stream: bool | None = None,
        response_format: Mapping[str, Any] | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_executor: SafeToolExecutor | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
        allow_continuations: bool = True,
    ) -> ExtendedModelResponse:
        target_model = model or self.model
        use_stream = self.default_stream if stream is None else bool(stream)
        output_cap = min(
            self.max_output_tokens,
            max(1, int(max_output_tokens or 32_768)),
        )
        conversation = optimize_context_messages(
            messages,
            max_context_tokens=self.context_window,
            reserve_output_tokens=output_cap,
        )
        if not conversation or conversation[0].get("role") != "system":
            raise ValueError("System message must be first")

        output_parts: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        requests = 0
        tool_rounds = 0
        finish = "stop"
        reasoning_seen = False
        collected_tool_calls: list[dict[str, Any]] = []
        started = time.monotonic()

        while True:
            if deadline is not None and time.monotonic() >= deadline:
                raise ProviderError("Cycle continuation deadline reached", code="CYCLE_DEADLINE")

            input_tokens = estimate_tokens(
                "\n".join(str(m.get("content", "")) for m in conversation)
            )
            payload: dict[str, Any] = {
                "model": target_model,
                "messages": conversation,
                "max_tokens": output_cap,
            }
            if temperature is not None:
                payload["temperature"] = float(temperature)
            if reasoning_effort in ("low", "medium", "high"):
                payload["reasoning_effort"] = reasoning_effort
            if response_format is not None:
                payload["response_format"] = dict(response_format)
            if tools:
                payload["tools"] = list(tools)
                payload["tool_choice"] = "auto"
            if use_stream:
                payload["stream"] = True
                payload["stream_options"] = {"include_usage": True}

            estimated_reserve = min(self.context_window, input_tokens + min(output_cap, 32_768))
            try:
                data, _telemetry = self._post_with_compat_and_backoff(
                    payload,
                    timeout=self.timeout,
                    stream=use_stream,
                    estimated_tokens=max(1, estimated_reserve),
                    deadline=deadline,
                )
            except Exception as exc:
                from .diagnostics import classify_error

                self._record_diag(
                    model=target_model,
                    http_status=self.last_http_status,
                    input_tokens=input_tokens,
                    output_tokens=0,
                    completion_status="FAILED",
                    error_category=classify_error(exc, self.current_stage),
                )
                raise

            requests += 1
            choices = data.get("choices")
            usage = data.get("usage") if isinstance(data.get("usage"), Mapping) else {}
            req_in = int(usage.get("prompt_tokens") or input_tokens)
            req_out = int(usage.get("completion_tokens") or 0)
            prompt_tokens += req_in
            completion_tokens += req_out

            if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
                self._record_diag(
                    model=target_model,
                    http_status=self.last_http_status,
                    input_tokens=req_in,
                    output_tokens=req_out,
                    completion_status="FAILED",
                    error_category="MODEL_RESPONSE",
                )
                raise ProviderError("Missing completion choice", code="MISSING_CHOICE")

            choice = choices[0]
            message = choice.get("message") if isinstance(choice.get("message"), Mapping) else {}
            finish = str(choice.get("finish_reason") or "stop")
            tool_calls = message.get("tool_calls") if isinstance(message.get("tool_calls"), list) else []

            if message.get("reasoning_content") or message.get("reasoning") or message.get("analysis"):
                reasoning_seen = True

            # Bounded safe read-only tool calling round-trip.
            if tool_calls and tool_executor is not None and tool_rounds < max_tool_rounds:
                tool_rounds += 1
                self._record_diag(
                    model=target_model,
                    http_status=self.last_http_status,
                    input_tokens=req_in,
                    output_tokens=req_out,
                    completion_status="TOOL_CALL",
                )
                sanitized_calls = []
                for tc in tool_calls:
                    if not isinstance(tc, Mapping):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
                    call_id = str(tc.get("id") or f"call_{tool_rounds}")
                    call_name = str(fn.get("name") or "")
                    call_args = str(fn.get("arguments") or "{}")
                    sanitized_calls.append(
                        {"id": call_id, "type": "function", "function": {"name": call_name, "arguments": call_args}}
                    )
                    collected_tool_calls.append({"name": call_name, "id": call_id})
                conversation.append(
                    {"role": "assistant", "content": message.get("content") or "", "tool_calls": sanitized_calls}
                )
                for tc in sanitized_calls:
                    tool_result = tool_executor.execute(tc["function"]["name"], tc["function"]["arguments"])
                    assert_public_text(tool_result, "tool output")
                    conversation.append(
                        {"role": "tool", "tool_call_id": tc["id"], "content": tool_result}
                    )
                continue
            if tool_calls and tool_executor is None:
                # Caller requested raw tool-call inspection without executing them.
                for tc in tool_calls:
                    if isinstance(tc, Mapping):
                        collected_tool_calls.append(dict(tc))
                self._record_diag(
                    model=target_model,
                    http_status=self.last_http_status,
                    input_tokens=req_in,
                    output_tokens=req_out,
                    completion_status="COMPLETED",
                )
                return ExtendedModelResponse(
                    model=target_model,
                    text=str(message.get("content") or "").strip(),
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    requests=requests,
                    finish_reason=finish,
                    provider=self.provider_name,
                    tool_calls=collected_tool_calls,
                    latency_seconds=round(time.monotonic() - started, 3),
                    reasoning_present=reasoning_seen,
                )

            text = message.get("content")
            if isinstance(text, list):
                text = "\n".join(
                    str(p.get("text", ""))
                    for p in text
                    if isinstance(p, Mapping) and p.get("type") in ("text", "output_text")
                )
            text = text.strip() if isinstance(text, str) else ""

            if finish not in ("stop", "length", "max_tokens", "end_turn", "tool_calls"):
                self._record_diag(
                    model=target_model,
                    http_status=self.last_http_status,
                    input_tokens=req_in,
                    output_tokens=req_out,
                    completion_status="FAILED",
                    error_category="MODEL_RESPONSE",
                )
                raise ProviderError("Unsupported or incomplete finish reason", code="INCOMPLETE_RESPONSE")

            if text:
                structured_ok = None
                if response_format is not None and response_format.get("type") in ("json_object", "json_schema"):
                    try:
                        json.loads(text)
                        structured_ok = True
                    except ValueError:
                        structured_ok = False
                self._record_diag(
                    model=target_model,
                    http_status=self.last_http_status,
                    input_tokens=req_in,
                    output_tokens=req_out,
                    completion_status="CONTINUATION_REQUIRED" if finish in ("length", "max_tokens") else "COMPLETED",
                )
                output_parts.append(text)
                conversation.append({"role": "assistant", "content": text})
                if finish not in ("length", "max_tokens"):
                    return ExtendedModelResponse(
                        model=target_model,
                        text="\n".join(output_parts).strip(),
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        requests=requests,
                        finish_reason=finish,
                        provider=self.provider_name,
                        tool_calls=collected_tool_calls,
                        latency_seconds=round(time.monotonic() - started, 3),
                        reasoning_present=reasoning_seen,
                        structured_valid=structured_ok,
                    )
                if not allow_continuations or requests >= 4:
                    raise ProviderError("Maximum length continuations exceeded", code="INCOMPLETE_RESPONSE")
                conversation.append(
                    {
                        "role": "user",
                        "content": "Continue where the previous response stopped. Do not repeat content; return only the remaining final artifact.",
                    }
                )
                continue

            if allow_continuations and reasoning_seen and requests < 3:
                self._record_diag(
                    model=target_model,
                    http_status=self.last_http_status,
                    input_tokens=req_in,
                    output_tokens=req_out,
                    completion_status="NO_FINAL_TEXT_CONTINUATION",
                )
                conversation.extend(
                    [
                        {"role": "assistant", "content": ""},
                        {
                            "role": "user",
                            "content": "Return the final answer now. Do not provide hidden reasoning. Output only the requested artifact.",
                        },
                    ]
                )
                continue

            self._record_diag(
                model=target_model,
                http_status=self.last_http_status,
                input_tokens=req_in,
                output_tokens=req_out,
                completion_status="FAILED",
                error_category="MODEL_RESPONSE",
            )
            raise EmptyModelResponse("Provider returned no final text")

    def complete_role(
        self,
        role: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        deadline: float | None = None,
        stream: bool | None = None,
        response_format: Mapping[str, Any] | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_executor: SafeToolExecutor | None = None,
        max_output_tokens: int | None = None,
        allow_continuations: bool = True,
    ) -> ExtendedModelResponse:
        if role not in REASONING_PROFILES:
            raise ConfigurationError("Unknown model role")
        profile = REASONING_PROFILES[role]
        cap = profile["max_tokens"] if max_output_tokens is None else min(
            int(profile["max_tokens"]), max(1, int(max_output_tokens))
        )
        effective_allow_cont = False if role == "verification" else allow_continuations
        return self.complete(
            self.model,
            messages,
            deadline=deadline,
            stream=stream,
            response_format=response_format,
            tools=tools,
            tool_executor=tool_executor,
            reasoning_effort=profile["reasoning_effort"],
            temperature=profile["temperature"],
            max_output_tokens=cap,
            allow_continuations=effective_allow_cont,
        )

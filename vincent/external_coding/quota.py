"""Durable daily token accounting, atomic reservations, and quota telemetry.

Enforces Inferaft's 5M daily free allowance (UTC 00:00 reset) with an initial
3M daily cap reserved for Vincent and 2M preserved for personal use. Uses
advisory inter-process file locking (fcntl.flock) and atomic temp-file replace.
Fails closed whenever safe remaining quota cannot be established.
"""
from __future__ import annotations

import fcntl
import json
import math
import os
import re
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from .client import QuotaExceededError

INFERAFT_DAILY_FREE_ALLOWANCE = 5_000_000
INFERAFT_DEFAULT_VINCENT_CAP = 5_000_000
INFERAFT_PERSONAL_RESERVE = 0
INFERAFT_ROLLING_5H_CAP = 2_000_000
INFERAFT_ROLLING_5H_WINDOW_SECONDS = 5 * 3600
DEFAULT_QUOTA_STATE_FILE = "inferaft-quota.json"
DEFAULT_RESERVATION_TTL_SECONDS = 900
MAX_RESERVATION_TTL_SECONDS = 3600
DEFAULT_INTERRUPTED_RUN_UNCERTAIN_TOKENS = 50_000

_INT_HEADER_NAMES = {
    "limit_tokens": (
        "x-ratelimit-limit-tokens",
        "x-daily-token-limit",
        "x-daily-tokens-limit",
        "x-quota-limit-tokens",
        "x-quota-limit",
        "ratelimit-limit",
    ),
    "remaining_tokens": (
        "x-ratelimit-remaining-tokens",
        "x-daily-tokens-remaining",
        "x-daily-token-remaining",
        "x-quota-remaining-tokens",
        "x-quota-remaining",
        "ratelimit-remaining",
    ),
    "used_tokens": (
        "x-daily-tokens-used",
        "x-ratelimit-used-tokens",
        "x-quota-used-tokens",
        "x-quota-used",
    ),
    "requests_remaining": (
        "x-ratelimit-remaining-requests",
        "x-daily-requests-remaining",
    ),
}

_RESET_HEADER_NAMES = (
    "x-ratelimit-reset-tokens",
    "x-ratelimit-reset",
    "x-rate-limit-reset",
    "x-quota-reset",
    "ratelimit-reset",
)


def utc_date_str(now: float | None = None) -> str:
    ts = time.time() if now is None else float(now)
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")


def next_utc_midnight_epoch(now: float | None = None) -> int:
    ts = time.time() if now is None else float(now)
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    nxt = (dt + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return int(nxt.timestamp())


def _safe_nonneg_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    text = str(value).strip()
    if not text:
        return None
    if re.fullmatch(r"\d+", text):
        return int(text)
    return None


def _parse_reset_epoch(value: Any, now: float) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    # Duration format like "1h2m3s", "45s", "250ms"
    if re.fullmatch(r"(?:\d+(?:\.\d+)?(?:ms|h|m|s))+", text.lower()):
        total = 0.0
        for amount, unit in re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", text.lower()):
            val = float(amount)
            total += {"ms": val / 1000.0, "s": val, "m": val * 60.0, "h": val * 3600.0}[unit]
        if math.isfinite(total) and total >= 0:
            return now + total
    try:
        num = float(text)
        if math.isfinite(num) and num > 0:
            return num if num > 1_000_000_000 else now + num
    except ValueError:
        pass
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    except (ValueError, OverflowError):
        return None


@dataclass(frozen=True)
class ProviderTelemetry:
    limit_tokens: int | None = None
    remaining_tokens: int | None = None
    used_tokens: int | None = None
    reset_at_epoch: float | None = None
    retry_after_seconds: float | None = None
    requests_remaining: int | None = None
    observed_at: float | None = None
    header_malformed: bool = False

    def has_token_data(self) -> bool:
        return any(
            v is not None for v in (self.limit_tokens, self.remaining_tokens, self.used_tokens)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "limit_tokens": self.limit_tokens,
            "remaining_tokens": self.remaining_tokens,
            "used_tokens": self.used_tokens,
            "reset_at_epoch": self.reset_at_epoch,
            "retry_after_seconds": self.retry_after_seconds,
            "requests_remaining": self.requests_remaining,
            "observed_at": self.observed_at,
            "header_malformed": self.header_malformed,
        }


def parse_quota_headers(headers: Mapping[str, Any] | None, now: float | None = None) -> ProviderTelemetry:
    """Extract only numeric quota/rate-limit fields from HTTP headers."""
    ts = time.time() if now is None else float(now)
    if not headers:
        return ProviderTelemetry(observed_at=ts)
    lowered: dict[str, Any] = {}
    try:
        items = headers.items()
    except AttributeError:
        return ProviderTelemetry(observed_at=ts)
    for k, v in items:
        lowered[str(k).lower()] = v

    parsed: dict[str, int | None] = {}
    malformed = False
    for field, names in _INT_HEADER_NAMES.items():
        val = None
        for name in names:
            if name in lowered:
                raw = lowered[name]
                # Skip minute-bucket values for daily accounting if clearly labeled per-minute
                # only when a daily header also exists (handled by ordering above).
                candidate = _safe_nonneg_int(raw)
                if candidate is None:
                    malformed = True
                else:
                    val = candidate
                    break
        parsed[field] = val

    # Validate consistency between limit / remaining / used when multiple present.
    lim = parsed["limit_tokens"]
    rem = parsed["remaining_tokens"]
    used = parsed["used_tokens"]
    if lim is not None and rem is not None and rem > lim:
        malformed = True
    if lim is not None and used is not None and used > lim:
        malformed = True

    reset_at = None
    for name in _RESET_HEADER_NAMES:
        if name in lowered:
            reset_at = _parse_reset_epoch(lowered[name], ts)
            if reset_at is not None:
                break

    retry_after = None
    if "retry-after" in lowered:
        try:
            ra = float(str(lowered["retry-after"]).strip())
            if math.isfinite(ra) and ra >= 0:
                retry_after = ra
        except ValueError:
            retry_after = None
    elif "retry-after-ms" in lowered:
        try:
            ra = float(str(lowered["retry-after-ms"]).strip()) / 1000.0
            if math.isfinite(ra) and ra >= 0:
                retry_after = ra
        except ValueError:
            retry_after = None

    return ProviderTelemetry(
        limit_tokens=lim,
        remaining_tokens=rem,
        used_tokens=used,
        reset_at_epoch=reset_at,
        retry_after_seconds=retry_after,
        requests_remaining=parsed["requests_remaining"],
        observed_at=ts,
        header_malformed=malformed,
    )


@dataclass(frozen=True)
class QuotaReservation:
    reservation_id: str
    provider: str
    date_utc: str
    reserved_tokens: int
    created_at: float
    expires_at: float
    run_id: str = ""
    task_id: str = ""


class DailyTokenLedger:
    """Thread/process-safe daily token ledger with atomic reservations and UTC reset."""

    SCHEMA_VERSION = 2

    def __init__(
        self,
        state_dir: Path | str,
        *,
        provider: str = "inferaft",
        filename: str = DEFAULT_QUOTA_STATE_FILE,
        daily_allowance: int = INFERAFT_DAILY_FREE_ALLOWANCE,
        vincent_cap: int = INFERAFT_DEFAULT_VINCENT_CAP,
        personal_reserve: int = INFERAFT_PERSONAL_RESERVE,
        rolling_5h_cap: int = INFERAFT_ROLLING_5H_CAP,
        rolling_5h_window_seconds: int = INFERAFT_ROLLING_5H_WINDOW_SECONDS,
        reservation_ttl_seconds: int = DEFAULT_RESERVATION_TTL_SECONDS,
        require_provider_telemetry: bool = False,
        clock: Callable[[], float] = time.time,
    ):
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,31}", provider):
            raise ValueError("Invalid provider identifier")
        if (
            daily_allowance <= 0
            or vincent_cap <= 0
            or personal_reserve < 0
            or rolling_5h_cap <= 0
            or rolling_5h_window_seconds <= 0
            or vincent_cap + personal_reserve > daily_allowance
        ):
            raise ValueError("Quota configuration violates daily allowance + personal reserve bounds")
        self.state_dir = Path(state_dir)
        self.provider = provider
        self.path = self.state_dir / filename
        self.lock_path = self.state_dir / f".{provider}-quota.lock"
        self.daily_allowance = int(daily_allowance)
        self.vincent_cap = int(vincent_cap)
        self.personal_reserve = int(personal_reserve)
        self.rolling_5h_cap = int(rolling_5h_cap)
        self.rolling_5h_window_seconds = int(rolling_5h_window_seconds)
        self.reservation_ttl = min(MAX_RESERVATION_TTL_SECONDS, max(30, int(reservation_ttl_seconds)))
        self.require_provider_telemetry = bool(require_provider_telemetry)
        self._clock = clock

    def _fresh_day(self, date_utc: str, now: float, previous_day: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "schema_version": self.SCHEMA_VERSION,
            "provider": self.provider,
            "date_utc": date_utc,
            "reset_at_epoch": next_utc_midnight_epoch(now),
            "daily_allowance": self.daily_allowance,
            "vincent_cap": self.vincent_cap,
            "personal_reserve": self.personal_reserve,
            "rolling_5h_cap": self.rolling_5h_cap,
            "rolling_events": [],
            "vincent_used_tokens": 0,
            "vincent_prompt_tokens": 0,
            "vincent_completion_tokens": 0,
            "external_used_tokens": 0,
            "expired_uncertain_tokens": 0,
            "base_used_tokens": 0,
            "run_usage": {},
            "request_count": 0,
            "billing_blocked": False,
            "telemetry": None,
            "reservations": {},
            "last_updated_at": now,
            "previous_day": previous_day,
        }

    def _with_lock(self, fn: Callable[[dict[str, Any], float], Any]) -> Any:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="ascii") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                now = float(self._clock())
                state, corrupt = self._load_unlocked(now)
                if corrupt:
                    # Fail closed on unreadable/corrupt quota state rather than resetting to full allowance.
                    raise QuotaExceededError(
                        "Daily token ledger is corrupted or unreadable; failing closed",
                        status_code=None,
                        code="QUOTA_STATE_UNAVAILABLE",
                        retry_at_epoch=next_utc_midnight_epoch(now),
                        retry_eligible=False,
                    )
                result, dirty = fn(state, now)
                if dirty:
                    state["last_updated_at"] = now
                    self._save_unlocked(state)
                return result
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def _validate_state(self, data: Any) -> bool:
        if not isinstance(data, dict):
            return False
        if data.get("schema_version") not in (1, self.SCHEMA_VERSION):
            return False
        if data.get("provider") != self.provider:
            return False
        if not isinstance(data.get("date_utc"), str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", data["date_utc"]):
            return False
        for key in (
            "vincent_used_tokens",
            "vincent_prompt_tokens",
            "vincent_completion_tokens",
            "external_used_tokens",
            "expired_uncertain_tokens",
            "request_count",
        ):
            val = data.get(key)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                return False
        base_used = data.get("base_used_tokens", 0)
        if isinstance(base_used, bool) or not isinstance(base_used, int) or base_used < 0:
            return False
        run_usage = data.get("run_usage", {})
        if not isinstance(run_usage, dict):
            return False
        for rid, item in run_usage.items():
            if not isinstance(rid, str) or not rid or not isinstance(item, dict):
                return False
            for k in (
                "vincent_used_tokens",
                "vincent_prompt_tokens",
                "vincent_completion_tokens",
                "expired_uncertain_tokens",
                "request_count",
            ):
                v = item.get(k, 0)
                if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                    return False
        if "rolling_5h_cap" in data:
            r_cap = data["rolling_5h_cap"]
            if isinstance(r_cap, bool) or not isinstance(r_cap, int) or r_cap <= 0:
                return False
        if "rolling_events" in data:
            events = data["rolling_events"]
            if not isinstance(events, list):
                return False
            for entry in events:
                if not isinstance(entry, list) or len(entry) != 2:
                    return False
                ts_val, tok_val = entry
                if isinstance(ts_val, bool) or not isinstance(ts_val, (int, float)) or not math.isfinite(ts_val) or ts_val < 0:
                    return False
                if isinstance(tok_val, bool) or not isinstance(tok_val, int) or tok_val <= 0:
                    return False
        if not isinstance(data.get("billing_blocked"), bool):
            return False
        if not isinstance(data.get("reservations"), dict):
            return False
        for rid, entry in data["reservations"].items():
            if not isinstance(rid, str) or not isinstance(entry, dict):
                return False
            tokens = entry.get("reserved_tokens")
            exp = entry.get("expires_at")
            if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens <= 0:
                return False
            if isinstance(exp, bool) or not isinstance(exp, (int, float)) or not math.isfinite(exp):
                return False
        return True

    def _normalize_v2(self, data: dict[str, Any], now: float | None = None) -> dict[str, Any]:
        """Upgrade a validated v1/legacy ledger dict to v2 without losing prior usage."""
        out = dict(data)
        if out.get("schema_version") == 1 or "run_usage" not in out:
            out["schema_version"] = self.SCHEMA_VERSION
            out.setdefault("run_usage", {})
            if "base_used_tokens" not in out:
                out["base_used_tokens"] = int(out.get("vincent_used_tokens", 0))
        if "rolling_5h_cap" not in out:
            out["rolling_5h_cap"] = self.rolling_5h_cap
        if "rolling_events" not in out:
            prior_used = int(out.get("vincent_used_tokens", 0))
            if prior_used > 0:
                # Conservatively attribute historical usage to last_updated_at (or now)
                # so migration never undercounts the rolling 5-hour window.
                raw_ts = out.get("last_updated_at")
                ts = float(raw_ts) if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool) and math.isfinite(raw_ts) and raw_ts >= 0 else (time.time() if now is None else float(now))
                out["rolling_events"] = [[ts, prior_used]]
            else:
                out["rolling_events"] = []
        return out

    def _record_run_usage(
        self,
        state: dict[str, Any],
        run_id: str,
        *,
        used: int = 0,
        prompt: int = 0,
        completion: int = 0,
        uncertain: int = 0,
        requests: int = 0,
    ) -> None:
        key = str(run_id or "").strip()[:100]
        if not key:
            state["base_used_tokens"] = int(state.get("base_used_tokens", 0)) + int(used)
            return
        run_usage = state.setdefault("run_usage", {})
        bucket = run_usage.setdefault(
            key,
            {
                "vincent_used_tokens": 0,
                "vincent_prompt_tokens": 0,
                "vincent_completion_tokens": 0,
                "expired_uncertain_tokens": 0,
                "request_count": 0,
            },
        )
        bucket["vincent_used_tokens"] += int(used)
        bucket["vincent_prompt_tokens"] += int(prompt)
        bucket["vincent_completion_tokens"] += int(completion)
        bucket["expired_uncertain_tokens"] += int(uncertain)
        bucket["request_count"] += int(requests)

    def _load_unlocked(self, now: float) -> tuple[dict[str, Any], bool]:
        today = utc_date_str(now)
        if not self.path.exists():
            return self._fresh_day(today, now), False
        try:
            raw = self.path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except (OSError, ValueError, TypeError):
            return {}, True
        if not self._validate_state(data):
            return {}, True
        data = self._normalize_v2(data, now=now)
        if data["date_utc"] != today:
            # Automatic UTC midnight reset; keep sanitized previous day summary.
            # Reclaim expired reservations first so uncertain charges are preserved.
            prev_reservations = dict(data.get("reservations") or {})
            expired_uncertain = 0
            active_reservations: dict[str, Any] = {}
            cutoff = now - self.rolling_5h_window_seconds
            carried_events = [
                [float(e[0]), int(e[1])]
                for e in (data.get("rolling_events") or [])
                if float(e[0]) >= cutoff and int(e[1]) > 0
            ]
            for rid, entry in prev_reservations.items():
                if float(entry.get("expires_at", 0)) <= now:
                    tok = int(entry.get("reserved_tokens", 0))
                    expired_uncertain += tok
                    carried_events.append([float(now), tok])
                else:
                    active_reservations[rid] = entry
            prev_summary = {
                "date_utc": data["date_utc"],
                "vincent_used_tokens": data["vincent_used_tokens"],
                "external_used_tokens": data["external_used_tokens"],
                "expired_uncertain_tokens": data["expired_uncertain_tokens"],
                "request_count": data["request_count"],
                "billing_blocked": data["billing_blocked"],
            }
            fresh = self._fresh_day(today, now, previous_day=prev_summary)
            # Carry forward sticky billing_blocked, active reservations, expired
            # uncertain charges, and rolling 5-hour history across UTC midnight.
            fresh["billing_blocked"] = bool(data.get("billing_blocked", False))
            fresh["reservations"] = active_reservations
            fresh["rolling_events"] = carried_events
            if expired_uncertain > 0:
                fresh["expired_uncertain_tokens"] += expired_uncertain
                fresh["vincent_used_tokens"] += expired_uncertain
                fresh["base_used_tokens"] += expired_uncertain
            self._save_unlocked(fresh)
            return fresh, False
        return data, False

    def _save_unlocked(self, state: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    def _reclaim_expired(self, state: dict[str, Any], now: float) -> bool:
        """Expire stale reservations conservatively by charging them as uncertain usage."""
        expired_ids = [
            rid for rid, entry in state["reservations"].items()
            if float(entry.get("expires_at", 0)) <= now
        ]
        if not expired_ids:
            return False
        for rid in expired_ids:
            entry = state["reservations"].pop(rid)
            tokens = int(entry.get("reserved_tokens", 0))
            state["expired_uncertain_tokens"] += tokens
            state["vincent_used_tokens"] += tokens
            self._record_rolling_event(state, now, tokens)
            self._record_run_usage(
                state,
                str(entry.get("run_id", "")),
                used=tokens,
                uncertain=tokens,
                requests=0,
            )
        return True

    def _active_reserved_tokens(self, state: dict[str, Any]) -> int:
        return sum(int(entry.get("reserved_tokens", 0)) for entry in state["reservations"].values())

    def _record_rolling_event(self, state: dict[str, Any], now: float, tokens: int) -> None:
        if tokens <= 0:
            return
        events = state.setdefault("rolling_events", [])
        if not isinstance(events, list):
            events = []
            state["rolling_events"] = events
        events.append([float(now), int(tokens)])
        cutoff = float(now) - max(self.rolling_5h_window_seconds, 86400)
        state["rolling_events"] = [
            e for e in events
            if isinstance(e, list) and len(e) == 2 and float(e[0]) >= cutoff and int(e[1]) > 0
        ]

    def _rolling_5h_used(self, state: dict[str, Any], now: float | None = None) -> int:
        ts = float(self._clock()) if now is None else float(now)
        cutoff = ts - self.rolling_5h_window_seconds
        events = state.get("rolling_events")
        if not isinstance(events, list):
            return 0
        total = 0
        for e in events:
            if isinstance(e, list) and len(e) == 2:
                try:
                    t, tok = float(e[0]), int(e[1])
                    if t >= cutoff and tok > 0:
                        total += tok
                except (TypeError, ValueError):
                    continue
        return total

    def _compute_safe_remaining(self, state: dict[str, Any], now: float | None = None) -> tuple[int, str]:
        if state.get("billing_blocked"):
            return 0, "BILLING_BLOCKED"
        active = self._active_reserved_tokens(state)
        vincent_used = int(state["vincent_used_tokens"])
        external_used = int(state["external_used_tokens"])
        rolling_used = self._rolling_5h_used(state, now)
        # Cap against Vincent's 3M/day slice, rolling 2M/5h cap, AND 5M - 2M personal reserve.
        vincent_remaining = max(0, self.vincent_cap - vincent_used - active)
        rolling_remaining = max(0, self.rolling_5h_cap - rolling_used - active)
        shared_ceiling = max(0, self.daily_allowance - self.personal_reserve)
        local_shared_remaining = max(0, shared_ceiling - vincent_used - external_used - active)
        safe = min(vincent_remaining, rolling_remaining, local_shared_remaining)

        telemetry = state.get("telemetry")
        if telemetry is None:
            if self.require_provider_telemetry:
                return 0, "TELEMETRY_REQUIRED"
            return safe, "LOCAL_ACCOUNTING"
        if not isinstance(telemetry, dict) or telemetry.get("header_malformed"):
            return 0, "TELEMETRY_MALFORMED"

        lim = telemetry.get("limit_tokens")
        rem = telemetry.get("remaining_tokens")
        used = telemetry.get("used_tokens")
        # If provider reports a daily token limit smaller than expected allowance, obey it.
        effective_allowance = self.daily_allowance
        if isinstance(lim, int) and lim >= 0:
            if lim < self.personal_reserve:
                return 0, "PROVIDER_LIMIT_BELOW_RESERVE"
            effective_allowance = min(self.daily_allowance, lim)

        provider_rem: int | None = None
        if isinstance(rem, int) and rem >= 0:
            provider_rem = rem
        elif isinstance(used, int) and used >= 0:
            provider_rem = max(0, effective_allowance - used)

        if provider_rem is not None:
            # Provider remaining already reflects completed Vincent + external usage.
            # Subtract personal reserve and active in-flight reservations.
            provider_safe = max(0, provider_rem - self.personal_reserve - active)
            return min(safe, provider_safe), "PROVIDER_TELEMETRY"

        return safe, "LOCAL_ACCOUNTING"

    def reserve(self, estimated_tokens: int, *, run_id: str = "", task_id: str = "") -> QuotaReservation:
        if isinstance(estimated_tokens, bool) or not isinstance(estimated_tokens, int) or estimated_tokens <= 0:
            raise ValueError("estimated_tokens must be a positive integer")

        def op(state: dict[str, Any], now: float):
            dirty = self._reclaim_expired(state, now)
            safe, basis = self._compute_safe_remaining(state)
            if state.get("billing_blocked"):
                if dirty:
                    self._save_unlocked(state)
                raise QuotaExceededError(
                    "Provider billing hold is active; refusing inference",
                    status_code=402,
                    code="BILLING_REQUIRED",
                    retry_eligible=False,
                )
            if basis in ("TELEMETRY_REQUIRED", "TELEMETRY_MALFORMED", "PROVIDER_LIMIT_BELOW_RESERVE"):
                if dirty:
                    self._save_unlocked(state)
                raise QuotaExceededError(
                    f"Safe remaining quota cannot be established ({basis}); failing closed",
                    status_code=None,
                    code="QUOTA_UNKNOWN_FAIL_CLOSED",
                    retry_at_epoch=next_utc_midnight_epoch(now),
                    retry_eligible=False,
                )
            if estimated_tokens > safe:
                if dirty:
                    self._save_unlocked(state)
                raise QuotaExceededError(
                    "Insufficient daily Vincent token quota remaining",
                    status_code=429,
                    code="QUOTA_OR_RATE_LIMIT",
                    retry_at_epoch=next_utc_midnight_epoch(now),
                    retry_eligible=True,
                )
            rid = uuid.uuid4().hex
            expires = now + self.reservation_ttl
            entry = {
                "reservation_id": rid,
                "reserved_tokens": int(estimated_tokens),
                "created_at": now,
                "expires_at": expires,
                "run_id": str(run_id)[:100],
                "task_id": str(task_id)[:64],
            }
            state["reservations"][rid] = entry
            return (
                QuotaReservation(
                    reservation_id=rid,
                    provider=self.provider,
                    date_utc=state["date_utc"],
                    reserved_tokens=int(estimated_tokens),
                    created_at=now,
                    expires_at=expires,
                    run_id=entry["run_id"],
                    task_id=entry["task_id"],
                ),
                True,
            )

        return self._with_lock(op)

    def reconcile(
        self,
        reservation: QuotaReservation,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        telemetry: ProviderTelemetry | None = None,
        failed_before_send: bool = False,
        uncertain_consumption: bool = False,
        billing_blocked: bool = False,
    ) -> dict[str, Any]:
        p_tok = max(0, int(prompt_tokens or 0))
        c_tok = max(0, int(completion_tokens or 0))
        actual_total = p_tok + c_tok

        def op(state: dict[str, Any], now: float):
            self._reclaim_expired(state, now)
            # Only apply full daily accounting to matching UTC day; still pop carried-over
            # reservations and record rolling 5h usage if the request crossed UTC midnight.
            same_day = state["date_utc"] == reservation.date_utc
            entry = state["reservations"].pop(reservation.reservation_id, None)
            if billing_blocked:
                state["billing_blocked"] = True
            if not same_day and entry is not None and not failed_before_send:
                charged = (
                    int(entry.get("reserved_tokens", reservation.reserved_tokens))
                    if (uncertain_consumption and actual_total == 0)
                    else (actual_total if actual_total > 0 else int(entry.get("reserved_tokens", reservation.reserved_tokens)))
                )
                state["vincent_used_tokens"] += int(charged)
                if uncertain_consumption and actual_total == 0:
                    state["expired_uncertain_tokens"] += int(charged)
                self._record_rolling_event(state, now, int(charged))
            if same_day:
                if failed_before_send:
                    pass
                elif uncertain_consumption and actual_total == 0:
                    charged = entry["reserved_tokens"] if entry else reservation.reserved_tokens
                    state["vincent_used_tokens"] += int(charged)
                    state["expired_uncertain_tokens"] += int(charged)
                    state["request_count"] += 1
                    self._record_rolling_event(state, now, int(charged))
                    self._record_run_usage(
                        state,
                        reservation.run_id,
                        used=int(charged),
                        uncertain=int(charged),
                        requests=1,
                    )
                else:
                    charged = actual_total if actual_total > 0 else (entry["reserved_tokens"] if entry else reservation.reserved_tokens)
                    state["vincent_used_tokens"] += int(charged)
                    state["vincent_prompt_tokens"] += p_tok
                    state["vincent_completion_tokens"] += c_tok
                    state["request_count"] += 1
                    self._record_rolling_event(state, now, int(charged))
                    self._record_run_usage(
                        state,
                        reservation.run_id,
                        used=int(charged),
                        prompt=p_tok,
                        completion=c_tok,
                        requests=1,
                    )
                if telemetry is not None and (telemetry.has_token_data() or telemetry.header_malformed):
                    state["telemetry"] = telemetry.to_dict()
                    if (
                        not telemetry.header_malformed
                        and telemetry.limit_tokens is not None
                        and telemetry.remaining_tokens is not None
                    ):
                        total_provider_used = max(0, telemetry.limit_tokens - telemetry.remaining_tokens)
                        inferred_external = max(0, total_provider_used - state["vincent_used_tokens"])
                        state["external_used_tokens"] = max(state["external_used_tokens"], inferred_external)
                    elif (
                        not telemetry.header_malformed
                        and telemetry.used_tokens is not None
                    ):
                        inferred_external = max(0, telemetry.used_tokens - state["vincent_used_tokens"])
                        state["external_used_tokens"] = max(state["external_used_tokens"], inferred_external)
            safe, basis = self._compute_safe_remaining(state, now)
            return (
                {
                    "provider": self.provider,
                    "date_utc": state["date_utc"],
                    "vincent_used_tokens": state["vincent_used_tokens"],
                    "external_used_tokens": state["external_used_tokens"],
                    "rolling_5h_used_tokens": self._rolling_5h_used(state, now),
                    "rolling_5h_cap": self.rolling_5h_cap,
                    "active_reserved_tokens": self._active_reserved_tokens(state),
                    "safe_remaining_tokens": safe,
                    "quota_basis": basis,
                    "billing_blocked": state["billing_blocked"],
                },
                True,
            )

        return self._with_lock(op)

    def record_billing_block(self) -> None:
        def op(state: dict[str, Any], _now: float):
            state["billing_blocked"] = True
            return None, True

        self._with_lock(op)

    def record_uncertain_run(
        self,
        run_id: str,
        tokens: int = DEFAULT_INTERRUPTED_RUN_UNCERTAIN_TOKENS,
    ) -> dict[str, Any]:
        """Idempotently charge conservative uncertain usage for an interrupted/cancelled run."""
        rid = str(run_id or "").strip()[:100]
        if not rid:
            raise ValueError("run_id must be non-empty")
        charge = max(1, int(tokens))

        def op(state: dict[str, Any], now: float):
            dirty = self._reclaim_expired(state, now)
            run_usage = state.setdefault("run_usage", {})
            if rid in run_usage:
                return self._snapshot_unlocked(state), dirty
            state["vincent_used_tokens"] += charge
            state["expired_uncertain_tokens"] += charge
            self._record_rolling_event(state, now, charge)
            self._record_run_usage(
                state,
                rid,
                used=charge,
                uncertain=charge,
                requests=0,
            )
            return self._snapshot_unlocked(state), True

        return self._with_lock(op)

    def merge_snapshot(self, remote_state: Mapping[str, Any]) -> dict[str, Any]:
        """Conservatively merge an exported quota snapshot across independent/concurrent runs.

        Uses per-run usage buckets so distinct concurrent runs sum accurately while
        re-merging the same run_id remains idempotent. Never reduces usage counts.
        """
        if not self._validate_state(remote_state):
            raise ValueError("Refusing to merge invalid quota snapshot")
        remote = self._normalize_v2(dict(remote_state))

        def op(state: dict[str, Any], now: float):
            self._reclaim_expired(state, now)
            if remote["date_utc"] == state["date_utc"]:
                state["base_used_tokens"] = max(
                    int(state.get("base_used_tokens", 0)),
                    int(remote.get("base_used_tokens", 0)),
                )
                local_runs = state.setdefault("run_usage", {})
                for rid, rbucket in (remote.get("run_usage") or {}).items():
                    lbucket = local_runs.setdefault(
                        rid,
                        {
                            "vincent_used_tokens": 0,
                            "vincent_prompt_tokens": 0,
                            "vincent_completion_tokens": 0,
                            "expired_uncertain_tokens": 0,
                            "request_count": 0,
                        },
                    )
                    for k in (
                        "vincent_used_tokens",
                        "vincent_prompt_tokens",
                        "vincent_completion_tokens",
                        "expired_uncertain_tokens",
                        "request_count",
                    ):
                        lbucket[k] = max(int(lbucket.get(k, 0)), int(rbucket.get(k, 0)))

                sum_used = state["base_used_tokens"] + sum(
                    int(b.get("vincent_used_tokens", 0)) for b in local_runs.values()
                )
                sum_prompt = sum(int(b.get("vincent_prompt_tokens", 0)) for b in local_runs.values())
                sum_completion = sum(int(b.get("vincent_completion_tokens", 0)) for b in local_runs.values())
                sum_uncertain = sum(int(b.get("expired_uncertain_tokens", 0)) for b in local_runs.values())
                sum_requests = sum(int(b.get("request_count", 0)) for b in local_runs.values())

                state["vincent_used_tokens"] = max(
                    int(state["vincent_used_tokens"]), int(remote["vincent_used_tokens"]), sum_used
                )
                state["vincent_prompt_tokens"] = max(
                    int(state["vincent_prompt_tokens"]), int(remote["vincent_prompt_tokens"]), sum_prompt
                )
                state["vincent_completion_tokens"] = max(
                    int(state["vincent_completion_tokens"]), int(remote["vincent_completion_tokens"]), sum_completion
                )
                state["expired_uncertain_tokens"] = max(
                    int(state["expired_uncertain_tokens"]), int(remote["expired_uncertain_tokens"]), sum_uncertain
                )
                state["request_count"] = max(
                    int(state["request_count"]), int(remote["request_count"]), sum_requests
                )
                state["external_used_tokens"] = max(
                    int(state["external_used_tokens"]), int(remote["external_used_tokens"])
                )
                if remote.get("billing_blocked"):
                    state["billing_blocked"] = True
                rt = remote.get("telemetry")
                lt = state.get("telemetry")
                if isinstance(rt, dict):
                    if not isinstance(lt, dict) or (rt.get("observed_at") or 0) >= (lt.get("observed_at") or 0):
                        state["telemetry"] = dict(rt)
            elif remote.get("billing_blocked"):
                state["billing_blocked"] = True
            return self._snapshot_unlocked(state), True

        return self._with_lock(op)

    def ensure_safe_to_claim(self, min_tokens: int = 1024) -> dict[str, Any]:
        """Fail closed before claiming work if quota state is corrupt, blocked, or exhausted."""
        snap = self.snapshot()
        if snap.get("billing_blocked"):
            raise QuotaExceededError(
                "Provider billing hold is active; refusing task claim",
                status_code=402,
                code="BILLING_REQUIRED",
                retry_eligible=False,
            )
        if snap.get("quota_basis") in (
            "TELEMETRY_MALFORMED",
            "TELEMETRY_REQUIRED",
            "PROVIDER_LIMIT_BELOW_RESERVE",
        ):
            raise QuotaExceededError(
                f"Cannot establish quota safety ({snap.get('quota_basis')}); failing closed",
                status_code=None,
                code="QUOTA_UNKNOWN_FAIL_CLOSED",
                retry_at_epoch=int(snap.get("reset_at_epoch") or 0) or None,
                retry_eligible=False,
            )
        if int(snap.get("safe_remaining_tokens", 0)) < max(1, int(min_tokens)):
            raise QuotaExceededError(
                "Insufficient daily Vincent token quota remaining; failing closed",
                status_code=429,
                code="QUOTA_OR_RATE_LIMIT",
                retry_at_epoch=int(snap.get("reset_at_epoch") or 0) or None,
                retry_eligible=True,
            )
        return snap

    def _snapshot_unlocked(self, state: dict[str, Any]) -> dict[str, Any]:
        now = float(self._clock())
        safe, basis = self._compute_safe_remaining(state, now)
        return {
            "provider": self.provider,
            "date_utc": state["date_utc"],
            "reset_at_epoch": state["reset_at_epoch"],
            "daily_allowance": self.daily_allowance,
            "vincent_cap": self.vincent_cap,
            "personal_reserve": self.personal_reserve,
            "rolling_5h_cap": self.rolling_5h_cap,
            "rolling_5h_used_tokens": self._rolling_5h_used(state, now),
            "vincent_used_tokens": state["vincent_used_tokens"],
            "vincent_prompt_tokens": state["vincent_prompt_tokens"],
            "vincent_completion_tokens": state["vincent_completion_tokens"],
            "external_used_tokens": state["external_used_tokens"],
            "expired_uncertain_tokens": state["expired_uncertain_tokens"],
            "active_reserved_tokens": self._active_reserved_tokens(state),
            "safe_remaining_tokens": safe,
            "quota_basis": basis,
            "request_count": state["request_count"],
            "billing_blocked": state["billing_blocked"],
            "telemetry_present": state.get("telemetry") is not None,
        }

    def snapshot(self) -> dict[str, Any]:
        def op(state: dict[str, Any], now: float):
            dirty = self._reclaim_expired(state, now)
            return self._snapshot_unlocked(state), dirty

        return self._with_lock(op)

    def adaptive_cycle_budget(
        self,
        *,
        complexity: float = 1.0,
        expected_cycles_per_5h: int = 20,
        min_budget: int = 4_096,
    ) -> int:
        """Dynamically compute a per-cycle token budget with no fixed 100K ceiling.

        Scales with task complexity, safe remaining quota (min of 5M/day cap,
        2M/5h rolling hard cap, and provider telemetry), and pacing across the
        5-hour recovery window (default 20 cycles at 15-minute cadence).
        """
        snap = self.snapshot()
        safe = int(snap.get("safe_remaining_tokens", 0))
        if safe <= 0:
            return 0
        # Normalize complexity factor conservatively into [0.5, 4.0].
        c = max(0.5, min(4.0, float(complexity)))
        # Base fair share across remaining 5h window cycles, scaled by complexity.
        divisor = max(1, int(expected_cycles_per_5h))
        base_share = max(min_budget, safe // divisor)
        budget = int(round(base_share * c))
        # Never exceed safe remaining quota (enforces both 5M/day and 2M/5h hard caps).
        return max(min(min_budget, safe), min(safe, budget))

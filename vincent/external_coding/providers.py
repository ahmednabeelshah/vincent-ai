"""Authorized free-first multi-provider router for Vincent external coding.

Primary provider: Inferaft (deepseek-v4.1-flash, 5M/day free, 3M Vincent cap).
Fallback providers: existing configured authorized providers (Databricks Unity
Gateway, Gemini, Groq, OpenRouter strictly ':free' models only).

Never initiates paid inference, purchases credits, upgrades accounts, or
bypasses provider quotas.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .client import (
    AuthenticationError,
    CodingEngineError,
    ConfigurationError,
    DatabricksClient,
    ModelResponse,
    ModelUnavailableError,
    ProviderError,
    QuotaExceededError,
    TemporaryProviderUnavailableError,
)
from .inferaft import (
    INFERAFT_BASE_URL,
    INFERAFT_MODEL,
    InferaftClient,
    REASONING_PROFILES,
    SafeToolExecutor,
)
from .quota import (
    INFERAFT_DAILY_FREE_ALLOWANCE,
    INFERAFT_DEFAULT_VINCENT_CAP,
    INFERAFT_PERSONAL_RESERVE,
    DailyTokenLedger,
)

DEFAULT_PROVIDER_ORDER = ("inferaft", "databricks", "openrouter", "gemini", "groq")

# Existing authorized free-tier endpoints matching orchestrator.py and repo secrets.
FALLBACK_PROVIDER_SPECS: dict[str, dict[str, Any]] = {
    "gemini": {
        "env": "GEMINI_API_KEY",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "gemini-2.5-flash",
        "context_window": 1_048_576,
        "max_output_tokens": 8_192,
        "verified_free": False,
    },
    "groq": {
        "env": "GROQ_API_KEY",
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
        "context_window": 131_072,
        "max_output_tokens": 8_192,
        "verified_free": False,
    },
    "openrouter": {
        "env": "OPENROUTER_API_KEY",
        "base_url": "https://openrouter.ai/api/v1",
        "model": "openrouter/free",
        "context_window": 131_072,
        "max_output_tokens": 8_192,
        "verified_free": True,
    },
}


def _assert_free_openrouter_model(model: str) -> None:
    if model == "openrouter/free" or model.endswith(":free"):
        return
    raise ConfigurationError(f"Refusing non-free OpenRouter model: {model}")


class FreeOpenAICompatClient(InferaftClient):
    """Lightweight OpenAI-compatible client for authorized free-tier fallback providers."""

    def __init__(
        self,
        provider_name: str,
        api_key: str,
        *,
        base_url: str,
        model: str,
        context_window: int,
        max_output_tokens: int,
        verified_free: bool = False,
        timeout: float = 90.0,
    ):
        if provider_name == "openrouter":
            _assert_free_openrouter_model(model)
        super().__init__(
            api_key=api_key,
            base_url=base_url,
            model=model,
            timeout=timeout,
            ledger=None,
            context_window=context_window,
            max_output_tokens=max_output_tokens,
            min_request_interval_seconds=4.0,
        )
        self.provider_name = provider_name
        self.verified_free = verified_free

    def __enter__(self):
        if not self._token:
            raise ConfigurationError(f"{self.provider_name} API key is not configured")
        return self

    def complete(self, model: str | None, messages: Sequence[Mapping[str, Any]], **kwargs: Any):
        target = model or self.model
        if self.provider_name == "openrouter":
            _assert_free_openrouter_model(target)
        # Prevent free fallback models from entering continuation loops and exhausting cycle deadlines.
        kwargs.setdefault("allow_continuations", False)
        # Fallback providers may not support reasoning_effort; omit unless explicitly passed.
        kwargs.setdefault("reasoning_effort", None)
        return super().complete(target, messages, **kwargs)


def _client_provider_name(client: Any) -> str:
    return str(getattr(client, "provider_name", "databricks"))


class FallbackCodingClient:
    """Failover router trying Inferaft first, then existing authorized fallback providers."""

    supports_extended_options = True

    def __init__(self, providers: Sequence[Any], *, require_verified_free: bool = False):
        if not providers:
            raise ConfigurationError("No external coding provider is configured")
        filtered = [
            p for p in providers
            if not require_verified_free or bool(getattr(p, "verified_free", False))
        ]
        if not filtered:
            raise ConfigurationError("No verified-free external coding provider is configured")
        self.providers = list(filtered)
        self.request_diagnostics: list[dict[str, Any]] = []
        self.fallback_events: list[dict[str, Any]] = []
        self.current_stage = "initialization"
        self.last_http_status: int | None = None
        self.active_provider: str | None = None
        self.request_guard: Callable[[], None] | None = None
        self.research_coding_model: str | None = None
        self._entered: list[Any] = []
        self._disabled_providers: set[str] = set()
        self.cycle_token_budget: int | None = None
        self.cycle_tokens_used: int = 0

    @property
    def ledger(self) -> DailyTokenLedger | None:
        for p in self.providers:
            led = getattr(p, "ledger", None)
            if led is not None:
                return led
        return None

    def quota_snapshot(self) -> dict[str, Any] | None:
        led = self.ledger
        if led is None:
            return None
        try:
            return led.snapshot()
        except QuotaExceededError as exc:
            return {"provider": "inferaft", "error_code": exc.code, "safe_remaining_tokens": 0}

    def __enter__(self):
        usable = []
        for provider in self.providers:
            try:
                provider.__enter__()
                usable.append(provider)
                self._entered.append(provider)
            except ConfigurationError:
                continue
        if not usable:
            raise ConfigurationError("No configured external coding provider could be initialized")
        self.providers = usable
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        for provider in self._entered:
            try:
                provider.close()
            except Exception:
                pass
        self._entered.clear()

    def _sync_from(self, provider: Any) -> None:
        self.last_http_status = getattr(provider, "last_http_status", None)
        diags = getattr(provider, "request_diagnostics", None)
        if isinstance(diags, list):
            # Append only new diagnostic records since last sync.
            seen = getattr(provider, "_router_synced_len", 0)
            for item in diags[seen:]:
                entry = dict(item)
                entry.setdefault("provider", _client_provider_name(provider))
                self.request_diagnostics.append(entry)
            provider._router_synced_len = len(diags)
        prov_used = int(getattr(provider, "cycle_tokens_used", 0) or 0)
        synced_used = int(getattr(provider, "_router_synced_cycle_tokens", 0) or 0)
        delta_used = max(0, prov_used - synced_used)
        if delta_used > 0:
            self.cycle_tokens_used = int(getattr(self, "cycle_tokens_used", 0) or 0) + delta_used
            provider._router_synced_cycle_tokens = prov_used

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
    ) -> ModelResponse:
        if role not in REASONING_PROFILES and role not in ("reasoning", "coding", "debugging", "verification"):
            raise ConfigurationError("Unknown model role")
        if self.cycle_token_budget is not None and int(self.cycle_tokens_used) >= int(self.cycle_token_budget):
            raise QuotaExceededError(
                "Adaptive cycle token budget reached",
                status_code=429,
                code="CYCLE_BUDGET_REACHED",
                retry_eligible=False,
            )

        guard_error: list[BaseException] = []

        def checked_guard() -> None:
            if self.request_guard is None:
                return
            try:
                self.request_guard()
            except BaseException as exc:
                guard_error.append(exc)
                raise

        last_exc: Exception | None = None
        for idx, provider in enumerate(self.providers):
            name = _client_provider_name(provider)
            if name in self._disabled_providers:
                continue
            provider.current_stage = self.current_stage
            provider.request_guard = checked_guard if self.request_guard is not None else None
            if self.cycle_token_budget is not None:
                provider.cycle_token_budget = self.cycle_token_budget
                provider.cycle_tokens_used = int(self.cycle_tokens_used)
                provider._router_synced_cycle_tokens = int(self.cycle_tokens_used)
            # Only apply Databricks model routing overrides to DatabricksClient.
            if name == "databricks":
                provider.research_coding_model = self.research_coding_model
            try:
                if getattr(provider, "supports_extended_options", False):
                    resp = provider.complete_role(
                        role,
                        messages,
                        deadline=deadline,
                        stream=stream,
                        response_format=response_format,
                        tools=tools,
                        tool_executor=tool_executor,
                    )
                else:
                    resp = provider.complete_role(role, messages, deadline=deadline)
                self._sync_from(provider)
                self.active_provider = name
                return resp
            except (
                ConfigurationError,
                QuotaExceededError,
                AuthenticationError,
                ModelUnavailableError,
                TemporaryProviderUnavailableError,
                ProviderError,
                CodingEngineError,
            ) as exc:
                self._sync_from(provider)
                if guard_error:
                    raise guard_error[-1]
                code = str(getattr(exc, "code", "") or type(exc).__name__)
                # Never swallow policy/guard revocation, cycle budget/deadline limits, or secret-detection errors.
                if code in (
                    "OWNER_POLICY_UNAVAILABLE",
                    "OWNER_REVOKED",
                    "CYCLE_BUDGET_REACHED",
                    "CYCLE_DEADLINE",
                ) or "secret-like" in str(exc).lower():
                    raise
                if code in ("BILLING_REQUIRED", "AUTH_OR_PERMISSION", "QUOTA_STATE_UNAVAILABLE", "QUOTA_UNKNOWN_FAIL_CLOSED"):
                    self._disabled_providers.add(name)
                last_exc = exc
                remaining = [
                    _client_provider_name(p)
                    for p in self.providers[idx + 1 :]
                    if _client_provider_name(p) not in self._disabled_providers
                ]
                if remaining:
                    self.fallback_events.append(
                        {
                            "stage": self.current_stage,
                            "from_provider": name,
                            "to_provider": remaining[0],
                            "error_code": code,
                        }
                    )
                    continue
                raise

        if last_exc is not None:
            raise last_exc
        raise ConfigurationError("All configured external coding providers are unavailable")


def build_default_coding_client(
    *,
    state_dir: Path | str | None = None,
    databricks_cls: type = DatabricksClient,
    environ: Mapping[str, str] | None = None,
    run_id: str = "",
    task_id: str = "",
    require_verified_free: bool = True,
) -> Any:
    """Build the primary Inferaft client with verified-free-only fallback providers.

    Fallback providers without verified free eligibility (gemini, groq, and
    databricks when VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED != 'true')
    are disabled by default when require_verified_free=True.
    """
    env = os.environ if environ is None else environ
    raw_order = env.get("VINCENT_CODING_PROVIDER_ORDER", "")
    if raw_order.strip():
        order = tuple(p.strip().lower() for p in raw_order.split(",") if p.strip())
    else:
        order = DEFAULT_PROVIDER_ORDER

    allow_extra_fallbacks = env.get("VINCENT_ENABLE_FREE_FALLBACKS", "true").lower() not in ("0", "false", "no")
    databricks_free_confirmed = env.get("VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED", "").lower() == "true"
    providers: list[Any] = []
    seen: set[str] = set()

    for name in order:
        if name in seen:
            continue
        seen.add(name)
        if name == "inferaft":
            key = env.get("INFERAFT_API_KEY", "")
            if key:
                cap = INFERAFT_DEFAULT_VINCENT_CAP
                raw_cap = env.get("VINCENT_INFERAFT_DAILY_CAP", "")
                if raw_cap.isdigit():
                    cap = min(INFERAFT_DEFAULT_VINCENT_CAP, max(1, int(raw_cap)))
                ledger = (
                    DailyTokenLedger(
                        state_dir,
                        provider="inferaft",
                        daily_allowance=INFERAFT_DAILY_FREE_ALLOWANCE,
                        vincent_cap=cap,
                        personal_reserve=INFERAFT_PERSONAL_RESERVE,
                    )
                    if state_dir is not None
                    else None
                )
                providers.append(
                    InferaftClient(
                        api_key=key,
                        base_url=env.get("INFERAFT_BASE_URL", INFERAFT_BASE_URL) or INFERAFT_BASE_URL,
                        model=env.get("INFERAFT_MODEL", INFERAFT_MODEL) or INFERAFT_MODEL,
                        ledger=ledger,
                        run_id=run_id,
                        task_id=task_id,
                    )
                )
        elif name == "databricks":
            if require_verified_free and not databricks_free_confirmed:
                continue
            token = env.get("DATABRICKS_TOKEN", "")
            if token:
                client = databricks_cls(token=token)
                if databricks_free_confirmed:
                    try:
                        client.verified_free = True
                    except Exception:
                        pass
                providers.append(client)
        elif name in FALLBACK_PROVIDER_SPECS and allow_extra_fallbacks:
            spec = FALLBACK_PROVIDER_SPECS[name]
            if require_verified_free and not bool(spec["verified_free"]):
                continue
            key = env.get(spec["env"], "")
            if key:
                providers.append(
                    FreeOpenAICompatClient(
                        name,
                        api_key=key,
                        base_url=spec["base_url"],
                        model=spec["model"],
                        context_window=spec["context_window"],
                        max_output_tokens=spec["max_output_tokens"],
                        verified_free=bool(spec["verified_free"]),
                    )
                )

    if not providers:
        if require_verified_free:
            raise ConfigurationError("No verified-free external coding provider is configured")
        # Preserve legacy error behavior when no provider secrets exist.
        return databricks_cls(token=env.get("DATABRICKS_TOKEN", ""))
    return FallbackCodingClient(providers, require_verified_free=require_verified_free)

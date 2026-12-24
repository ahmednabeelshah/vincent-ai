"""Databricks-hosted external coding lane for Vincent AI."""
from .client import (
    UNITY_GATEWAY_BASE_URL,
    MODEL_REGISTRY,
    SUPPLEMENTARY_MODELS,
    DatabricksClient,
    CodingEngineError,
    ConfigurationError,
    ContextWindowError,
    ProviderError,
    ModelUnavailableError,
    QuotaExceededError,
    AuthenticationError,
)
from .pipeline import (
    CodingCandidate,
    ExternalCodingPipeline,
    make_fingerprint,
    validate_editable_paths,
    validate_context_paths,
    validate_patch,
    extract_unified_diff,
    split_source_file,
    pack_context,
)

from .quota import (
    INFERAFT_DAILY_FREE_ALLOWANCE,
    INFERAFT_DEFAULT_VINCENT_CAP,
    INFERAFT_PERSONAL_RESERVE,
    DailyTokenLedger,
    ProviderTelemetry,
    QuotaReservation,
    parse_quota_headers,
)
from .inferaft import (
    INFERAFT_BASE_URL,
    INFERAFT_MODEL,
    INFERAFT_CHECKPOINT,
    INFERAFT_CONTEXT_WINDOW,
    INFERAFT_MAX_OUTPUT_TOKENS,
    InferaftClient,
    SafeToolExecutor,
    SAFE_READONLY_TOOLS,
    REASONING_PROFILES,
    optimize_context_messages,
    parse_sse_stream,
)
from .providers import (
    FallbackCodingClient,
    FreeOpenAICompatClient,
    build_default_coding_client,
)

__all__ = [
    "UNITY_GATEWAY_BASE_URL", "MODEL_REGISTRY", "SUPPLEMENTARY_MODELS",
    "DatabricksClient", "CodingEngineError", "ConfigurationError",
    "ContextWindowError", "ProviderError", "ModelUnavailableError",
    "QuotaExceededError", "AuthenticationError", "CodingCandidate",
    "ExternalCodingPipeline", "make_fingerprint", "validate_editable_paths",
    "validate_context_paths", "validate_patch", "extract_unified_diff", "split_source_file", "pack_context",
    "INFERAFT_DAILY_FREE_ALLOWANCE", "INFERAFT_DEFAULT_VINCENT_CAP", "INFERAFT_PERSONAL_RESERVE",
    "DailyTokenLedger", "ProviderTelemetry", "QuotaReservation", "parse_quota_headers",
    "INFERAFT_BASE_URL", "INFERAFT_MODEL", "INFERAFT_CHECKPOINT",
    "INFERAFT_CONTEXT_WINDOW", "INFERAFT_MAX_OUTPUT_TOKENS",
    "InferaftClient", "SafeToolExecutor", "SAFE_READONLY_TOOLS", "REASONING_PROFILES",
    "optimize_context_messages", "parse_sse_stream",
    "FallbackCodingClient", "FreeOpenAICompatClient", "build_default_coding_client",
]

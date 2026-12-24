"""Safe, stage-aware diagnostics for the Databricks coding lane."""
from __future__ import annotations
import json

from .client import (
    AuthenticationError, ContextWindowError, EmptyModelResponse, ModelUnavailableError,
    ProviderError, QuotaExceededError,
)


def classify_error(exc: BaseException, stage: str) -> str:
    """Return a bounded category only; never serialize exception text."""
    code = str(getattr(exc, "code", "") or "").upper()
    if isinstance(exc, QuotaExceededError) or code in {"QUOTA_OR_RATE_LIMIT", "QUOTA_EXCEEDED"}:
        return "QUOTA"
    if code == "TEMPORARY_UNAVAILABLE":
        return "TEMPORARY_UNAVAILABLE"
    if isinstance(exc, AuthenticationError) or code == "AUTH_OR_PERMISSION":
        return "AUTH_OR_PERMISSION"
    if isinstance(exc, ContextWindowError) or code in {"CONTEXT_OVERFLOW", "CYCLE_DEADLINE"}:
        return "CONTEXT"
    if isinstance(exc, EmptyModelResponse) or isinstance(exc, json.JSONDecodeError) or code in {"MALFORMED_RESPONSE", "MISSING_CHOICE", "EMPTY_RESPONSE"}:
        return "MODEL_RESPONSE"
    if isinstance(exc, ModelUnavailableError) or code == "MODEL_NOT_FOUND":
        return "MODEL_UNAVAILABLE"
    if isinstance(exc, ProviderError):
        if code in {"TRANSPORT_ERROR", "TIMEOUT", "CYCLE_DEADLINE"}:
            return "TRANSPORT"
        return "PROVIDER"
    if stage in {"patch_validation", "correction_validation"}:
        return "PATCH_VALIDATION"
    if stage in {"review", "review_verdict"}:
        return "REVIEW"
    if stage in {"generation", "analysis", "context_summary"}:
        return "MODEL_RESPONSE"
    return "ENGINE"


def safe_request_record(*, stage: str, model: str, http_status=None,
                        input_tokens: int = 0, output_tokens: int = 0,
                        completion_status: str = "FAILED", error_category=None) -> dict:
    return {
        "stage": str(stage)[:40],
        "model": str(model)[:100],
        "http_status": http_status if isinstance(http_status, int) else None,
        "input_tokens": max(0, int(input_tokens or 0)),
        "output_tokens": max(0, int(output_tokens or 0)),
        "completion_status": str(completion_status)[:32],
        "error_category": str(error_category)[:40] if error_category else None,
    }

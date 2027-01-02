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
    if code.startswith("PATCH_"):
        return "PATCH_VALIDATION"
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

def summarize_model_usage(requests) -> dict:
    """Aggregate only allowlisted request metadata; never persist prompts or responses."""
    by_model = {}
    by_stage = {}
    total = {"request_count": 0, "input_tokens": 0, "output_tokens": 0}
    for item in requests if isinstance(requests, (list, tuple)) else ():
        if not isinstance(item, dict):
            continue
        model = str(item.get("model", "unknown"))
        model = model if len(model) <= 100 and all(c.isalnum() or c in "._-" for c in model) else "unknown"
        stage = str(item.get("stage", "unknown"))
        stage = stage if len(stage) <= 40 and stage.replace("_", "").isalnum() else "unknown"
        try:
            input_tokens = max(0, int(item.get("input_tokens", 0) or 0))
            output_tokens = max(0, int(item.get("output_tokens", 0) or 0))
        except (TypeError, ValueError, OverflowError):
            input_tokens = output_tokens = 0
        for bucket, key in ((by_model, model), (by_stage, stage)):
            entry = bucket.setdefault(key, {"requests": 0, "input_tokens": 0, "output_tokens": 0})
            entry["requests"] += 1
            entry["input_tokens"] += input_tokens
            entry["output_tokens"] += output_tokens
        total["request_count"] += 1
        total["input_tokens"] += input_tokens
        total["output_tokens"] += output_tokens
    return {**total, "by_model": by_model, "by_stage": by_stage}


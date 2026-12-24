"""Groq Free-tier adapter for Vincent's existing external coding engine.

The adapter is intentionally opt-in. The owner must verify the Groq organization
is on the Free tier and attest that the selected models are covered by its
fee-free allowance before setting VINCENT_GROQ_FREE_TIER_CONFIRMED=true.
"""
from __future__ import annotations
import os
from .client import (
    DatabricksClient, ConfigurationError,
)

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL_REGISTRY = {
    "reasoning": "openai/gpt-oss-120b",
    "coding": "qwen/qwen3.8-27b",
    "debugging": "openai/gpt-oss-20b",
    "verification": "openai/gpt-oss-120b",
}
GROQ_FALLBACKS = {
    "reasoning": ("openai/gpt-oss-20b",),
    "coding": ("openai/gpt-oss-120b",),
    "debugging": ("qwen/qwen3.8-27b",),
    "verification": (),
}
GROQ_CONTEXT_WINDOWS = {
    "openai/gpt-oss-120b": 131072,
    "openai/gpt-oss-20b": 131072,
    "qwen/qwen3.8-27b": 131072,
}

class GroqClient(DatabricksClient):
    """OpenAI-compatible Groq client; never falls back to a paid provider."""
    model_registry = GROQ_MODEL_REGISTRY
    role_fallbacks = GROQ_FALLBACKS
    extra_models = tuple(GROQ_MODEL_REGISTRY.values()) + tuple(
        model for values in GROQ_FALLBACKS.values() for model in values
    )
    context_windows = GROQ_CONTEXT_WINDOWS

    def __init__(self, token=None, *, base_url=GROQ_BASE_URL, timeout=120):
        key = token if token is not None else os.environ.get("GROQ_API_KEY", "")
        super().__init__(key, base_url=base_url, timeout=timeout)

    def __enter__(self):
        if os.environ.get("VINCENT_GROQ_FREE_TIER_CONFIRMED", "").lower() != "true":
            raise ConfigurationError(
                "Groq inference held: owner has not confirmed Free-tier zero-charge coverage"
            )
        if not self._token:
            raise ConfigurationError("GROQ_API_KEY is not configured")
        return self

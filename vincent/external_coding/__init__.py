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

__all__ = [
    "UNITY_GATEWAY_BASE_URL", "MODEL_REGISTRY", "SUPPLEMENTARY_MODELS",
    "DatabricksClient", "CodingEngineError", "ConfigurationError",
    "ContextWindowError", "ProviderError", "ModelUnavailableError",
    "QuotaExceededError", "AuthenticationError", "CodingCandidate",
    "ExternalCodingPipeline", "make_fingerprint", "validate_editable_paths",
    "validate_context_paths", "validate_patch", "extract_unified_diff", "split_source_file", "pack_context",
]

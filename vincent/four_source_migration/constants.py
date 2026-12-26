"""Locked constants and invariants for Vincent AI four-source neural weight migration."""
from __future__ import annotations

PARENT_SHA256 = "bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661"
CHECKPOINT_SCHEMA = "vincent-native-heterogeneous-lm-v1"
MIGRATION_SCHEMA = "vincent-four-source-migration-v1"

APPROVED_SOURCES: dict[str, str] = {
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": "8108c1f477ea07125394e8be834696f6f9b13cfe",
    "zai-org/GLM-5.3": "ba32f8c19c8738e2c57c71798c601d477a7bf844",
    "moonshotai/Kimi-K3.1-Pro": "c51ef0766d2cef8b78c972f97710245f9866c939",
    "Qwen/Qwen4-35B-A3B": "c93e56b88723044caa5fb44d752795e41f7a0cc8",
}

PRESERVED_SOURCE_REPO = "zai-org/GLM-5.3"
REPLACEMENT_SOURCE_ORDER: tuple[str, ...] = (
    "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "Qwen/Qwen4-35B-A3B",
    "moonshotai/Kimi-K3.1-Pro",
)

EXPECTED_COUNTS: dict[str, int] = {
    "total": 617_426_443,
    "trainable": 73_586_059,
    "frozen": 543_840_384,
}
EXPECTED_QUANT_SCALE_METADATA = 177_957
EXPECTED_PHYSICAL_ELEMENTS = 617_604_400
EXPECTED_QUANT_SCALE_METADATA = 177_957
EXPECTED_TENSOR_COUNT = 645
EXPECTED_SLOTS = 27
EXPECTED_EXPANSION_BLOCKS = 56

DEFAULT_PARENT_PATH = "/Volumes/workspace/default/vincent_parent_readonly/native_sampled_recovery_v9b"
DEFAULT_PUBLISH_BASE = "/Volumes/workspace/default/vincent_checkpoint_sync"
DEFAULT_STAGE_DIR = "/local_disk0/tmp/vincent_four_source_stage"

DTYPE_BYTES: dict[str, int] = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "F8_E4M3": 1,
    "F8_E4M3FN": 1,
    "F8_E8M0": 1,
    "F8_E8M0FNU": 1,
    "BOOL": 1,
}

# Verified exact-shape anchor overrides proven on live Databricks CPU run 982547185716019.
# Keys are (layer, slot) -> (approved_repo, list of (tensor_member_prefix, source_key, row_start, row_count)).
# row_start=None means 1D/full tensor.
VERIFIED_ANCHOR_MAPPINGS: dict[tuple[int, int], tuple[str, list[tuple[str, str, int | None, int | None]]]] = {
    (0, 6): (
        "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        [
            ("base.norm_weight", "layers.24.attn_norm.weight", None, None),
            ("blocks.0.weight", "layers.24.attn.indexer.wq_b.weight", 2112, 128),
            ("blocks.1.weight", "layers.24.attn.indexer.wq_b.weight", 2240, 128),
        ],
    ),
    (1, 1): (
        "Qwen/Qwen4-35B-A3B",
        [
            ("base.weight", "model.language_model.layers.0.linear_attn.out_proj.weight", 0, 128),
            ("blocks.0.weight", "model.language_model.layers.1.linear_attn.out_proj.weight", 128, 128),
            ("blocks.1.weight", "model.language_model.layers.2.linear_attn.out_proj.weight", 256, 128),
        ],
    ),
}

# Preferred architectural assignment for excluded original repositories so source
# families remain semantically aligned wherever possible.
ORIGINAL_REPO_TO_APPROVED: dict[str, str] = {
    "zai-org/GLM-5.3": "zai-org/GLM-5.3",
    "zai-org/GLM-5": "zai-org/GLM-5.3",
    "zai-org/GLM-4.7": "zai-org/GLM-5.3",
    "zai-org/GLM-4.6": "zai-org/GLM-5.3",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "deepseek-ai/DeepSeek-V3.2": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "deepseek-ai/DeepSeek-V3.1": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "moonshotai/Kimi-K3.1-Pro": "moonshotai/Kimi-K3.1-Pro",
    "moonshotai/Kimi-K3": "moonshotai/Kimi-K3.1-Pro",
    "moonshotai/Kimi-K2.5": "moonshotai/Kimi-K3.1-Pro",
    "moonshotai/Kimi-K2-Thinking": "moonshotai/Kimi-K3.1-Pro",
    "Qwen/Qwen3-VL-235B-A22B-Instruct": "Qwen/Qwen4-35B-A3B",
    "Qwen/Qwen3-235B-A22B-Instruct-2507": "Qwen/Qwen4-35B-A3B",
    "Qwen/Qwen3-Coder-480B-A35B-Instruct": "Qwen/Qwen4-35B-A3B",
    "MiniMaxAI/MiniMax-M2": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "MiniMaxAI/MiniMax-M2.1": "moonshotai/Kimi-K3.1-Pro",
    "MiniMaxAI/MiniMax-M2.5": "Qwen/Qwen4-35B-A3B",
    "MiniMaxAI/MiniMax-M3": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "MiniMaxAI/MiniMax-M3.1-Flash": "Qwen/Qwen4-35B-A3B",
    "openai/gpt-oss-120b": "moonshotai/Kimi-K3.1-Pro",
    "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16": "Qwen/Qwen4-35B-A3B",
    "mistralai/Devstral-2-123B-Instruct-2512": "Qwen/Qwen4-35B-A3B",
    "mistralai/Mistral-Large-3-675B-Instruct-2512": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "mistralai/Mistral-Large-4-1T-A52B": "moonshotai/Kimi-K3.1-Pro",
    "reflection/Beam-1.0-501B-A23B": "moonshotai/Kimi-K3.1-Pro",
    "Amazon-FMR/Ergo-bf16": "Qwen/Qwen4-35B-A3B",
}

SUPPORTED_EXPANSION_KINDS: frozenset[str] = frozenset(
    {
        "swiglu_expert",
        "kimi_situ_expert",
        "linear_projection_slice",
        "clamped_swiglu_expert",
        "mamba2_ssm_block",
        "mla_latent_block",
    }
)

# License notices required for downstream commercial review.
SOURCE_LICENSE_NOTICES: dict[str, dict[str, str]] = {
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": {"license": "mit", "commercial_review": "standard_notice"},
    "Qwen/Qwen4-35B-A3B": {"license": "apache-2.0", "commercial_review": "standard_notice"},
    "zai-org/GLM-5.3": {"license": "custom", "commercial_review": "retain_notice_review_thresholds"},
    "moonshotai/Kimi-K3.1-Pro": {"license": "custom", "commercial_review": "retain_notice_review_thresholds"},
}

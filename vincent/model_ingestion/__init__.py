"""Selective source-weight ingestion primitives. Checkpoint mutation is deliberately external."""
from .native_ingestion import (
    BridgeFit, CandidateBank, ExtractedTensor, HTTPRangeSource, MemoryRangeSource,
    RangeReadError, SafetensorsIndex, TensorDescriptor, build_isolated_candidate,
    build_matched_experiment_spec, decode_deepseek_expert, decode_deepseek_fp4,
    decode_scale_bytes, evaluate_matched_metrics, extract_axis0,
    extract_deepseek_expert_projection, extract_named_tensor, extract_qwen4_expert,
    extracted_to_torch, extract_indexed_tensor, fit_paired_bridge, read_safetensors_index,
    resolve_weight_shards, split_qwen4_expert,
)

"""Vincent AI V11 — Complete Governance Ledger & Knowledge-Transfer Audit.

Maintains the authoritative verbatim inventory of:
- All 27 active model candidates (``active_source_terms_summary_2026-12-13.json``, Muse excluded)
- All 29 dataset candidates (``frontier_dataset_registry.json`` & ``dataset_evidence_receipt_2026-12-13.json``)
- Historical V7-V9B baseline statistics (``v10_evidence_stats.json``) and structured split receipt

Enforces strict admission governance:
- Registration and declared license labels are NEVER admission.
- Every dataset starts with ``training_approved=False`` and ``admitted=False``.
- Identifies eligible knowledge-transfer opportunities conditioned on independent
  upstream rights verification, tokenizer compatibility, and hardware constraints
  (CPU-first screening vs single NVIDIA A10G 24 GiB).
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "ModelCandidateRecord",
    "DatasetCandidateRecord",
    "HISTORICAL_BASELINE_V7_V9B",
    "STRUCTURED_REFERENCE_SPLIT",
    "REGISTERED_MODELS_27",
    "REGISTERED_DATASETS_29",
    "build_model_transfer_audit",
    "build_dataset_transfer_audit",
    "build_complete_governance_ledger",
    "verify_admission_gate",
    "render_audit_markdown",
]


@dataclass(frozen=True)
class ModelCandidateRecord:
    """Single registered model candidate from active_source_terms_summary_2026-12-13.json."""

    repo: str
    declared_license: str
    evidence_status: str
    admitted: bool
    architecture_family: str
    estimated_total_params_b: Optional[float]
    estimated_active_params_b: Optional[float]
    tokenizer_family: str
    primary_domains: Tuple[str, ...]
    a10g_live_logit_feasible: bool
    recommended_transfer_mode: str
    governance_tier: str
    required_gates: Tuple[str, ...]


@dataclass(frozen=True)
class DatasetCandidateRecord:
    """Single registered dataset candidate from frontier_dataset_registry.json."""

    repo: str
    domains: Tuple[str, ...]
    triage: str
    evidence_status: str
    training_approved: bool
    admitted: bool
    recommended_transfer_mode: str
    eligibility_status: str
    blocking_reasons: Tuple[str, ...]
    required_gates: Tuple[str, ...]


HISTORICAL_BASELINE_V7_V9B: Dict[str, Any] = {
    "source": "docs/results/v10_evidence_stats.json",
    "schema": "vincent.v10.evidence_stats.v1",
    "warning": (
        "These are V7-V9B historical results, NOT a measured V10 or V11 baseline. "
        "No actual V10 accuracy may be assumed from this pack."
    ),
    "versions": {
        "V7": {"overall_correct": 12, "overall_total": 176, "scanner_correct": 8, "scanner_total": 20, "non_scanner_correct": 4, "non_scanner_total": 156, "mcnemar_p_vs_v7": None},
        "V8": {"overall_correct": 9, "overall_total": 176, "scanner_correct": 9, "scanner_total": 20, "non_scanner_correct": 0, "non_scanner_total": 156, "mcnemar_p_vs_v7": 0.629058837890625},
        "V9": {"overall_correct": 10, "overall_total": 176, "scanner_correct": 10, "scanner_total": 20, "non_scanner_correct": 0, "non_scanner_total": 156, "mcnemar_p_vs_v7": 0.79052734375},
        "V9B": {"overall_correct": 12, "overall_total": 176, "scanner_correct": 8, "scanner_total": 20, "non_scanner_correct": 4, "non_scanner_total": 156, "mcnemar_p_vs_v7": 1.0},
    },
    "scanner_controls": {
        "majority_always_0_correct": 11,
        "majority_always_0_total": 20,
        "always_1_correct": 9,
        "always_1_total": 20,
        "chance_expected": 10,
        "chance_total": 20,
        "any_prior_version_exceeds_majority": False,
    },
    "zero_accuracy_families": [
        "add",
        "funding",
        "margin",
        "microstructure",
        "multiply",
        "research",
        "sizing",
    ],
    "v10_training_receipt": {
        "steps_completed": 1024,
        "steps_total": 1024,
        "candidate_manifest_sha256": "482adcf4a2c7d661bea4b181df4b62d0df9288f9cffd938bd182b5c6335e3566",
        "eval_slot_1_saved_records": 267,
        "eval_slot_2_status_at_snapshot": "submitted",
        "final_quality_accepted": False,
    },
}


STRUCTURED_REFERENCE_SPLIT: Dict[str, Any] = {
    "source": "vincent/neural_fusion/structured_split_receipt_2026-12-13.json",
    "status": "STRUCTURED_REFERENCE_SPLIT_REPAIRED",
    "prior_sha256": "de12fa2bb561a5d7d753b5167fe18cbaac0ce2ebd53b90fd96dbf40376245a3c",
    "output_sha256": "de12fa2bb561a5d7d753b5167fe18cbaac0ce2ebd53b90fd96dbf40376245a3c",
    "retained_rows": 30509,
    "coverage": {
        "parameter_signature": 29990,
        "trade_id": 510,
        "timed_trade": 510,
        "unstructured": 9,
    },
    "heldout_inventory": {
        "heldout_parameter_signatures": 4718,
        "heldout_trade_ids": 57,
        "earliest_heldout_trade_created_ms": 1796533374783,
        "heldout_unstructured_rows": 14,
    },
    "arbitrary_semantic_equivalence_verified": False,
    "training_performed": False,
}


_RAW_MODELS_27: Tuple[Tuple[str, str, str, Optional[float], Optional[float], str, Tuple[str, ...]], ...] = (
    ("zai-org/GLM-5", "mit", "moe_transformer", None, None, "byte_bpe", ("reasoning", "math", "code", "general")),
    ("deepseek-ai/DeepSeek-V3.2", "mit", "mla_moe_transformer", 671.0, 37.0, "byte_bpe", ("reasoning", "math", "code")),
    ("moonshotai/Kimi-K2-Thinking", "other", "mla_moe_transformer", 1000.0, 32.0, "byte_bpe", ("reasoning", "math", "agentic")),
    ("openai/gpt-oss-120b", "apache-2.0", "moe_transformer", 120.0, None, "byte_bpe", ("reasoning", "math", "code", "instruction")),
    ("zai-org/GLM-4.7", "mit", "transformer", None, None, "byte_bpe", ("reasoning", "code", "instruction")),
    ("deepseek-ai/DeepSeek-V3.1", "mit", "mla_moe_transformer", 671.0, 37.0, "byte_bpe", ("reasoning", "math", "code")),
    ("Qwen/Qwen3-235B-A22B-Instruct-2507", "apache-2.0", "moe_transformer", 235.0, 22.0, "byte_bpe", ("reasoning", "math", "code", "instruction")),
    ("nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16", "other", "hybrid_mamba_moe", 120.0, 12.0, "byte_bpe", ("reasoning", "math", "code")),
    ("zai-org/GLM-4.6", "mit", "transformer", None, None, "byte_bpe", ("reasoning", "code", "instruction")),
    ("Qwen/Qwen3-Coder-480B-A35B-Instruct", "apache-2.0", "moe_transformer", 480.0, 35.0, "byte_bpe", ("code", "debugging", "instruction")),
    ("mistralai/Devstral-2-123B-Instruct-2512", "other", "dense_transformer", 123.0, 123.0, "sentencepiece", ("code", "debugging", "agentic")),
    ("MiniMaxAI/MiniMax-M2.5", "other", "lightning_moe", None, None, "byte_bpe", ("reasoning", "long_context", "code")),
    ("MiniMaxAI/MiniMax-M2.1", "other", "lightning_moe", None, None, "byte_bpe", ("reasoning", "long_context", "code")),
    ("MiniMaxAI/MiniMax-M2", "other", "lightning_moe", None, None, "byte_bpe", ("reasoning", "long_context")),
    ("moonshotai/Kimi-K2.5", "other", "mla_moe_transformer", None, None, "byte_bpe", ("reasoning", "long_context", "code")),
    ("mistralai/Mistral-Large-3-675B-Instruct-2512", "apache-2.0", "moe_transformer", 675.0, None, "sentencepiece", ("reasoning", "code", "instruction")),
    ("Qwen/Qwen3-VL-235B-A22B-Instruct", "apache-2.0", "vlm_moe_transformer", 235.0, 22.0, "byte_bpe", ("multimodal", "reasoning", "math")),
    ("moonshotai/Kimi-K3.1-Pro", "other", "mla_moe_transformer", None, None, "byte_bpe", ("reasoning", "math", "code")),
    ("moonshotai/Kimi-K3", "other", "mla_moe_transformer", None, None, "byte_bpe", ("reasoning", "code")),
    ("zai-org/GLM-5.3", "other", "moe_transformer", None, None, "byte_bpe", ("reasoning", "code")),
    ("deepseek-ai/DeepSeek-V4.1-Flash-1017", "mit", "mla_moe_transformer", None, None, "byte_bpe", ("reasoning", "code", "fast_inference")),
    ("Amazon-FMR/Ergo-bf16", "other", "transformer", None, None, "unknown", ("reasoning", "general")),
    ("mistralai/Mistral-Large-4-1T-A52B", "other", "moe_transformer", 1000.0, 52.0, "sentencepiece", ("reasoning", "math", "code")),
    ("reflection/Beam-1.0-501B-A23B", "apache-2.0", "moe_transformer", 501.0, 23.0, "byte_bpe", ("reasoning", "math", "code")),
    ("nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16", "other", "hybrid_mamba_moe", 550.0, 55.0, "byte_bpe", ("reasoning", "math", "code")),
    ("MiniMaxAI/MiniMax-M3.1-Flash", "other", "lightning_moe", None, None, "byte_bpe", ("reasoning", "long_context")),
    ("MiniMaxAI/MiniMax-M3", "other", "lightning_moe", None, None, "byte_bpe", ("reasoning", "long_context")),
)


def _classify_model(
    repo: str,
    declared_license: str,
    arch: str,
    total_b: Optional[float],
    active_b: Optional[float],
    tok_family: str,
    domains: Tuple[str, ...],
) -> ModelCandidateRecord:
    permissive_declared = declared_license in ("mit", "apache-2.0")
    # Every model >= 100B (or unspecified frontier scale) cannot load live on a single 24 GiB A10G.
    # Offline pre-cached teacher outputs (preferring sequence-level unless verified sparse logits exist)
    # are required for A10G / CPU-first student distillation.
    a10g_live_feasible = False
    if permissive_declared:
        tier = "PRIORITY_1_PENDING_FULL_LICENSE_AND_ARTIFACT_AUDIT"
        mode = "offline_cached_sequence_or_topk_logits"
        gates = (
            "verify_full_upstream_license_text_beyond_declared_label",
            "pin_40hex_source_revision_and_tokenizer_sha256",
            "generate_offline_cached_train_only_shard_with_sha256",
            "verify_cross_tokenizer_byte_span_coverage_or_use_sequence_level",
            "confirm_zero_heldout_leakage_exact_and_ngram",
        )
    else:
        tier = "HOLD_CUSTOM_LICENSE_TERMS_REVIEW_REQUIRED"
        mode = "blocked_until_license_signoff_then_sequence_level_cache"
        gates = (
            "legal_and_distillation_clause_review_for_other_license",
            "verify_no_model_output_distillation_restriction",
            "pin_40hex_source_revision_and_tokenizer_sha256",
            "generate_offline_cached_train_only_shard_with_sha256",
            "confirm_zero_heldout_leakage_exact_and_ngram",
        )
    return ModelCandidateRecord(
        repo=repo,
        declared_license=declared_license,
        evidence_status="PINNED_SOURCE_DOCUMENT_EVIDENCE",
        admitted=False,
        architecture_family=arch,
        estimated_total_params_b=total_b,
        estimated_active_params_b=active_b,
        tokenizer_family=tok_family,
        primary_domains=domains,
        a10g_live_logit_feasible=a10g_live_feasible,
        recommended_transfer_mode=mode,
        governance_tier=tier,
        required_gates=gates,
    )


REGISTERED_MODELS_27: Tuple[ModelCandidateRecord, ...] = tuple(
    _classify_model(*row) for row in _RAW_MODELS_27
)


_RAW_DATASETS_29: Tuple[Tuple[str, Tuple[str, ...], str, str], ...] = (
    ("Manusagents/GPT-5.5-Gemini-3.1-Pro-Grok-4-Claude-Fable-5-Mythos-5-Qwen-3.7-Max-and-more-Distillation-Dataset", ("reasoning", "math", "code"), "REVIEW_UPSTREAM_RIGHTS", "PINNED_CARD_EVIDENCE"),
    ("RESMP-DEV/Fable-GPT-5.5-Distillation-Traces", ("reasoning",), "HOLD_UNAVAILABLE", "NO_PINNED_ACCESS"),
    ("attentionAllYouNeed/Vibe-Coding-Claude-Fable-5", ("code",), "HOLD_LICENSE_MISSING", "CARD_UNAVAILABLE"),
    ("open-thoughts/OpenThoughts3-1.2M", ("math", "code", "science"), "REVIEW_UPSTREAM_RIGHTS", "PINNED_CARD_EVIDENCE"),
    ("nvidia/OpenMathReasoning", ("math",), "REVIEW_UPSTREAM_RIGHTS", "PINNED_CARD_EVIDENCE"),
    ("nvidia/OpenCodeReasoning", ("code",), "REVIEW_UPSTREAM_RIGHTS", "PINNED_CARD_EVIDENCE"),
    ("nvidia/Llama-Nemotron-Post-Training-Dataset", ("reasoning", "math", "code", "instruction"), "REVIEW_UPSTREAM_RIGHTS", "PINNED_CARD_EVIDENCE"),
    ("open-r1/OpenR1-Math-220k", ("math",), "REVIEW_UPSTREAM_RIGHTS", "PINNED_CARD_EVIDENCE"),
    ("open-r1/Mixture-of-Thoughts", ("math", "code", "reasoning"), "HOLD_LICENSE_MISSING", "PINNED_CARD_EVIDENCE"),
    ("nvidia/Nemotron-Post-Training-Dataset-v1", ("math", "code", "reasoning"), "REVIEW_UPSTREAM_RIGHTS", "PINNED_CARD_EVIDENCE"),
    ("open-r1/OpenR1-Math-Raw", ("math",), "REVIEW_UPSTREAM_RIGHTS", "PINNED_CARD_EVIDENCE"),
    ("r0b0tlab/qwen3.8-max-glm5.2-kimi-k3-distillation", ("math", "code", "reasoning"), "HOLD_CUSTOM_OR_MIXED_TERMS", "PINNED_CARD_EVIDENCE"),
    ("Manusagents/Omni-Frontier-Distillation-SFT-Cyber-security-Coding-dataset-collection-v2", ("math", "code", "reasoning"), "HOLD_CUSTOM_OR_MIXED_TERMS", "PINNED_CARD_EVIDENCE"),
    ("SHSLabs/Omni-Frontier-Distillation-SFT-Cyber-Coding-Med-dataset-collection", ("math", "code", "reasoning"), "HOLD_CUSTOM_OR_MIXED_TERMS", "PINNED_CARD_EVIDENCE"),
    ("Jackrong/DeepSeek-V4.1-Flash-Nemotron-Competitive-Coding-Distill", ("code",), "HOLD_CUSTOM_OR_MIXED_TERMS", "PINNED_CARD_EVIDENCE"),
    ("Jackrong/Agent-SWE-Traces-Qwen3.8-Flash", ("code",), "REVIEW_UPSTREAM_RIGHTS", "PINNED_CARD_EVIDENCE"),
    ("Jackrong/Qwen3.8-Flash-Next-Distill", ("reasoning", "code"), "HOLD_CUSTOM_OR_MIXED_TERMS", "PINNED_CARD_EVIDENCE"),
    ("xtools-at/Gemini-4-Hydrogen-Finance-2350x", ("finance",), "HOLD_CUSTOM_OR_MIXED_TERMS", "PINNED_CARD_EVIDENCE"),
    ("MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x", ("reasoning",), "REVIEW_UPSTREAM_RIGHTS", "PINNED_CARD_EVIDENCE"),
    ("GenueAI/Matrix2-FineTune", ("reasoning",), "REVIEW_UPSTREAM_RIGHTS", "PINNED_CARD_EVIDENCE"),
    ("GenueAI/Matrix2-Pretrain-25k", ("reasoning",), "REVIEW_UPSTREAM_RIGHTS", "PINNED_CARD_EVIDENCE"),
    ("Avtrkrb/combined-reasoning-opus-4.6-opus-4.7-kimi-k2.5-kimi-k2.6-glm-5.1", ("reasoning",), "HOLD_CUSTOM_OR_MIXED_TERMS", "PINNED_CARD_EVIDENCE"),
    ("TheFinAI/Fino1_Reasoning_Path_FinQA_v2", ("finance", "math"), "HOLD_ACCESS", "PINNED_CARD_EVIDENCE"),
    ("TheFinAI/FinCoT", ("finance",), "HOLD_NONCOMMERCIAL", "PINNED_CARD_EVIDENCE"),
    ("greghavens/glm-5.2-coding-and-debugging-traces", ("code",), "REVIEW_UPSTREAM_RIGHTS", "PINNED_CARD_EVIDENCE"),
    ("greghavens/kimi-k3-coding-and-debugging-traces", ("code",), "REVIEW_UPSTREAM_RIGHTS", "PINNED_CARD_EVIDENCE"),
    ("greghavens/fable-5-coding-and-debugging-traces", ("code",), "REVIEW_UPSTREAM_RIGHTS", "PINNED_CARD_EVIDENCE"),
    ("TeichAI/deepseek-v3.2-speciale-openr1-math-3k", ("math",), "HOLD_LICENSE_MISSING", "PINNED_CARD_EVIDENCE"),
    ("PrimeIntellect/NuminaMath-QwQ-CoT-5M", ("math",), "REVIEW_UPSTREAM_RIGHTS", "PINNED_CARD_EVIDENCE"),
)


_FIRST_PARTY_HIGH_PROVENANCE_PREFIXES = (
    "nvidia/",
    "open-r1/",
    "open-thoughts/",
    "PrimeIntellect/",
)


def _classify_dataset(
    repo: str,
    domains: Tuple[str, ...],
    triage: str,
    evidence_status: str,
) -> DatasetCandidateRecord:
    if triage == "REVIEW_UPSTREAM_RIGHTS":
        is_first_party = repo.startswith(_FIRST_PARTY_HIGH_PROVENANCE_PREFIXES)
        if is_first_party:
            elig = "ELIGIBLE_CANDIDATE_PRIORITY_1_AFTER_RIGHTS_SIGNOFF"
            mode = "sequence_level_supervision_with_independent_verifier_filter"
            blockers = (
                "training_approved=false_in_registry",
                "upstream_rights_and_teacher_lineage_not_yet_signed_off",
            )
        else:
            elig = "ELIGIBLE_CANDIDATE_PRIORITY_2_COMMUNITY_LINEAGE_AUDIT"
            mode = "sequence_level_supervision_only_after_lineage_audit"
            blockers = (
                "training_approved=false_in_registry",
                "community_publisher_name_does_not_prove_teacher_provenance",
                "upstream_rights_and_distillation_terms_unverified",
            )
        gates = (
            "independent_upstream_rights_receipt_sha256",
            "verify_teacher_provenance_independent_of_repo_name",
            "verify_zero_overlap_with_v10_and_v11_heldout_benchmarks",
            "explicit_train_only_split_label_and_content_sha256",
            "set_training_approved_true_via_signed_governance_commit",
        )
    else:
        elig = f"BLOCKED_{triage}"
        mode = "prohibited_until_hold_resolved"
        blockers = (
            "training_approved=false_in_registry",
            f"registry_triage={triage}",
            f"evidence_status={evidence_status}",
        )
        gates = (
            f"resolve_{triage.lower()}",
            "independent_legal_and_license_receipt",
            "explicit_governance_admission_commit",
        )
    return DatasetCandidateRecord(
        repo=repo,
        domains=domains,
        triage=triage,
        evidence_status=evidence_status,
        training_approved=False,
        admitted=False,
        recommended_transfer_mode=mode,
        eligibility_status=elig,
        blocking_reasons=blockers,
        required_gates=gates,
    )


REGISTERED_DATASETS_29: Tuple[DatasetCandidateRecord, ...] = tuple(
    _classify_dataset(*row) for row in _RAW_DATASETS_29
)


def build_model_transfer_audit() -> Dict[str, Any]:
    """Audit all 27 active model candidates without admitting any unverified model."""
    assert len(REGISTERED_MODELS_27) == 27
    by_license: Dict[str, int] = {}
    by_tier: Dict[str, int] = {}
    for m in REGISTERED_MODELS_27:
        by_license[m.declared_license] = by_license.get(m.declared_license, 0) + 1
        by_tier[m.governance_tier] = by_tier.get(m.governance_tier, 0) + 1
    priority_1 = [m.repo for m in REGISTERED_MODELS_27 if m.declared_license in ("mit", "apache-2.0")]
    hold_other = [m.repo for m in REGISTERED_MODELS_27 if m.declared_license not in ("mit", "apache-2.0")]
    return {
        "schema": "vincent.v11.model_transfer_audit.v1",
        "total_registered_models": len(REGISTERED_MODELS_27),
        "muse_excluded": True,
        "admitted_count": sum(1 for m in REGISTERED_MODELS_27 if m.admitted),
        "by_declared_license": dict(sorted(by_license.items())),
        "by_governance_tier": dict(sorted(by_tier.items())),
        "a10g_live_logit_feasible_count": sum(1 for m in REGISTERED_MODELS_27 if m.a10g_live_logit_feasible),
        "priority_1_candidates_pending_full_terms_audit": priority_1,
        "hold_other_license_candidates": hold_other,
        "policy_note": (
            "Declared license labels (mit/apache-2.0/other) are NOT admission. "
            "All 27 frontier models exceed single-A10G 24 GiB live-teacher capacity; "
            "offline cached teacher outputs (sequence-level preferred unless verified "
            "tokenizer-aligned sparse top-K logits are archived) are required."
        ),
        "records": [asdict(m) for m in REGISTERED_MODELS_27],
    }


def build_dataset_transfer_audit() -> Dict[str, Any]:
    """Audit all 29 registered dataset candidates with strict admission=0 enforcement."""
    assert len(REGISTERED_DATASETS_29) == 29
    by_triage: Dict[str, int] = {}
    by_eligibility: Dict[str, int] = {}
    by_domain: Dict[str, int] = {}
    for d in REGISTERED_DATASETS_29:
        by_triage[d.triage] = by_triage.get(d.triage, 0) + 1
        by_eligibility[d.eligibility_status] = by_eligibility.get(d.eligibility_status, 0) + 1
        for dom in d.domains:
            by_domain[dom] = by_domain.get(dom, 0) + 1

    p1 = [d.repo for d in REGISTERED_DATASETS_29 if d.eligibility_status == "ELIGIBLE_CANDIDATE_PRIORITY_1_AFTER_RIGHTS_SIGNOFF"]
    p2 = [d.repo for d in REGISTERED_DATASETS_29 if d.eligibility_status == "ELIGIBLE_CANDIDATE_PRIORITY_2_COMMUNITY_LINEAGE_AUDIT"]
    blocked = [d.repo for d in REGISTERED_DATASETS_29 if d.eligibility_status.startswith("BLOCKED_")]

    return {
        "schema": "vincent.v11.dataset_transfer_audit.v1",
        "total_registered_datasets": len(REGISTERED_DATASETS_29),
        "training_approved_count": sum(1 for d in REGISTERED_DATASETS_29 if d.training_approved),
        "admitted_count": sum(1 for d in REGISTERED_DATASETS_29 if d.admitted),
        "by_triage": dict(sorted(by_triage.items())),
        "by_eligibility": dict(sorted(by_eligibility.items())),
        "by_domain": dict(sorted(by_domain.items())),
        "priority_1_first_party_candidates_after_rights_signoff": p1,
        "priority_2_community_candidates_after_lineage_audit": p2,
        "blocked_hold_candidates": blocked,
        "finance_domain_gap_note": (
            "All 3 finance-tagged datasets (xtools-at/Gemini-4-Hydrogen-Finance-2350x, "
            "TheFinAI/Fino1_Reasoning_Path_FinQA_v2, TheFinAI/FinCoT) are currently on HOLD "
            "(custom/mixed terms, access hold, or noncommercial hold). Trading supervision "
            "must rely exclusively on Vincent's verified internal trading corpus "
            "(30,509 retained rows, split SHA de12fa2b...) until legal clearance is obtained."
        ),
        "records": [asdict(d) for d in REGISTERED_DATASETS_29],
    }


def verify_admission_gate(
    repo: str,
    *,
    kind: str = "dataset",
    signed_admission_receipts: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Validate admission metadata from an already reviewed source of rights receipts."""
    if kind not in ("model", "dataset"):
        raise ValueError(f"Unsupported candidate kind: {kind!r}")
    receipt = (signed_admission_receipts or {}).get(repo, {})
    digest = receipt.get("rights_receipt_sha256")
    has_receipt = isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest) is not None
    if kind == "model":
        matches = [m for m in REGISTERED_MODELS_27 if m.repo == repo]
        if not matches:
            raise KeyError(f"Unregistered model candidate: {repo!r}")
        rec = matches[0]
        if not rec.admitted:
            if receipt.get("admitted") is not True or not has_receipt:
                raise PermissionError(
                    f"Model {repo!r} is registered ({rec.declared_license}) but NOT admitted; "
                    f"registration/declared license is not admission."
                )
            return {"repo": repo, "kind": kind, "admitted": True, "receipt_sha256": receipt["rights_receipt_sha256"]}
        return {"repo": repo, "kind": kind, "admitted": True}

    matches_d = [d for d in REGISTERED_DATASETS_29 if d.repo == repo]
    if not matches_d:
        raise KeyError(f"Unregistered dataset candidate: {repo!r}")
    drec = matches_d[0]
    if drec.triage.startswith("HOLD_"):
        raise PermissionError(f"Dataset {repo!r} is on mandatory hold ({drec.triage}); training prohibited.")
    if receipt.get("training_approved") is not True or not has_receipt:
        raise PermissionError(
            f"Dataset {repo!r} has training_approved=False (triage={drec.triage}); "
            f"cannot admit without signed upstream rights receipt."
        )
    return {"repo": repo, "kind": kind, "admitted": True, "receipt_sha256": receipt["rights_receipt_sha256"]}


def build_complete_governance_ledger() -> Dict[str, Any]:
    """Assemble the complete SHA-256-sealed governance ledger for all 27 models & 29 datasets."""
    models = build_model_transfer_audit()
    datasets = build_dataset_transfer_audit()
    payload = {
        "schema": "vincent.v11.complete_governance_ledger.v1",
        "models_audit": models,
        "datasets_audit": datasets,
        "historical_baseline_v7_v9b": HISTORICAL_BASELINE_V7_V9B,
        "structured_reference_split": STRUCTURED_REFERENCE_SPLIT,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload["ledger_sha256"] = digest
    return payload


def render_audit_markdown(ledger: Optional[Dict[str, Any]] = None) -> str:
    """Render a complete, human-auditable Markdown report covering all 27 models and 29 datasets."""
    data = ledger or build_complete_governance_ledger()
    m_audit = data["models_audit"]
    d_audit = data["datasets_audit"]

    lines: List[str] = [
        "# Vincent AI V11 — 27-Model & 29-Dataset Governance & Knowledge-Transfer Audit",
        "",
        f"- **Ledger SHA-256**: `{data['ledger_sha256']}`",
        f"- **Registered Models Audited**: `{m_audit['total_registered_models']}` (Muse excluded; admitted today: `{m_audit['admitted_count']}`)",
        f"- **Registered Datasets Audited**: `{d_audit['total_registered_datasets']}` (`training_approved=true`: `{d_audit['training_approved_count']}`; admitted today: `{d_audit['admitted_count']}`)",
        "- **Core Governance Rule**: Registration and declared license labels are **never** admission. Zero external downloads or unauthorized dataset admissions are performed.",
        "",
        "## 1. Executive Transfer Opportunities Summary",
        "",
        "| Cohort | Count | Status | Recommended Transfer Mechanism |",
        "|---|---:|---|---|",
        f"| Models — Permissive Declared (`mit` / `apache-2.0`) | {len(m_audit['priority_1_candidates_pending_full_terms_audit'])} | Pending full terms + artifact audit | Offline cached `sequence_level` or verified `top_k_logits` shard |",
        f"| Models — Custom (`other`) Declared License | {len(m_audit['hold_other_license_candidates'])} | Hold — legal/terms review required | Blocked until signed distillation-clause approval |",
        f"| Datasets — Priority 1 First-Party (`REVIEW_UPSTREAM_RIGHTS`) | {len(d_audit['priority_1_first_party_candidates_after_rights_signoff'])} | Pending upstream rights sign-off | Verifier-filtered sequence-level supervision (`train` split only) |",
        f"| Datasets — Priority 2 Community (`REVIEW_UPSTREAM_RIGHTS`) | {len(d_audit['priority_2_community_candidates_after_lineage_audit'])} | Pending provenance & rights audit | Sequence-level supervision only after independent teacher lineage proof |",
        f"| Datasets — Hard Hold (`HOLD_*`) | {len(d_audit['blocked_hold_candidates'])} | Blocked | Prohibited until hold resolved |",
        "",
        "### Critical Finance/Trading Finding",
        "",
        d_audit["finance_domain_gap_note"],
        "",
        "## 2. Complete 27-Model Candidate Ledger",
        "",
        "| # | Repository | Declared License | Family | Est. Scale | A10G Live Logits | Governance Tier |",
        "|---:|---|---|---|---|---|---|",
    ]
    for idx, rec in enumerate(m_audit["records"], start=1):
        scale = (
            f"{rec['estimated_total_params_b']}B"
            + (f" (A{rec['estimated_active_params_b']}B)" if rec["estimated_active_params_b"] else "")
            if rec["estimated_total_params_b"]
            else "Frontier / Unspecified"
        )
        lines.append(
            f"| {idx} | `{rec['repo']}` | `{rec['declared_license']}` | `{rec['architecture_family']}` | {scale} | No (24 GiB cap) | `{rec['governance_tier']}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Complete 29-Dataset Candidate Ledger",
            "",
            "| # | Repository | Domains | Triage | Evidence | Approved | Eligibility Classification |",
            "|---:|---|---|---|---|---|---|",
        ]
    )
    for idx, rec in enumerate(d_audit["records"], start=1):
        doms = ", ".join(rec["domains"])
        lines.append(
            f"| {idx} | `{rec['repo']}` | {doms} | `{rec['triage']}` | `{rec['evidence_status']}` | `{rec['training_approved']}` | `{rec['eligibility_status']}` |"
        )

    lines.extend(
        [
            "",
            "## 4. Historical Baseline & Structured Split Provenance Anchor",
            "",
            "- **Historical V7–V9B Evidence (`v10_evidence_stats.json`)**: V7 `12/176`, V8 `9/176`, V9 `10/176`, V9B `12/176`. Scanner majority always-0 is `11/20` (chance `10/20`); no historical model exceeded majority. Seven families scored `0`: `add, funding, margin, microstructure, multiply, research, sizing`.",
            "- **V10 Candidate Receipt**: `1024/1024` steps completed; manifest SHA-256 `482adcf4a2c7d661bea4b181df4b62d0df9288f9cffd938bd182b5c6335e3566`. Live V10 accuracy is **not** assumed.",
            "- **Structured Reference Split (`structured_split_receipt_2026-12-13.json`)**: `30,509` retained rows (`SHA-256 de12fa2bb561a5d7d753b5167fe18cbaac0ce2ebd53b90fd96dbf40376245a3c`), `4,718` held-out parameter signatures, `57` held-out trade IDs, `arbitrary_semantic_equivalence_verified=false`.",
            "",
        ]
    )
    return "\n".join(lines)

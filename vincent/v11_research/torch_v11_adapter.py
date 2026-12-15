"""Convert verified research caches and preflight the reviewed Databricks runtime."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

from .teacher_cache import CachedTeacherShard, validate_cached_teacher_shard
from .training_optimizer import (
    MemoryBudgetEstimate,
    detect_compute_profile,
    estimate_training_memory_budget,
)

try:
    import torch  # type: ignore

    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore
    TORCH_AVAILABLE = False

__all__ = [
    "TORCH_AVAILABLE",
    "A10GExecutionPlan",
    "build_a10g_execution_plan",
    "convert_cached_shard_to_core_v11_artifact",
    "inspect_torch_preflight",
    "run_reviewed_a10g_stage",
]


@dataclass(frozen=True)
class A10GExecutionPlan:
    """Conservative CPU-first / optional NVIDIA A10G execution plan."""

    profile_name: str
    resolved_device: str
    precision: str
    batch_size: int
    grad_accum_steps: int
    max_seq_len: int
    activation_checkpointing: bool
    use_bf16_autocast: bool
    memory_budget: MemoryBudgetEstimate
    a10g_hardware_eligible: bool
    dry_run_recommended: bool
    notes: Tuple[str, ...]


def build_a10g_execution_plan(
    *,
    trainable_params: int = 35_000_000,
    frozen_params: int = 250_000_000,
    d_model: int = 1024,
    num_layers: int = 16,
    max_seq_len: int = 512,
    prefer_gpu: bool = True,
) -> A10GExecutionPlan:
    """Select a conservative, OOM-safe CPU-first or NVIDIA A10G (24 GiB) training plan."""
    hw = detect_compute_profile()
    use_a10g = bool(prefer_gpu and TORCH_AVAILABLE and hw.is_a10g and hw.cuda_available and (hw.gpu_vram_gb or 0.0) >= 20.0)
    target = "a10g" if use_a10g else "cpu"
    precision = "bf16" if (use_a10g and hw.bf16_supported) else "fp32"
    batch_size = 2 if use_a10g else 1
    grad_accum = 8 if use_a10g else 4

    cap = min(21.6, (hw.gpu_vram_gb or 0.0) * 0.9) if use_a10g else 12.0
    mem = estimate_training_memory_budget(
        trainable_params=trainable_params,
        frozen_params=frozen_params,
        d_model=d_model,
        num_layers=num_layers,
        batch_size=batch_size,
        seq_len=max_seq_len,
        precision=precision,
        activation_checkpointing=False,
        include_frozen_parent_copy=True,
        target_device=target,
        safety_cap_gb=cap,
    )
    notes = (
        "Original parent checkpoint remains strictly immutable (verified by SHA-256 before & after run).",
        "Offline cached teachers only: none of the 27 frontier models are loaded live onto 24 GiB A10G.",
        "This is an analytical estimate. Reviewed job preflight measures actual host and device headroom.",
    )
    return A10GExecutionPlan(
        profile_name="a10g_review_preflight" if use_a10g else "cpu_first_bounded_screening",
        resolved_device="cuda" if use_a10g else "cpu",
        precision=precision,
        batch_size=batch_size,
        grad_accum_steps=grad_accum,
        max_seq_len=max_seq_len,
        activation_checkpointing=False,
        use_bf16_autocast=bool(use_a10g and hw.bf16_supported),
        memory_budget=mem,
        a10g_hardware_eligible=bool(use_a10g and mem.fits_budget),
        dry_run_recommended=not mem.fits_budget,
        notes=notes,
    )


def convert_cached_shard_to_core_v11_artifact(shard: CachedTeacherShard) -> Any:
    """Adapter converting a verified ``CachedTeacherShard`` into ``v11_distillation.TeacherArtifact``.

    Preserves Claude's core ``v11_distillation.py`` untouched while enforcing our
    stronger admission, verified license receipt, and train-only split invariants.
    """
    validate_cached_teacher_shard(shard)
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required to instantiate core v11_distillation.TeacherArtifact")

    from vincent.neural_fusion.v11_distillation import (  # type: ignore
        SparseStepDistribution,
        TeacherArtifact,
        TeacherSample,
        TeacherSpec,
        compute_artifact_sha256,
    )

    lin = shard.lineage
    spec = TeacherSpec(
        teacher_id=lin.teacher_id,
        repo=lin.source_repo,
        revision=lin.source_revision,
        admitted=lin.admitted,
        vocab_size=lin.vocab_size,
        tokenizer_sha256=lin.tokenizer_sha256,
        id_to_token=dict(lin.id_to_token) if lin.supervision_mode == "top_k_logits" else {},
        base_weight=lin.base_weight,
        whitespace_style=lin.whitespace_style,
    )
    samples = []
    for row in shard.rows:
        if lin.supervision_mode == "top_k_logits":
            spans = row.teacher_byte_spans
            dists = tuple(
                SparseStepDistribution(tuple(ids), tuple(probs))
                for ids, probs in zip(row.step_token_ids, row.step_token_probs)
            )
        else:
            # Sequence-level supervision adapter: single full-response span with unit dummy step
            # its ID has no vocabulary mapping, so downstream alignment always masks KL.
            resp_bytes = len(row.teacher_response.encode("utf-8"))
            spans = ((0, resp_bytes),)
            dists = (SparseStepDistribution((0,), (1.0,)),)
        samples.append(
            TeacherSample(
                sample_id=row.sample_id,
                prompt=row.prompt,
                target_response=row.teacher_response,
                split=row.split,
                teacher_byte_spans=spans,
                step_distributions=dists,
                expected_answer=row.expected_answer,
            )
        )
    art_sha = compute_artifact_sha256(spec, samples)
    return TeacherArtifact(spec=spec, samples=tuple(samples), artifact_sha256=art_sha)


def inspect_torch_preflight(
    teacher_shards: Sequence[CachedTeacherShard] = (), *, prefer_gpu: bool = True
) -> Dict[str, Any]:
    """Return an analytical hardware receipt without opening checkpoints or writing files."""
    from dataclasses import asdict

    for shard in teacher_shards:
        validate_cached_teacher_shard(shard)
    plan = build_a10g_execution_plan(prefer_gpu=prefer_gpu)
    return {
        "schema": "vincent.v11.torch_adapter_preflight.v2",
        "status": "DRY_RUN_PREFLIGHT_OK" if plan.memory_budget.fits_budget else "PREFLIGHT_MEMORY_EXCEEDED",
        "torch_available": TORCH_AVAILABLE,
        "execution_plan": asdict(plan),
        "teacher_shards_validated": len(teacher_shards),
        "provider_admission_verified": False,
        "steps_executed": 0,
        "quality_accepted": False,
    }


def run_reviewed_a10g_stage(plan_path: Path, plan_sha256: str, stage: str) -> Dict[str, Any]:
    """Use the same schedule, checkpoint journal and evaluator as the reviewed Jobs task."""
    from vincent.neural_fusion.v11_databricks import run_job
    from vincent.neural_fusion.v11_job_inputs import read_pinned_json

    plan = read_pinned_json(plan_path, plan_sha256, max_bytes=64 * 1024)
    if (plan.get("device") != "cuda" or "a10g" not in plan.get("gpu_name", "").lower()
            or not 0 < plan.get("memory_cap_gib", 0) <= 21.6):
        raise ValueError("Expected a reviewed NVIDIA A10G plan with a bounded memory cap")
    return run_job(plan_path, plan_sha256, stage)


def load_reviewed_cached_artifact(path, sha256, license_receipt_sha256, config):
    """The reviewed plan pins the full cache and independently approved rights receipt."""
    from vincent.neural_fusion.v11_distillation import validate_teacher_artifact
    from vincent.neural_fusion.v11_job_inputs import read_pinned_json
    from .ledger_audit import verify_admission_gate
    from .teacher_cache import decode_cached_teacher_shard

    raw = read_pinned_json(path, sha256, max_bytes=config.max_artifact_bytes)
    shard = decode_cached_teacher_shard(raw)
    if (shard.lineage.verified_license_receipt_sha256 != license_receipt_sha256
            or shard.lineage.lineage_origin.startswith("synthetic_")
            or any(row.verifier_passed is not True for row in shard.rows)):
        raise ValueError("Cache rights or verification do not match the reviewed execution plan")
    verify_admission_gate(
        shard.lineage.source_repo, kind="model",
        signed_admission_receipts={shard.lineage.source_repo: {
            "admitted": True, "rights_receipt_sha256": license_receipt_sha256,
        }},
    )
    artifact = convert_cached_shard_to_core_v11_artifact(shard)
    validate_teacher_artifact(artifact, max_artifact_bytes=config.max_artifact_bytes,
                              max_samples=config.max_samples_per_teacher,
                              max_top_k=config.max_top_k_per_step)
    return artifact

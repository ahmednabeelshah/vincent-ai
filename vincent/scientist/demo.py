"""Section 13: Mandatory Phase 3 Public CPU Experimental Validation (`run_phase3_validation_demo`).

Executes a real, deterministic, CPU-only multi-cycle Phase 3 validation proving:
  1. Autonomous anomaly detection & dynamic generation of competing scientific hypotheses
  2. Mathematical invention with algebraic simplification & functional novelty audit
  3. Expandable neural architecture invention discovering & registering NEW primitives
  4. Executable computational engineering algorithm synthesis & CPU benchmarking
  5. Independent comparison of Adaptive Strategy vs Fixed Search vs Random Search vs Strong Controls
     on FRESH one-time-use sealed confirmation panels (zero repeated-panel overfitting!)
  6. Honest rejection of unsuccessful inventions & preservation of negative results
  7. Persistent scientific knowledge graph updates & contradiction/theory revision
  8. Research strategy adaptation rewarding strong-control excess + retention + EIG
  9. Multiple research cycles with exact interruption, SHA-256 restore, continuation & rollback
 10. Durable experiment queue leases, scheduler budget enforcement & indefinite-schedule refusal
 11. Tamper-resistance proof that the autonomous controller CANNOT weaken acceptance criteria
 12. Real 27-bank / 56-block `VincentNativeLM` compatibility & >617M scaling projection
 13. Export of versioned 13-facet `WorkIntegrationEnvelope` for ChatGPT Work

Honesty disclaimer: passing public CPU validation does NOT establish frontier-level
scientific creativity or actual 617.43M checkpoint superiority.
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, Optional

from vincent.factory import TrainingConfig, model_state_digest

from .contracts import (
    ImmutableAcceptancePolicy,
    OperatingMode,
    Phase3Budget,
    SCIENTIST_SCHEMA_VERSION,
    assert_public_cpu_isolation,
    process_memory_stats,
    require,
    stable_digest,
)
from .orchestrator import AutonomousResearchOrchestrator, ContinuousResearchScheduler
from .programmes import export_programmes_manifest
from .verification import SealedVerificationAuthority


def run_phase3_validation_demo(
    *,
    output_dir: Optional[Path] = None,
    seed: int = 261218,
    budget: Optional[Phase3Budget] = None,
    include_native_617m_check: bool = True,
    steps_per_arm: int = 24,
) -> Dict[str, Any]:
    """Execute the complete Phase 3 Autonomous Scientist public CPU validation."""
    t0 = time.perf_counter()
    isolation = assert_public_cpu_isolation()
    budget = budget or Phase3Budget()

    tmp_ctx = tempfile.TemporaryDirectory(prefix="vincent-phase3-scientist-")
    work_dir = Path(output_dir) if output_dir is not None else Path(tmp_ctx.name)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Establish independent SealedVerificationAuthority with ImmutableAcceptancePolicy
        strict_policy = ImmutableAcceptancePolicy()
        authority = SealedVerificationAuthority(policy=strict_policy)

        # Prove fail-closed that autonomous research CANNOT weaken acceptance criteria
        weakening_blocked = False
        try:
            weak_policy = ImmutableAcceptancePolicy(min_excess_over_strong_control=0.0, max_retention_drop=0.05)
            authority.attempt_policy_update(weak_policy)
        except PermissionError:
            weakening_blocked = True
        require(weakening_blocked, "Failed tamper-resistance proof on ImmutableAcceptancePolicy")

        # 2. Initialize Phase 3 Orchestrator & Scheduler
        orch = AutonomousResearchOrchestrator(
            work_dir=work_dir / "orch_main",
            budget=budget,
            verification_authority=authority,
            mode=OperatingMode.ADAPTIVE,
            seed=seed,
        )
        scheduler = ContinuousResearchScheduler(
            state_path=work_dir / "scheduler_state.json",
            budget=budget,
            indefinite_approved_by_owner=False,
            actual_model_qualified=False,
        )
        # Prove indefinite scheduling is blocked fail-closed
        indefinite_blocked = False
        try:
            scheduler.admit_tick(requested_cycles=1, indefinite=True)
        except PermissionError:
            indefinite_blocked = True
        require(indefinite_blocked, "Scheduler failed to block indefinite scheduling")

        # 3. Compile baseline synthetic VincentFactoryLM and pretrain ONLY on 'logic'
        spec = orch.compiler.registry.get_template("vincent-factory-synthetic-tiny")
        raw_model, compile_info = orch.compiler.compile(spec, seed=seed)

        exploratory_panel = authority.create_exploratory_panel(
            name="phase3_dev",
            domains=["logic", "causal"],
            per_domain=6,
            seed=seed,
        )
        retention_panel = authority.create_retention_panel(
            domains=["logic"],
            per_domain=8,
            seed=seed,
        )

        pretrain_logic = orch.curriculum.build_split_panel(["logic"], split="train", per_domain=44, complexity=1)
        authority.assert_train_tasks_uncontaminated(pretrain_logic)
        base_cfg = TrainingConfig(mode="full", lr=5e-3, steps=40, batch_size=12, replay_ratio=0.0, seed=seed)
        baseline_model, base_pretrain_rec = orch.trainer.train_candidate(raw_model, pretrain_logic, base_cfg)
        baseline_digest = model_state_digest(baseline_model)

        # 4. Cycle 1 via lease-protected ContinuousResearchScheduler
        c1_receipt = scheduler.run_bounded_tick(
            worker_id="public-cpu-worker-1",
            fn=lambda: orch.run_15_step_cycle(
                parent_model=baseline_model,
                domains=["logic", "causal"],
                retention_domains=["logic"],
                exploratory_panel=exploratory_panel,
                retention_panel=retention_panel,
                cycle_index=1,
                seeds=(seed, seed + 17),
                base_steps=steps_per_arm,
                train_per_domain=44,
                run_compute_track=True,
                include_destabilized_negative_control=True,
            ),
        )
        ckpt1_path, ckpt1_sha = orch.save_checkpoint(parent_state_digest=baseline_digest)
        kb_digest_after_c1 = orch.knowledge.digest()

        # 5. Graceful interruption & exact continuation in a BRAND-NEW Orchestrator instance for Cycle 2
        resumed_orch = AutonomousResearchOrchestrator(
            work_dir=work_dir / "orch_resumed",
            budget=budget,
            verification_authority=authority,
            mode=OperatingMode.ADAPTIVE,
            seed=seed,
        )
        restored_meta = resumed_orch.restore_checkpoint(ckpt1_path, ckpt1_sha)
        require(restored_meta["completed_cycles"] == 1, "Exact continuation cycle mismatch")
        require(resumed_orch.knowledge.digest() == kb_digest_after_c1, "Restored knowledge digest mismatch")

        c2_receipt = scheduler.run_bounded_tick(
            worker_id="public-cpu-worker-2",
            fn=lambda: resumed_orch.run_15_step_cycle(
                parent_model=baseline_model,
                domains=["logic", "causal"],
                retention_domains=["logic"],
                exploratory_panel=exploratory_panel,
                retention_panel=retention_panel,
                cycle_index=2,
                seeds=(seed, seed + 17),
                base_steps=max(16, steps_per_arm - 4),
                train_per_domain=44,
                run_compute_track=False,
                include_destabilized_negative_control=False,
            ),
        )
        ckpt2_path, ckpt2_sha = resumed_orch.save_checkpoint(parent_state_digest=baseline_digest)
        kb_digest_after_c2 = resumed_orch.knowledge.digest()

        # Verify rollback to Cycle 1 restores exact Cycle 1 knowledge digest, then re-restore Cycle 2
        resumed_orch.restore_checkpoint(ckpt1_path, ckpt1_sha)
        rollback_verified = resumed_orch.knowledge.digest() == kb_digest_after_c1
        require(rollback_verified, "Rollback to Cycle 1 failed")
        resumed_orch.restore_checkpoint(ckpt2_path, ckpt2_sha)
        require(resumed_orch.knowledge.digest() == kb_digest_after_c2, "Re-restore to Cycle 2 failed")

        # 6. Verify 27-bank / 56-block VincentNativeLM compatibility + >617M expansion projection
        native_compat: Optional[Dict[str, Any]] = None
        scaling_proj: Optional[Dict[str, Any]] = None
        top_prop_raw = c1_receipt["invented_proposals"][0]
        from .arch_invention import ExpandableArchSpec, ExpandableNodeSpec

        g_raw = top_prop_raw["arch_spec"]
        top_spec = ExpandableArchSpec(
            graph_id=str(g_raw["graph_id"]),
            name=str(g_raw["name"]),
            d_model=int(g_raw["d_model"]),
            nodes=tuple(ExpandableNodeSpec.from_dict(n) for n in g_raw["nodes"]),
            output_node=str(g_raw["output_node"]),
            discovered_primitives=tuple(g_raw.get("discovered_primitives", ())),
            math_activation=g_raw.get("math_activation"),
            math_memory_rule=g_raw.get("math_memory_rule"),
            math_propagation_rule=g_raw.get("math_propagation_rule"),
            math_stability_rule=g_raw.get("math_stability_rule"),
        )
        scaling_proj = orch.arch_inventor.project_beyond_617m_scaling(spec=top_spec, target_d_model=1024, extra_blocks=56)
        if include_native_617m_check:
            native_compat = orch.arch_inventor.verify_native_617m_topology_compatibility(
                top_spec, native_scale=0.03, seed=seed
            )

        # 7. Export versioned ChatGPT Work integration envelope
        envelope = resumed_orch.export_work_integration_envelope(
            scheduler_state=scheduler.state,
            checkpoint_refs=[
                {"cycle": 1, "path": str(ckpt1_path), "sha256": ckpt1_sha},
                {"cycle": 2, "path": str(ckpt2_path), "sha256": ckpt2_sha},
            ],
        )

        # Verify distinct fresh confirmation panels across Cycle 1 and Cycle 2
        fresh_panels_distinct = (
            c1_receipt["fresh_confirmation_panel_digest"] != c2_receipt["fresh_confirmation_panel_digest"]
            and c1_receipt["fresh_confirmation_panel_digest"] != exploratory_panel.sealed_digest
            and c2_receipt["fresh_confirmation_panel_digest"] != exploratory_panel.sealed_digest
        )
        require(fresh_panels_distinct, "Fresh confirmation panels were not strictly distinct")
        require(model_state_digest(baseline_model) == baseline_digest, "Immutable baseline parent mutated")

        receipt: Dict[str, Any] = {
            "schema": SCIENTIST_SCHEMA_VERSION,
            "scope": "phase3_public_synthetic_cpu_validation",
            "frontier_creativity_claimed": False,
            "auto_promoted": False,
            "external_llm_api_used": False,
            "indefinite_scheduling_blocked": indefinite_blocked,
            "acceptance_policy_weakening_blocked": weakening_blocked,
            "fresh_confirmation_panels_distinct": fresh_panels_distinct,
            "parent_immutable_verified": True,
            "isolation": isolation,
            "budget": budget.to_dict(),
            "acceptance_policy": strict_policy.to_dict(),
            "baseline_compile": compile_info,
            "baseline_pretrain": {
                "run_id": base_pretrain_rec.run_id,
                "steps_completed": base_pretrain_rec.steps_completed,
                "final_state_digest": base_pretrain_rec.final_state_digest,
                "wall_seconds": base_pretrain_rec.wall_seconds,
            },
            "interruption_continuation_proof": {
                "cycle1_checkpoint_sha256": ckpt1_sha,
                "cycle2_checkpoint_sha256": ckpt2_sha,
                "cycle1_knowledge_digest": kb_digest_after_c1,
                "cycle2_knowledge_digest": kb_digest_after_c2,
                "rollback_verified": rollback_verified,
            },
            "cycle_1_receipt": c1_receipt,
            "cycle_2_receipt": c2_receipt,
            "scheduler_state": scheduler.state,
            "programmes_manifest": export_programmes_manifest(),
            "beyond_617m_scaling_projection": scaling_proj,
            "native_617m_topology_compatibility": native_compat,
            "work_integration_envelope_digest": envelope.envelope_sha256,
            "total_wall_seconds": round(time.perf_counter() - t0, 4),
            "process_memory": process_memory_stats(),
        }
        receipt["receipt_sha256"] = stable_digest(receipt)
        (work_dir / "phase3_validation_receipt.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8"
        )
        return receipt
    finally:
        tmp_ctx.cleanup()

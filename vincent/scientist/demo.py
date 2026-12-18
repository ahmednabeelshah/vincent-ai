"""Section 13: Phase 3 Public CPU Experimental Validation (`run_phase3_validation_demo`).

Preserves already-archived negative results from run 50239783251 (0/8 single retention
mechanisms passed strict gate; invented activation 0.652419 failed vs Tanh 0.566107)
without unnecessarily repeating the full 8-mechanism sweep. Executes:
  1. Focused Combined Distillation + First-Divergence Credit Retention Study
     (`run_combined_retention_credit_study`) under matched controls & unchanged
     strict retention gate (`retention_delta >= -0.02`) on a fresh confirmation panel
  2. Matched-budget 2-cycle Adaptive vs Fixed vs Random vs Strong Controls loop
     (`search_budget_matched == True`, exploratory-only selection, fresh one-time panels)
  3. Non-degenerate math invention & 7 compute engineering benchmarks (measured RAM vs theoretical)
  4. Exact interruption, SHA-256 restore, continuation, rollback & tamper-resistant policy proof
  5. Real 27-bank / 56-block `VincentNativeLM` compatibility & >617M scaling projection
  6. Primary-ownership integration envelope & Actual-617M packages (Tracks A–F)
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, Optional

from vincent.factory import TrainingConfig, model_state_digest

from .arch_invention import ExpandableArchSpec, ExpandableNodeSpec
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
from .retention_learning import RetentionAndAcquisitionLab
from .verification import SealedVerificationAuthority
from .work_integration import Phase12IntegrationAdapter

ARCHIVED_PRIOR_NEGATIVE_RESULTS: Dict[str, Any] = {
    "archived_run_id": 50239783251,
    "archived_receipt_path": "docs/autonomous_scientist/receipts/50239783251.json",
    "eight_mechanism_retention_sweep": {
        "qualifying_mechanisms": 0,
        "parent_output_distillation": {"accuracy": 0.4375, "retention": 0.6875, "retention_delta": -0.0625},
        "first_divergence_credit": {"accuracy": 0.41667, "retention": 0.6875, "retention_delta": -0.0625, "ood": 0.6875, "cf": 0.25},
    },
    "invented_activation_vs_tanh": {
        "program_id": "advmath-aceb9c939243",
        "formula": "mul(gate_blend(x, mul(2.0000, x)), sigmoid(x))",
        "candidate_heldout_mse": 0.652419,
        "tanh_mse": 0.566107,
        "delta_vs_tanh": -0.086312,
        "beats_all_established": False,
    },
}


def run_phase3_validation_demo(
    *,
    output_dir: Optional[Path] = None,
    seed: int = 261218,
    budget: Optional[Phase3Budget] = None,
    include_native_617m_check: bool = True,
    steps_per_arm: int = 24,
    run_retention_lab: bool = True,
) -> Dict[str, Any]:
    """Execute Phase 3 combined-retention follow-up + matched-budget autonomous validation."""
    t0 = time.perf_counter()
    isolation = assert_public_cpu_isolation()
    budget = budget or Phase3Budget()

    tmp_ctx = tempfile.TemporaryDirectory(prefix="vincent-phase3-scientist-")
    work_dir = Path(output_dir) if output_dir is not None else Path(tmp_ctx.name)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Independent SealedVerificationAuthority with unchanged strict ImmutableAcceptancePolicy
        strict_policy = ImmutableAcceptancePolicy()
        authority = SealedVerificationAuthority(policy=strict_policy)

        weakening_blocked = False
        try:
            weak_policy = ImmutableAcceptancePolicy(min_excess_over_strong_control=0.0, max_retention_drop=0.05)
            authority.attempt_policy_update(weak_policy)
        except PermissionError:
            weakening_blocked = True
        require(weakening_blocked, "Failed tamper-resistance proof on ImmutableAcceptancePolicy")

        # 2. Initialize Orchestrator & Scheduler
        orch = AutonomousResearchOrchestrator(
            work_dir=work_dir / "orch_main",
            budget=budget,
            verification_authority=authority,
            mode=OperatingMode.ADAPTIVE,
            retention_mechanism="answer_focused_distill_credit",
            seed=seed,
        )
        scheduler = ContinuousResearchScheduler(
            state_path=work_dir / "scheduler_state.json",
            budget=budget,
            indefinite_approved_by_owner=False,
            actual_model_qualified=False,
        )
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

        # 4. Run NEW Combined Distillation + First-Divergence Credit Study under matched controls
        combined_retention_study: Optional[Dict[str, Any]] = None
        selected_retention_mechanism = "answer_focused_distill_credit"
        if run_retention_lab:
            ret_panel_confirm = authority.mint_fresh_confirmation_panel(
                domains=["logic", "causal"], per_domain=8, base_seed=seed + 77_777
            )
            ret_train_causal = orch.curriculum.build_split_panel(["causal"], split="train", per_domain=44, complexity=1)
            ret_replay_logic = orch.curriculum.build_split_panel(["logic"], split="train", per_domain=44, complexity=1)
            authority.assert_train_tasks_uncontaminated(ret_train_causal + ret_replay_logic)

            probe_arch = orch.arch_inventor.invent_architecture(
                d_model=int(baseline_model.d_model),
                name="combined_retention_ext",
                preferred_ops=("gated_recurrence", "stability_residual_gate", "discovered_activation"),
                discover_new_primitive=True,
                num_nodes=2,
                seed=seed,
            )
            probe_mod = orch.arch_inventor.compile(probe_arch)
            ret_lab = RetentionAndAcquisitionLab(curriculum=orch.curriculum, evaluator=authority.evaluator)
            combined_retention_study = ret_lab.run_combined_retention_credit_study(
                parent_model=baseline_model,
                train_tasks=ret_train_causal,
                replay_tasks=ret_replay_logic,
                confirmation_panel=ret_panel_confirm,
                retention_panel=retention_panel,
                extension_module=probe_mod,
                seeds=(seed, seed + 17),
                steps=steps_per_arm,
                lr=4.0e-3,
            )
            selected_retention_mechanism = str(combined_retention_study["best_general_mechanism_for_cycles"])
            orch.retention_mechanism = selected_retention_mechanism

        # 5. Cycle 1 via lease-protected ContinuousResearchScheduler (matched K=2 search budgets!)
        cycle_steps = min(steps_per_arm, 20)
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
                base_steps=cycle_steps,
                train_per_domain=44,
                run_compute_track=True,
                include_destabilized_negative_control=True,
            ),
        )
        ckpt1_path, ckpt1_sha = orch.save_checkpoint(parent_state_digest=baseline_digest)
        kb_digest_after_c1 = orch.knowledge.digest()

        # 6. Graceful interruption & exact continuation in a BRAND-NEW Orchestrator instance for Cycle 2
        resumed_orch = AutonomousResearchOrchestrator(
            work_dir=work_dir / "orch_resumed",
            budget=budget,
            verification_authority=authority,
            mode=OperatingMode.ADAPTIVE,
            retention_mechanism=selected_retention_mechanism,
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
                base_steps=max(14, cycle_steps - 2),
                train_per_domain=44,
                run_compute_track=False,
                include_destabilized_negative_control=False,
            ),
        )
        ckpt2_path, ckpt2_sha = resumed_orch.save_checkpoint(parent_state_digest=baseline_digest)
        kb_digest_after_c2 = resumed_orch.knowledge.digest()

        resumed_orch.restore_checkpoint(ckpt1_path, ckpt1_sha)
        rollback_verified = resumed_orch.knowledge.digest() == kb_digest_after_c1
        require(rollback_verified, "Rollback to Cycle 1 failed")
        resumed_orch.restore_checkpoint(ckpt2_path, ckpt2_sha)
        require(resumed_orch.knowledge.digest() == kb_digest_after_c2, "Re-restore to Cycle 2 failed")

        # 7. Verify 27-bank / 56-block VincentNativeLM compatibility + >617M scaling projection
        top_prop_raw = c1_receipt["invented_proposals"][0]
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
        native_compat = (
            orch.arch_inventor.verify_native_617m_topology_compatibility(top_spec, native_scale=0.03, seed=seed)
            if include_native_617m_check
            else None
        )

        # 8. Export primary-ownership integration envelope & Actual-617M Experiment Packages (Tracks A–F)
        envelope = resumed_orch.export_work_integration_envelope(
            scheduler_state=scheduler.state,
            checkpoint_refs=[
                {"cycle": 1, "path": str(ckpt1_path), "sha256": ckpt1_sha},
                {"cycle": 2, "path": str(ckpt2_path), "sha256": ckpt2_sha},
            ],
        )
        work_adapter = Phase12IntegrationAdapter(policy=strict_policy)
        best_math_str = str(
            (g_raw.get("math_stability_rule") or g_raw.get("math_activation") or {}).get("formula_str", "none")
        )
        phase12_integration = work_adapter.export_integration_summary(
            best_retention_mechanism=selected_retention_mechanism,
            best_arch_graph_digest=top_spec.digest(),
            best_math_formula=best_math_str,
        )

        fresh_panels_distinct = (
            c1_receipt["fresh_confirmation_panel_digest"] != c2_receipt["fresh_confirmation_panel_digest"]
            and c1_receipt["fresh_confirmation_panel_digest"] != exploratory_panel.sealed_digest
            and c2_receipt["fresh_confirmation_panel_digest"] != exploratory_panel.sealed_digest
        )
        require(fresh_panels_distinct, "Fresh confirmation panels were not strictly distinct")
        require(model_state_digest(baseline_model) == baseline_digest, "Immutable baseline parent mutated")

        receipt: Dict[str, Any] = {
            "schema": SCIENTIST_SCHEMA_VERSION,
            "scope": "phase3_public_synthetic_cpu_combined_retention_validation",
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
            "prior_archived_negative_results": ARCHIVED_PRIOR_NEGATIVE_RESULTS,
            "combined_retention_credit_study": combined_retention_study,
            "selected_cycle_retention_mechanism": selected_retention_mechanism,
            "rejected_degenerate_math_count": len(orch.math_inventor.rejected_equations),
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
            "phase12_work_integration": phase12_integration,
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

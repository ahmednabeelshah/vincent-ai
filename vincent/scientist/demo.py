"""Section 13: Phase 3 Public CPU Validation — Trading-First 3-Seed Generalization & Matched-Budget Cycles.

Builds directly on archived receipts (never repeats completed sweeps):
  - `docs/autonomous_scientist/receipts/50239783251.json` (8-mechanism retention study + Tanh negative)
  - `docs/autonomous_scientist/receipts/50242479167.json` (6-arm combined distillation+credit study, 12/12 tests)
  - `docs/autonomous_scientist/receipts/50244771731.json` (7-arm Dual-Rate + AntitheticZeroInit `+6.25%` excess)
  - `docs/autonomous_scientist/receipts/50249378699.json` (7-arm Retention Frontier — FIRST strict-policy qualification:
    `antithetic_two_phase_consolidate`, `0.54167`, `+6.25%` excess, `0.0` retention drop, `Holm p=0.000214`)
  - `docs/autonomous_scientist/receipts/private-468794554374217.json` (actual 617M local full-state continuation)

Executes the next substantive Programme A experiment under UNCHANGED `ImmutableAcceptancePolicy`:
  1. 3-seed `TradingGeneralizationLab` testing `antithetic_two_phase_consolidate` on Vincent's
     trading-first domain (`trading` + `causal`) with multi-domain sealed retention (`logic` + `arithmetic`)
     against 3 strict matched controls (`first_divergence_credit`, `dual_rate_anchor_baseline`,
     `matched_residual_two_phase`).
  2. 2-cycle matched-budget autonomous orchestration using `antithetic_two_phase_consolidate`
     with the new `min_consolidation_steps=8` guarantee, interruption, SHA-256 restore, continuation & rollback.
  3. Native 27-bank / 56-block `VincentNativeLM` antithetic & dynamic primitive verification.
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
from .dual_rate_research import verify_antithetic_native_617m_compatibility
from .orchestrator import AutonomousResearchOrchestrator, ContinuousResearchScheduler
from .programmes import export_programmes_manifest
from .trading_generalization import TradingGeneralizationLab
from .verification import SealedVerificationAuthority
from .work_integration import Phase12IntegrationAdapter


def run_phase3_validation_demo(
    *,
    output_dir: Optional[Path] = None,
    seed: int = 261218,
    budget: Optional[Phase3Budget] = None,
    include_native_617m_check: bool = True,
    steps_per_arm: int = 24,
    run_trading_generalization_study: bool = True,
) -> Dict[str, Any]:
    """Execute Programme A 3-seed trading-first generalization + matched-budget autonomous cycles."""
    t0 = time.perf_counter()
    isolation = assert_public_cpu_isolation()
    budget = budget or Phase3Budget()

    tmp_ctx = tempfile.TemporaryDirectory(prefix="vincent-phase3-scientist-")
    work_dir = Path(output_dir) if output_dir is not None else Path(tmp_ctx.name)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        strict_policy = ImmutableAcceptancePolicy()
        authority = SealedVerificationAuthority(policy=strict_policy)

        weakening_blocked = False
        try:
            weak_policy = ImmutableAcceptancePolicy(min_excess_over_strong_control=0.0, max_retention_drop=0.05)
            authority.attempt_policy_update(weak_policy)
        except PermissionError:
            weakening_blocked = True
        require(weakening_blocked, "Failed tamper-resistance proof on ImmutableAcceptancePolicy")

        selected_retention_mechanism = "antithetic_two_phase_consolidate"
        orch = AutonomousResearchOrchestrator(
            work_dir=work_dir / "orch_main",
            budget=budget,
            verification_authority=authority,
            mode=OperatingMode.ADAPTIVE,
            retention_mechanism=selected_retention_mechanism,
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

        # Baseline for 2-cycle orchestrator (logic retention, causal deficit)
        pretrain_logic = orch.curriculum.build_split_panel(["logic"], split="train", per_domain=44, complexity=1)
        authority.assert_train_tasks_uncontaminated(pretrain_logic)
        base_cfg = TrainingConfig(mode="full", lr=5e-3, steps=40, batch_size=12, replay_ratio=0.0, seed=seed)
        baseline_model, base_pretrain_rec = orch.trainer.train_candidate(raw_model, pretrain_logic, base_cfg)
        baseline_digest = model_state_digest(baseline_model)

        # Programme A: 3-seed Trading-First + Multi-Domain Retention Generalization Study
        trading_study: Optional[Dict[str, Any]] = None
        if run_trading_generalization_study:
            tg_exp = authority.create_exploratory_panel(
                name="phase3_trading_dev",
                domains=["trading", "causal"],
                per_domain=6,
                seed=seed + 41_111,
            )
            tg_confirm = authority.mint_fresh_confirmation_panel(
                domains=["trading", "causal"],
                per_domain=8,
                base_seed=seed + 131_071,
            )
            tg_ret = authority.create_retention_panel(
                domains=["logic", "arithmetic"],
                per_domain=6,
                seed=seed + 52_223,
            )
            tg_pretrain = orch.curriculum.build_split_panel(["logic", "arithmetic"], split="train", per_domain=40, complexity=1)
            tg_train = orch.curriculum.build_split_panel(["trading", "causal"], split="train", per_domain=36, complexity=1)
            tg_replay = orch.curriculum.build_split_panel(["logic", "arithmetic"], split="train", per_domain=36, complexity=1)
            authority.assert_train_tasks_uncontaminated(tg_pretrain + tg_train + tg_replay)

            tg_base_cfg = TrainingConfig(mode="full", lr=5e-3, steps=48, batch_size=12, replay_ratio=0.0, seed=seed + 7)
            tg_parent, _ = orch.trainer.train_candidate(raw_model, tg_pretrain, tg_base_cfg)

            probe_arch = orch.arch_inventor.invent_architecture(
                d_model=int(tg_parent.d_model),
                name="trading_gen_ext",
                preferred_ops=("gated_recurrence", "stability_residual_gate", "discovered_activation"),
                discover_new_primitive=True,
                num_nodes=2,
                seed=seed,
            )
            probe_mod = orch.arch_inventor.compile(probe_arch)
            tg_lab = TradingGeneralizationLab(authority=authority)
            trading_study = tg_lab.run_study(
                parent_model=tg_parent,
                train_tasks=tg_train,
                replay_tasks=tg_replay,
                exploratory_panel=tg_exp,
                confirmation_panel=tg_confirm,
                retention_panel=tg_ret,
                extension_module=probe_mod,
                seeds=(seed, seed + 17, seed + 39),
                steps=max(28, steps_per_arm + 8),
                lr=4.5e-3,
            )

        # Cycle 1 & Cycle 2 via lease-protected scheduler (enforcing min_consolidation_steps=8!)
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
                base_steps=max(24, steps_per_arm),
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
        antithetic_native_compat = (
            verify_antithetic_native_617m_compatibility(
                lambda d_m: orch.arch_inventor.compile(
                    orch.arch_inventor.invent_architecture(
                        d_model=d_m,
                        name="native_anti",
                        preferred_ops=("gated_recurrence", "stability_residual_gate"),
                        discover_new_primitive=False,
                        num_nodes=2,
                        seed=seed,
                    )
                ),
                native_scale=0.03,
                seed=seed,
            )
            if include_native_617m_check
            else None
        )

        envelope = resumed_orch.export_work_integration_envelope(
            scheduler_state=scheduler.state,
            checkpoint_refs=[
                {"cycle": 1, "path": str(ckpt1_path), "sha256": ckpt1_sha},
                {"cycle": 2, "path": str(ckpt2_path), "sha256": ckpt2_sha},
            ],
        )
        work_adapter = Phase12IntegrationAdapter(policy=strict_policy)
        phase12_integration = work_adapter.export_integration_summary(
            best_retention_mechanism=selected_retention_mechanism,
            best_arch_graph_digest=top_spec.digest(),
            best_math_formula=str((top_spec.math_activation or {}).get("formula_str", "silu(x)")),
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
            "scope": "phase3_public_synthetic_cpu_trading_generalization_research",
            "archived_prior_receipts": {
                "eight_mechanism_study_and_tanh_negative": "docs/autonomous_scientist/receipts/50239783251.json",
                "combined_distill_credit_12of12_pass": "docs/autonomous_scientist/receipts/50242479167.json",
                "dual_rate_antithetic_excess_breakthrough": "docs/autonomous_scientist/receipts/50244771731.json",
                "retention_frontier_first_strict_qualification": "docs/autonomous_scientist/receipts/50249378699.json",
                "actual_617m_full_local_continuation": "docs/autonomous_scientist/receipts/private-468794554374217.json",
            },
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
            "trading_generalization_study": trading_study,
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
            "antithetic_native_617m_compatibility": antithetic_native_compat,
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

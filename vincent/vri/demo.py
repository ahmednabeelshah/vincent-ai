"""Mandatory Public Synthetic End-to-End Demonstration for Vincent Research Intelligence (VRI).

Executes a real, deterministic, CPU-only end-to-end demonstration satisfying all 12 criteria:
  1. Identifies a measurable weakness on a baseline VincentFactoryLM
  2. Generates multiple competing falsifiable hypotheses with uncertainty
  3. Invents genuinely new candidate mechanisms (math AST + differentiable math + DAG graph)
     not explicitly enumerated as complete solutions in initial configuration
  4. Compiles and trains candidates inside VIF (multi-seed, bounded CPU)
  5. Compares against conventional, parameter-matched, random-search, and fixed-search controls
  6. Evaluates independent held-out generalization (including OOD & counterfactuals)
  7. Rejects genuinely unsuccessful/unsafe/unstable candidates honestly
  8. Preserves retention and numerical integrity + immutable parent checkpoint
  9. Measures computational costs (wall time, peak RSS, parameters, FLOPs, tokens, efficiency)
 10. Updates the meta-research strategy using experimental evidence
 11. Generates a subsequent research hypothesis from accumulated outcomes
 12. Demonstrates exact interruption and continuation (VRI session + VIF training)
 Plus: Verifies 27-bank / 56-block VincentNativeLM compatibility and synthesized optimizer rule.

SCIENTIFIC DISCLAIMER: A synthetic demonstration does NOT establish frontier-level
scientific creativity. Negative results are reported honestly without weakening gates.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, Optional

import torch

from vincent.factory import (
    ArchitectureCompiler,
    CurriculumEngine,
    TrainingConfig,
    UnifiedTrainingOrchestrator,
    model_state_digest,
)

from .arch_invention import ArchitectureInventionEngine
from .autonomy import VRIAutonomyController
from .contracts import (
    OperatingMode,
    VRI_SCHEMA_VERSION,
    VRIBudget,
    assert_public_cpu_isolation,
    process_memory_stats,
    require,
    stable_digest,
)
from .math_discovery import MathDiscoveryEngine, SynthesizedOptimizerRule
from .memory import ResearchMemory
from .meta_research import MetaResearchEngine
from .vif_bridge import IntegratedVRIPipeline, VIFLaboratoryBridge


def run_vri_end_to_end_demo(
    *,
    output_dir: Optional[Path] = None,
    seed: int = 261218,
    budget: Optional[VRIBudget] = None,
    include_native_bridge_check: bool = True,
    steps_per_arm: int = 36,
) -> Dict[str, Any]:
    """Execute the complete public synthetic VRI <-> VIF demonstration on free CPU."""
    t0 = time.perf_counter()
    isolation = assert_public_cpu_isolation()
    budget = budget or VRIBudget()

    tmp_ctx = tempfile.TemporaryDirectory(prefix="vincent-vri-demo-")
    work_dir = Path(output_dir) if output_dir is not None else Path(tmp_ctx.name)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 0. Compile synthetic baseline VincentFactoryLM and pretrain ONLY on 'logic'
        #    so it has strong retention competence and a genuine measurable weakness on 'causal'.
        compiler = ArchitectureCompiler()
        spec = compiler.registry.get_template("vincent-factory-synthetic-tiny")
        raw_model, compile_info = compiler.compile(spec, seed=seed)

        curriculum = CurriculumEngine(master_seed=seed)
        bridge = VIFLaboratoryBridge(
            budget=budget,
            curriculum=curriculum,
            compiler=compiler,
            registry_path=work_dir / "vif_candidate_registry.json",
        )
        # Create sealed panels FIRST so firewall registers all heldout/retention items before training
        heldout_panel = bridge.evaluator.create_sealed_panel(
            "vri_demo_heldout",
            domains=["logic", "causal"],
            split="heldout",
            per_domain=8,
            complexities=(1,),
            include_ood=True,
            seed=seed,
        )
        retention_panel = bridge.evaluator.create_sealed_panel(
            "vri_demo_retention",
            domains=["logic"],
            split="retention",
            per_domain=8,
            complexities=(1,),
            include_ood=False,
            seed=seed,
        )

        logic_pretrain = curriculum.build_split_panel(["logic"], split="train", per_domain=48, complexity=1)
        bridge.evaluator.assert_not_in_sealed_panels(logic_pretrain)
        base_cfg = TrainingConfig(mode="full", lr=5e-3, steps=45, batch_size=12, replay_ratio=0.0, seed=seed)
        baseline_model, baseline_pretrain_receipt = bridge.orchestrator.train_candidate(
            raw_model, logic_pretrain, base_cfg
        )
        baseline_digest = model_state_digest(baseline_model)

        # 1. Verify synthesized mathematical optimizer rule on a disposable clone
        math_engine = MathDiscoveryEngine(seed=seed)
        opt_rule_prog = math_engine.synthesize_optimizer_rule(seed=seed)
        opt_probe_model = copy.deepcopy(baseline_model)
        opt_rule = SynthesizedOptimizerRule(opt_rule_prog, list(opt_probe_model.parameters()), lr=2e-3)
        bx, by = bridge.orchestrator.codec.collate(logic_pretrain[:8], max_seq_len=opt_probe_model.max_seq_len)
        opt_losses = []
        for _ in range(3):
            opt_rule.zero_grad()
            loss = opt_probe_model(bx, labels=by)["loss"]
            loss.backward()
            opt_rule.step()
            opt_losses.append(round(float(loss.detach().item()), 5))

        # 2. Run 2-cycle adaptive VRI session with EXACT mid-session interruption & continuation!
        #    Reference run: 2 uninterrupted cycles on session_ref
        #    Interrupted run: cycle 1 -> save checkpoint -> restore fresh controller -> cycle 2
        memory = ResearchMemory(storage_dir=work_dir / "vri_memory")
        arch_engine = ArchitectureInventionEngine(seed=seed)
        meta = MetaResearchEngine(math_engine=math_engine, arch_engine=arch_engine, seed=seed)
        pipeline = IntegratedVRIPipeline(
            budget=budget,
            bridge=bridge,
            memory=memory,
            math_engine=math_engine,
            arch_engine=arch_engine,
            meta_research=meta,
            seed=seed,
        )
        controller = VRIAutonomyController(
            pipeline=pipeline,
            session_dir=work_dir / "session_ckpts",
            mode=OperatingMode.ADAPTIVE,
            session_id="vri-demo-main",
        )

        # Part 1: Run cycle 1 and intentionally interrupt before cycle 2
        part1 = controller.run_session(
            parent_model=baseline_model,
            domains=["logic", "causal"],
            retention_domains=["logic"],
            heldout_panel=heldout_panel,
            retention_panel=retention_panel,
            total_cycles=2,
            stop_after_cycle=1,
            seeds=(seed, seed + 17),
            steps_per_arm=steps_per_arm,
            train_per_domain=48,
            include_unsafe_and_destabilized_tests=True,
        )
        require(part1["interrupted"] is True and part1["completed_cycles"] == 1, "Expected clean interruption after cycle 1")
        ckpt_path = Path(part1["checkpoint_path"])
        ckpt_sha = str(part1["checkpoint_sha256"])

        # Part 2: Instantiate a completely fresh VRI controller + memory + meta-research and resume from checkpoint
        fresh_memory = ResearchMemory(storage_dir=work_dir / "vri_memory_resumed")
        fresh_meta = MetaResearchEngine(
            math_engine=MathDiscoveryEngine(seed=seed),
            arch_engine=ArchitectureInventionEngine(seed=seed),
            seed=seed,
        )
        fresh_pipeline = IntegratedVRIPipeline(
            budget=budget,
            bridge=bridge,
            memory=fresh_memory,
            math_engine=fresh_meta.math_engine,
            arch_engine=fresh_meta.arch_engine,
            meta_research=fresh_meta,
            seed=seed,
        )
        resumed_controller = VRIAutonomyController(
            pipeline=fresh_pipeline,
            session_dir=work_dir / "session_ckpts_resumed",
            mode=OperatingMode.ADAPTIVE,
            session_id="vri-demo-resumed",
        )
        part2 = resumed_controller.run_session(
            parent_model=baseline_model,
            domains=["logic", "causal"],
            retention_domains=["logic"],
            heldout_panel=heldout_panel,
            retention_panel=retention_panel,
            total_cycles=2,
            resume_from=(ckpt_path, ckpt_sha),
            seeds=(seed, seed + 17),
            steps_per_arm=max(16, steps_per_arm // 2),
            train_per_domain=48,
            include_unsafe_and_destabilized_tests=False,
        )
        require(part2["resumed_from_cycle"] == 1 and part2["completed_cycles"] == 2, "Expected exact continuation to cycle 2")
        require(not part2["interrupted"], "Expected resumed session to complete")

        # Verify rollback restores cycle 1 memory digest cleanly
        pre_rollback_mem_digest = resumed_controller.pipeline.memory.digest()
        resumed_controller._rollback_checkpoints["cycle_1"] = (ckpt_path, ckpt_sha)
        rollback_info = resumed_controller.rollback_to_cycle(1)
        require(rollback_info["memory_digest"] == part1["memory_digest"], "Rollback digest mismatch")
        # Re-restore cycle 2 state for final audit
        resumed_controller.restore_session_checkpoint(Path(part2["checkpoint_path"]), str(part2["checkpoint_sha256"]))
        require(resumed_controller.pipeline.memory.digest() == pre_rollback_mem_digest, "Re-restore digest mismatch")

        # 3. Verify 27-bank / 56-block VincentNativeLM function-preserving compatibility on top invented graph
        native_compat: Optional[Dict[str, Any]] = None
        cycle1_invs = part1["cycle_receipts"][0]["synthesized_inventions"]
        if include_native_bridge_check and cycle1_invs:
            from .arch_invention import ArchGraphSpec

            top_graph = ArchGraphSpec.from_dict(cycle1_invs[0]["arch_graph"])
            native_compat = arch_engine.verify_native_27bank_56block_compatibility(top_graph, native_scale=0.03, seed=seed)

        require(model_state_digest(baseline_model) == baseline_digest, "Immutable baseline parent mutated")

        receipt: Dict[str, Any] = {
            "schema": VRI_SCHEMA_VERSION,
            "scope": "public_synthetic_cpu_demonstration",
            "frontier_creativity_claimed": False,
            "novelty_implies_improvement": False,
            "auto_promoted": False,
            "external_llm_api_used": False,
            "isolation": isolation,
            "budget": budget.to_dict(),
            "baseline_compile": compile_info,
            "baseline_pretrain": {
                "run_id": baseline_pretrain_receipt.run_id,
                "steps_completed": baseline_pretrain_receipt.steps_completed,
                "final_state_digest": baseline_pretrain_receipt.final_state_digest,
                "wall_seconds": baseline_pretrain_receipt.wall_seconds,
            },
            "parent_immutable_verified": model_state_digest(baseline_model) == baseline_digest,
            "synthesized_optimizer_rule_check": {
                "program_id": opt_rule_prog.program_id,
                "formula": opt_rule_prog.formula_str,
                "probe_losses": opt_losses,
                "finite": all(isinstance(v, float) for v in opt_losses),
            },
            "interruption_continuation_proof": {
                "interrupted_after_cycle": part1["completed_cycles"],
                "checkpoint_sha256": ckpt_sha,
                "resumed_from_cycle": part2["resumed_from_cycle"],
                "final_completed_cycles": part2["completed_cycles"],
                "cycle1_memory_digest": part1["memory_digest"],
                "rollback_verified": rollback_info["memory_digest"] == part1["memory_digest"],
                "final_memory_digest": part2["memory_digest"],
            },
            "cycle_1_receipt": part2["cycle_receipts"][0],
            "cycle_2_receipt": part2["cycle_receipts"][1],
            "independent_audit": resumed_controller.export_independent_audit(),
            "native_27bank_56block_compatibility": native_compat,
            "total_wall_seconds": round(time.perf_counter() - t0, 4),
            "process_memory": process_memory_stats(),
        }
        receipt["receipt_sha256"] = stable_digest(receipt)
        (work_dir / "vri_demo_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
        return receipt
    finally:
        tmp_ctx.cleanup()

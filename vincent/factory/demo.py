"""Mandatory End-to-End Experimental Demonstration for Vincent Intelligence Factory.

Builds a small public synthetic VincentFactoryLM and exercises the ENTIRE
Intelligence Factory pipeline on authorized free CPU:
  1. Baseline intelligence evaluation (sealed held-out & retention panels)
  2. Detection of an actual measurable capability weakness
  3. Generation of targeted procedural learning tasks
  4. Selection of a trainable neural/learning intervention
  5. Candidate training within resource budget
  6. Independent held-out evaluation (Wilson CI + McNemar paired stats)
  7. Retention assessment on separate sealed retention panel
  8. Computational measurements (wall time, tokens/sec, peak RSS, params)
  9. Checkpoint interruption & exact bit-for-bit continuation drill
 10. Rejection of an intentionally unsuccessful candidate
 11. Registration of a qualifying candidate for independent review (no auto-promotion)
 12. Selection of the next research objective
 Plus: Knowledge acquisition registry audit (29 Vincent datasets, 0 auto-admitted)
       and real 27-bank / 56-block VincentNativeLM Unified + snapshot verification.
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, Optional

import torch

from .compiler import ArchitectureCompiler
from .contracts import (
    FACTORY_SCHEMA_VERSION,
    ResourceBudget,
    assert_public_cpu_isolation,
    model_state_digest,
    process_memory_stats,
    require,
    stable_digest,
)
from .curriculum import CurriculumEngine
from .knowledge import KnowledgeAcquisitionEngine
from .loop import AutonomousResearchLoop
from .orchestrator import NativeUnifiedBridge, TrainingConfig, UnifiedTrainingOrchestrator


def run_end_to_end_demo(
    *,
    output_dir: Optional[Path] = None,
    seed: int = 261218,
    budget: Optional[ResourceBudget] = None,
    include_native_bridge_check: bool = True,
) -> Dict[str, Any]:
    """Execute the full verified synthetic Intelligence Factory demonstration."""
    t0 = time.perf_counter()
    isolation = assert_public_cpu_isolation()
    budget = budget or ResourceBudget(max_cpu_threads=2, max_ram_mib=2048, max_wall_seconds=180.0, max_steps_per_candidate=120)

    tmp_ctx = tempfile.TemporaryDirectory(prefix="vincent-factory-demo-")
    work_dir = Path(output_dir) if output_dir else Path(tmp_ctx.name)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        compiler = ArchitectureCompiler()
        spec = compiler.registry.get_template("vincent-factory-synthetic-tiny")
        raw_model, compile_info = compiler.compile(spec, seed=seed)

        curriculum = CurriculumEngine(master_seed=seed)
        orchestrator = UnifiedTrainingOrchestrator(budget=budget)

        # Build sealed evaluation panels:
        #   - Retention domain: "logic" (complexity 1)
        #   - Target weak domain: "causal" (complexity 1)
        loop = AutonomousResearchLoop(
            budget=budget,
            curriculum=curriculum,
            compiler=compiler,
            registry_path=work_dir / "candidate_registry.json",
            ledger_path=work_dir / "experiment_ledger.jsonl",
        )
        heldout_panel = loop.evaluator.create_sealed_panel(
            "demo_heldout_panel",
            domains=["logic", "causal"],
            split="heldout",
            per_domain=10,
            complexities=(1,),
            include_ood=False,
            seed=seed,
        )
        retention_panel = loop.evaluator.create_sealed_panel(
            "demo_retention_panel",
            domains=["logic"],
            split="retention",
            per_domain=10,
            complexities=(1,),
            include_ood=False,
            seed=seed,
        )

        # Step 0: Pre-train baseline ONLY on "logic" so it has strong retention competence
        # and an authentic, measurable capability weakness on "causal".
        pretrain_logic = curriculum.build_split_panel(["logic"], split="train", per_domain=64, complexity=1)
        loop.evaluator.assert_not_in_sealed_panels(pretrain_logic)
        baseline_cfg = TrainingConfig(mode="full", lr=5e-3, steps=55, batch_size=12, replay_ratio=0.0, seed=seed)
        baseline_model, baseline_train_receipt = orchestrator.train_candidate(
            raw_model, pretrain_logic, baseline_cfg
        )

        # Step 1–12: Full autonomous scientific improvement loop
        cycle_report, best_candidate = loop.run_cycle(
            baseline_model,
            domains=["logic", "causal"],
            retention_domains=["logic"],
            heldout_panel=heldout_panel,
            retention_panel=retention_panel,
            train_per_domain=64,
            steps_per_candidate=65,
            seed=seed,
            include_unsuccessful_control=True,
        )

        # Step 9 (explicit): Checkpoint interruption & exact bit-for-bit continuation drill
        drill_tasks = curriculum.build_split_panel(["causal"], split="train", per_domain=24, complexity=1)
        loop.evaluator.assert_not_in_sealed_panels(drill_tasks)
        drill_cfg = TrainingConfig(mode="full", lr=4e-3, steps=8, batch_size=8, replay_ratio=0.0, seed=seed + 77)

        uninterrupted_model, uninterrupted_rec = orchestrator.train_candidate(
            baseline_model, drill_tasks, drill_cfg
        )
        ckpt_file = work_dir / "interrupt_step4.pt"
        _, part1_rec = orchestrator.train_candidate(
            baseline_model,
            drill_tasks,
            drill_cfg,
            checkpoint_path=ckpt_file,
            stop_at_step=4,
        )
        require(part1_rec.checkpoint_sha256 is not None, "Interrupt checkpoint missing SHA-256")
        resumed_model, part2_rec = orchestrator.train_candidate(
            baseline_model,
            drill_tasks,
            drill_cfg,
            resume_from=(ckpt_file, part1_rec.checkpoint_sha256),
        )
        exact_continuation = (
            uninterrupted_rec.final_state_digest == part2_rec.final_state_digest
            and uninterrupted_rec.loss_history[4:] == part2_rec.loss_history
            and part2_rec.resumed_from_step == 4
        )
        require(exact_continuation, "Checkpoint interruption/continuation was not bit-exact")

        # Knowledge acquisition registry audit (real 29-dataset Vincent registry)
        kae = KnowledgeAcquisitionEngine()
        all_ds = kae.list_datasets()
        approved_ds = kae.list_datasets(only_approved=True)
        knowledge_audit = {
            "total_registered_datasets": len(all_ds),
            "auto_admitted_datasets": len(approved_ds),
            "unverified_admitted_blocked": len(approved_ds) == 0,
        }

        # Real VincentNativeLM (27 banks / 56 blocks) Unified + snapshot verification
        native_bridge_receipt: Optional[Dict[str, Any]] = None
        if include_native_bridge_check:
            native_bridge_receipt = NativeUnifiedBridge.run_native_fixture_step_and_resume(
                work_dir / "native_scratch",
                scale=0.03,
                seed=seed,
            )

        receipt: Dict[str, Any] = {
            "schema": FACTORY_SCHEMA_VERSION,
            "scope": "public_synthetic_cpu_demonstration",
            "frontier_intelligence_claimed": False,
            "auto_promoted": False,
            "external_llm_api_used": False,
            "isolation": isolation,
            "budget": budget.to_dict(),
            "architecture_compile": compile_info,
            "baseline_pretrain": baseline_train_receipt.to_dict(),
            "research_cycle": cycle_report.to_dict(),
            "checkpoint_continuation_drill": {
                "total_steps": 8,
                "interrupted_at_step": 4,
                "resumed_from_step": part2_rec.resumed_from_step,
                "checkpoint_sha256": part1_rec.checkpoint_sha256,
                "uninterrupted_state_digest": uninterrupted_rec.final_state_digest,
                "resumed_state_digest": part2_rec.final_state_digest,
                "bit_exact_continuation_verified": exact_continuation,
            },
            "knowledge_registry_audit": knowledge_audit,
            "native_vincent_27bank_56block_bridge": native_bridge_receipt,
            "total_wall_seconds": round(time.perf_counter() - t0, 4),
            "process_memory": process_memory_stats(),
        }
        receipt["receipt_sha256"] = stable_digest(receipt)
        (work_dir / "demo_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
        return receipt
    finally:
        tmp_ctx.cleanup()

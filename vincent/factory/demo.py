"""Mandatory End-to-End Public Synthetic Demonstration of Vincent Intelligence Factory.

Demonstrates ALL 12 required pipeline milestones on a small public synthetic
neural model (`VincentFactoryLM`) plus a native-shaped 27-bank/56-block
compatibility check (`VincentNativeLM` at 3% scale):
  1. Baseline intelligence evaluation
  2. Detection of an actual capability weakness
  3. Generation of targeted verifiable learning tasks
  4. Selection of a neural/learning intervention
  5. Candidate training within authorized CPU budget
  6. Independent sealed held-out evaluation
  7. Retention assessment
  8. Computational measurements (CPU time, RSS, tokens, efficiency)
  9. Checkpoint interruption & exact bitwise continuation
 10. Rejection of an intentionally unsuccessful candidate
 11. Registration of a qualifying candidate for independent review (NO promotion)
 12. Selection of the next research objective

Public CPU-only, zero private weights, zero external LLM APIs, zero deployment.
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from time import perf_counter
from typing import Any, Dict, Optional

import torch

from .compiler import ArchitectureCompiler, ArchitectureSpec, ComponentSpec
from .contracts import (
    FACTORY_SCHEMA_VERSION,
    ResourceBudget,
    assert_public_cpu_isolation,
    model_state_digest,
    process_memory_stats,
    require,
)
from .curriculum import CurriculumEngine
from .evaluator import UniversalEvaluator, build_sealed_panel
from .knowledge import KnowledgeAcquisitionEngine
from .loop import AutonomousImprovementLoop
from .orchestrator import FactoryCharTokenizer, FactoryTrainer, NativeUnifiedOrchestrator, TrainingConfig
from .search import ExperimentCandidateSpec, ExperimentRegistry


def run_factory_demonstration(
    *,
    output_dir: Optional[Path] = None,
    seed: int = 261218,
    baseline_steps: int = 110,
    candidate_steps: int = 120,
    verify_native_bridge: bool = True,
) -> Dict[str, Any]:
    """Execute the full end-to-end public synthetic Intelligence Factory demonstration."""
    t_total = perf_counter()
    iso = assert_public_cpu_isolation()
    torch.manual_seed(seed)

    tmp_ctx = tempfile.TemporaryDirectory(prefix="vincent-factory-demo-") if output_dir is None else None
    work_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(output_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        budget = ResourceBudget(
            max_cpu_threads=min(2, torch.get_num_threads()),
            max_ram_mib=4096,
            max_wall_seconds=180.0,
            max_training_tokens=150_000,
            max_disk_mib=256,
            max_candidates=6,
            max_steps_per_candidate=max(baseline_steps, candidate_steps) + 20,
        )
        tokenizer = FactoryCharTokenizer()
        compiler = ArchitectureCompiler()
        curriculum = CurriculumEngine(master_seed=seed)

        # Build small public synthetic VincentFactoryLM
        spec = ArchitectureSpec(
            name="vincent-factory-demo-lm",
            family="vincent_factory_lm",
            vocab_size=tokenizer.vocab_size,
            d_model=48,
            num_heads=4,
            num_layers=2,
            ffn_dim=96,
            kv_latent_dim=24,
            max_seq_len=96,
            metadata={"public_synthetic": True},
        )
        parent_model, compile_report = compiler.compile(spec, seed=seed)

        # Build sealed evaluation panels BEFORE any training (firewall locked)
        # Retention domain: logic (complexity 1)
        # Weakness / target domain: causal (complexity 1) + arithmetic (complexity 1)
        retention_panel = build_sealed_panel(
            curriculum,
            panel_id="sealed-retention-logic",
            domains=["logic"],
            split="retention",
            per_domain=16,
            complexities=(1,),
        )
        heldout_panel = build_sealed_panel(
            curriculum,
            panel_id="sealed-heldout-logic-causal",
            domains=["logic", "causal"],
            split="heldout",
            per_domain=16,
            complexities=(1,),
        )

        # Pre-train parent baseline ONLY on `logic` (train split) so it masters logic
        # while authentically exhibiting a measurable capability weakness on `causal`.
        logic_train = list(
            curriculum.iter_tasks(["logic"], split="train", count=64, complexity=1, deduplicate=True, enforce_firewall=True)
        )
        base_cfg = TrainingConfig(
            mode="full",
            lr=5e-3,
            steps=baseline_steps,
            batch_size=8,
            max_seq_len=96,
            replay_ratio=0.0,
            seed=seed,
            checkpoint_interval=baseline_steps,
        )
        base_trainer = FactoryTrainer(parent_model, tokenizer, base_cfg, budget=budget)
        base_pretrain_report = base_trainer.train(logic_train)

        # Dataset qualification audit (inspects actual 29-dataset Vincent registry: 0 auto-admitted)
        knowledge = KnowledgeAcquisitionEngine()
        dataset_audit = knowledge.audit_registry()

        # Intentionally unsuccessful candidate: divergent LR=0.8 causes immediate divergence/early rejection
        bad_candidate = ExperimentCandidateSpec(
            candidate_id="cand-intentional-fail-divergent-lr",
            label="Intentionally unsuccessful candidate (divergent LR=0.8, zero replay)",
            intervention_kind="learning_policy",
            training_mode="full",
            lr=0.8,
            steps=40,
            batch_size=8,
            replay_ratio=0.0,
            seed=seed,
        )

        registry = ExperimentRegistry(work_dir / "experiment_registry.jsonl")
        loop = AutonomousImprovementLoop(
            budget=budget,
            curriculum=curriculum,
            evaluator=UniversalEvaluator(),
            compiler=compiler,
            registry=registry,
        )
        cycle_report = loop.run_cycle(
            parent_model=parent_model,
            tokenizer=tokenizer,
            heldout_panel=heldout_panel,
            retention_panel=retention_panel,
            retention_train_tasks=logic_train,
            work_dir=work_dir / "cycle_01",
            extra_candidates=[bad_candidate],
            train_steps=candidate_steps,
            interrupt_at_step=candidate_steps // 2,
            seed=seed,
        )

        # Verify native 27-bank / 56-block VincentNativeLM + Unified compatibility on 3%-scale synthetic graph
        native_bridge_receipt: Optional[Dict[str, Any]] = None
        if verify_native_bridge:
            native_bridge_receipt = _verify_native_unified_bridge(compiler, work_dir / "native_bridge")

        # Hard verification assertions for all 12 mandatory demo milestones
        search = cycle_report["search_summary"]
        outcomes_by_id = {r["candidate_id"]: r for r in search["outcomes"]}
        require("cand-intentional-fail-divergent-lr" in outcomes_by_id, "Intentional fail candidate missing")
        require(
            outcomes_by_id["cand-intentional-fail-divergent-lr"]["status"] == "rejected",
            "Intentionally unsuccessful candidate was not rejected",
        )
        require(len(search["qualifying_candidates"]) >= 1, "No qualifying review-ready candidate produced")
        require(cycle_report["interrupt_resume_proof"] is not None, "Interrupt/resume proof missing")
        require(cycle_report["interrupt_resume_proof"]["exact_weight_parity"] is True, "Weight parity failed")
        require(cycle_report["interrupt_resume_proof"]["exact_moment_parity"] is True, "Moment parity failed")
        require(cycle_report["parent_immutable_verified"] is True, "Parent immutability violated")
        require(cycle_report["auto_promoted"] is False, "Auto-promotion must remain False")

        # Also validate >617M analytical parameter scaling spec
        beyond_617m = compiler.estimate_spec_parameters(compiler.registry.get_template("vincent-native-expanded-1p2b"))

        receipt = {
            "schema": FACTORY_SCHEMA_VERSION,
            "scope": "public_synthetic_cpu_only",
            "frontier_intelligence_claimed": False,
            "auto_promoted": False,
            "isolation": iso,
            "budget": budget.to_dict(),
            "architecture_compile": compile_report,
            "beyond_617m_scaling_estimate": beyond_617m,
            "baseline_pretrain": {k: v for k, v in base_pretrain_report.items() if k != "losses"},
            "dataset_registry_audit": {
                k: v for k, v in dataset_audit.items() if k != "details"
            },
            "cycle_report": cycle_report,
            "native_27bank_56block_bridge": native_bridge_receipt,
            "total_wall_seconds": round(perf_counter() - t_total, 4),
            "peak_rss_mib": round(process_memory_stats()["peak_rss_bytes"] / (1 << 20), 2),
        }
        if output_dir is not None:
            (work_dir / "demo_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
        return receipt
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _verify_native_unified_bridge(compiler: ArchitectureCompiler, scratch: Path) -> Dict[str, Any]:
    """Verify function-preserving cognitive attachment + Unified fast/adaptive/full + snapshot restore on 3% native graph."""
    from experiments.v9b_engine.workload import fixture, stress

    native_model, info = fixture(0.03, seed=261218)
    attach_receipt = compiler.attach_to_native(
        native_model,
        ComponentSpec(name="factory_working_memory", kind="working_memory", kwargs={"state_dim": 16}),
        verify_preservation=True,
    )
    orch = NativeUnifiedOrchestrator(native_model, scratch, lr=3e-4, chunk=4096)
    try:
        x, y = stress(1, 12, 501)
        obj = lambda m: m(x, labels=y)["loss"]
        r_fast = orch.step(obj)
        cog_params = [n for n in orch.engine.opt.params if n.startswith("factory_working_memory.")]
        orch.switch("adaptive", cog_params + ["lm_head.weight"])
        r_adapt = orch.step(obj)
        snap_path = scratch / "native.snap"
        pin = orch.save_snapshot("a" * 64, "b" * 64, snap_path)
        return {
            "peers": info["peers"],
            "blocks": info["blocks"],
            "cognitive_attachment": attach_receipt,
            "fast_step_loss": round(r_fast["loss"], 6),
            "adaptive_step_loss": round(r_adapt["loss"], 6),
            "snapshot_sha256": pin,
            "snapshot_bytes": int(snap_path.stat().st_size),
            "actual_private_weights_used": False,
        }
    finally:
        orch.close()


if __name__ == "__main__":
    out = run_factory_demonstration()
    print("FACTORY_DEMO_RECEIPT", json.dumps(out, sort_keys=True))

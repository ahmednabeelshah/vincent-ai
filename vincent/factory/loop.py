"""Autonomous Scientific Improvement Loop — 12-step evidence-driven research cycle.

Executes end-to-end without external LLM APIs and NEVER automatically promotes
any candidate into the canonical model:
  1. Evaluate current model on sealed heldout & retention panels
  2. Identify measurable capability weakness via FailureAnalysisEngine
  3. Generate testable ResearchHypothesis
  4. Select appropriate neural/learning intervention
  5. Generate eligible train-only curriculum tasks (with replay)
  6. Construct isolated candidate (immutable parent verified)
  7. Train within authorized ResourceBudget (with checkpoint journal)
  8. Evaluate against competitive controls on identical sealed panel
  9. Measure retention & computational efficiency
 10. Reject failed candidates
 11. Register successful candidates as `review_ready` for independent review
 12. Select the next research objective deterministically
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

from .cognitive import MatchedResidualControl
from .compiler import ArchitectureCompiler, VincentFactoryLM
from .contracts import CandidateStatus, ResourceBudget, model_state_digest, require, stable_digest
from .curriculum import CurriculumEngine, CurriculumTask
from .diagnostics import FailureAnalysisEngine
from .evaluator import SealedEvaluationPanel, UniversalEvaluator
from .expansion import ProgressiveExpansionEngine, capacity_utilization_diagnostics, expansion_decision
from .orchestrator import (
    FactoryCharTokenizer,
    FactoryCheckpointJournal,
    FactoryTrainer,
    TrainingConfig,
    make_task_predictor,
)
from .search import BoundedSearchEngine, ExperimentCandidateSpec, ExperimentRegistry


class AutonomousImprovementLoop:
    """Deterministic, evidence-based 12-step research orchestrator."""

    def __init__(
        self,
        *,
        budget: ResourceBudget,
        curriculum: CurriculumEngine,
        evaluator: Optional[UniversalEvaluator] = None,
        diagnostics: Optional[FailureAnalysisEngine] = None,
        compiler: Optional[ArchitectureCompiler] = None,
        expansion: Optional[ProgressiveExpansionEngine] = None,
        registry: Optional[ExperimentRegistry] = None,
    ) -> None:
        self.budget = budget
        self.curriculum = curriculum
        self.evaluator = evaluator or UniversalEvaluator()
        self.diagnostics = diagnostics or FailureAnalysisEngine(curriculum)
        self.compiler = compiler or ArchitectureCompiler()
        self.expansion = expansion or ProgressiveExpansionEngine(self.compiler)
        self.registry = registry or ExperimentRegistry()
        self.search = BoundedSearchEngine(budget, self.registry)

    def run_cycle(
        self,
        *,
        parent_model: nn.Module,
        tokenizer: FactoryCharTokenizer,
        heldout_panel: SealedEvaluationPanel,
        retention_panel: SealedEvaluationPanel,
        retention_train_tasks: Sequence[CurriculumTask],
        work_dir: Path,
        extra_candidates: Sequence[ExperimentCandidateSpec] = (),
        train_steps: int = 100,
        interrupt_at_step: Optional[int] = None,
        seed: int = 261218,
    ) -> Dict[str, Any]:
        """Execute one complete 12-step autonomous scientific improvement cycle."""
        require(self.budget.allow_auto_promotion is False, "Auto-promotion must remain disabled")
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        parent_digest = model_state_digest(parent_model)

        # Step 1: Evaluate current parent model on sealed panels
        parent_predict = make_task_predictor(parent_model, tokenizer)
        baseline_eval = self.evaluator.evaluate_panel(
            "parent-baseline",
            heldout_panel,
            parent_predict,
            retention_panel=retention_panel,
            training_tokens_used=0,
        )
        parent_ret_acc = float(baseline_eval["axes"]["catastrophic_forgetting"]["retention_accuracy"] or 0.0)
        parent_util = capacity_utilization_diagnostics(parent_model)

        # Step 2 & 3: Identify measurable capability weakness & generate hypothesis
        profile = self.diagnostics.analyze(
            "parent-baseline",
            baseline_eval["records"],
            predict_fn=parent_predict,
            ood_records=baseline_eval["ood_records"],
            counterfactual_records=baseline_eval["counterfactual_pairs"],
        )
        require(len(profile.hypotheses) >= 1, "Diagnostics must produce at least one testable hypothesis")
        primary_hyp = profile.hypotheses[0]
        target_domain = profile.weakest_domain

        # Step 4: Select neural/learning intervention candidates
        module_kind = primary_hyp.intervention_spec.get("module_kind", "working_memory")
        module_kwargs = {k: v for k, v in primary_hyp.intervention_spec.items() if k != "module_kind"}
        base_candidates = self.search.generate_candidates(
            primary_module=module_kind,
            module_kwargs=module_kwargs,
            steps=train_steps,
            seed=seed,
        )
        all_candidates = list(base_candidates) + list(extra_candidates)

        # Step 5: Generate eligible train-only tasks for the detected weakness (firewall enforced)
        target_train_tasks = list(
            self.curriculum.iter_tasks(
                [target_domain],
                split="train",
                count=64,
                complexity=1,
                deduplicate=True,
                enforce_firewall=True,
            )
        )
        # Double-check zero overlap with sealed panels
        sealed_sids = heldout_panel.semantic_ids() | retention_panel.semantic_ids()
        require(all(t.semantic_id not in sealed_sids for t in target_train_tasks), "Train/eval leakage detected")

        trained_models: Dict[str, nn.Module] = {}
        interrupt_resume_proof: Optional[Dict[str, Any]] = None

        def _evaluate_candidate(cand: ExperimentCandidateSpec) -> Dict[str, Any]:
            nonlocal interrupt_resume_proof
            # Step 6: Construct isolated candidate from immutable parent
            self.expansion.verify_parent_immutable(parent_model, parent_digest)
            expansion_receipt: Optional[Dict[str, Any]] = None
            if cand.intervention_kind == "cognitive_module" and cand.module_kind:
                cand_model, expansion_receipt, _ = self.expansion.expand_cognitive(
                    parent_model,
                    name=f"cog_{cand.candidate_id.replace('-', '_')}",
                    module_kind=cand.module_kind,
                    module_kwargs=cand.module_kwargs,
                )
            elif cand.intervention_kind == "control" and isinstance(parent_model, VincentFactoryLM):
                cand_model, _ = self.expansion.clone_immutable_parent(parent_model)
                ctrl = MatchedResidualControl(cand_model.d_model, rank=int(cand.module_kwargs.get("rank", 16)))
                cand_model.attach_extension(f"ctrl_{cand.candidate_id.replace('-', '_')}", ctrl)
            elif cand.intervention_kind == "residual_expansion":
                cand_model, expansion_receipt, _ = self.expansion.expand_residual(
                    parent_model,
                    name=f"res_{cand.candidate_id.replace('-', '_')}",
                    rank=int(cand.module_kwargs.get("rank", 16)),
                )
            else:
                cand_model, _ = self.expansion.clone_immutable_parent(parent_model)

            # Determine active selection for adaptive mode
            ext_params = tuple(n for n, _ in cand_model.named_parameters() if n.startswith(("extensions.", "lm_head.")))
            tcfg = TrainingConfig(
                mode=cand.training_mode,
                selected_params=ext_params if cand.training_mode == "adaptive" else (),
                lr=cand.lr,
                steps=cand.steps,
                batch_size=cand.batch_size,
                max_seq_len=int(getattr(cand_model, "max_seq_len", 96)),
                replay_ratio=cand.replay_ratio,
                retention_l2_coef=cand.retention_l2_coef,
                include_trace=cand.include_trace,
                seed=cand.seed,
                checkpoint_interval=max(1, cand.steps // 2),
            )
            run_id = stable_digest([parent_digest, cand.config_fingerprint(), tcfg.digest()])
            cand_dir = work_dir / cand.candidate_id
            journal = FactoryCheckpointJournal(cand_dir / "journal", run_id)

            # Step 7: Train within authorized budget (with optional interrupt/resume parity proof on primary)
            if interrupt_at_step is not None and cand.candidate_id == "cand-cognitive-primary" and interrupt_resume_proof is None:
                # Reference uninterrupted run on a cloned twin
                ref_twin = copy.deepcopy(cand_model)
                ref_trainer = FactoryTrainer(ref_twin, tokenizer, tcfg, budget=self.budget)
                ref_train = ref_trainer.train(target_train_tasks, replay_tasks=retention_train_tasks)

                # Interrupted run: stop at cut, then resume fresh trainer from journal
                part1_trainer = FactoryTrainer(cand_model, tokenizer, tcfg, budget=self.budget)
                part1 = part1_trainer.train(
                    target_train_tasks,
                    replay_tasks=retention_train_tasks,
                    journal=journal,
                    stop_after_step=interrupt_at_step,
                )
                # Fresh model shell restored strictly from disk journal
                resumed_model = copy.deepcopy(cand_model)
                with torch.no_grad():
                    for p in resumed_model.parameters():
                        p.zero_()
                resumed_trainer = FactoryTrainer(resumed_model, tokenizer, tcfg, budget=self.budget)
                train_report = resumed_trainer.train(
                    target_train_tasks,
                    replay_tasks=retention_train_tasks,
                    journal=journal,
                )
                cand_model = resumed_model
                exact_weights = train_report["final_model_digest"] == ref_train["final_model_digest"]
                exact_moments = train_report["final_moment_digest"] == ref_train["final_moment_digest"]
                exact_losses = train_report["losses"] == ref_train["losses"]
                require(exact_weights and exact_moments and exact_losses, "Interrupt/resume parity failed")
                interrupt_resume_proof = {
                    "candidate_id": cand.candidate_id,
                    "cut_step": interrupt_at_step,
                    "total_steps": tcfg.steps,
                    "part1_completed": part1["completed_steps"],
                    "resumed_from_step": train_report["resumed_from_step"],
                    "exact_weight_parity": exact_weights,
                    "exact_moment_parity": exact_moments,
                    "exact_loss_trajectory_parity": exact_losses,
                    "final_model_digest": train_report["final_model_digest"],
                }
            else:
                trainer = FactoryTrainer(cand_model, tokenizer, tcfg, budget=self.budget)
                train_report = trainer.train(
                    target_train_tasks,
                    replay_tasks=retention_train_tasks,
                    journal=journal,
                )

            # Step 8 & 9: Evaluate on sealed heldout & retention panels + measure efficiency
            cand_eval = self.evaluator.evaluate_panel(
                cand.candidate_id,
                heldout_panel,
                make_task_predictor(cand_model, tokenizer),
                retention_panel=retention_panel,
                parent_retention_accuracy=parent_ret_acc,
                training_tokens_used=train_report["tokens_seen"],
            )
            paired = self.evaluator.compare_paired(baseline_eval, cand_eval)
            ret_drop = float(cand_eval["axes"]["catastrophic_forgetting"]["forgetting_drop"] or 0.0)
            exp_ev = expansion_decision(
                utilization=parent_util,
                parent_accuracy=paired["baseline_accuracy"],
                candidate_accuracy=paired["candidate_accuracy"],
                retention_drop=ret_drop,
                matched_budget=True,
                resource_admitted=True,
                max_retention_drop=primary_hyp.max_retention_drop,
            )
            eff = self.search.compute_efficiency_score(
                accuracy_gain=paired["accuracy_delta"],
                wall_seconds=train_report["wall_seconds"],
                peak_rss_mib=train_report["peak_rss_mib"],
                tokens_seen=train_report["tokens_seen"],
            )

            # Step 10 & 11: Reject failed candidates; register qualifying candidates for review (NO auto-promotion)
            rejected_reasons: List[str] = []
            if train_report["early_rejected"]:
                rejected_reasons.append(f"early_rejected:{train_report['early_reject_reason']}")
            if paired["accuracy_delta"] < primary_hyp.minimum_gain:
                rejected_reasons.append(f"insufficient_gain:{paired['accuracy_delta']}<{primary_hyp.minimum_gain}")
            if ret_drop > primary_hyp.max_retention_drop:
                rejected_reasons.append(f"retention_forgetting:{ret_drop}>{primary_hyp.max_retention_drop}")

            status = CandidateStatus.REJECTED.value if rejected_reasons else CandidateStatus.REVIEW_READY.value
            if status == CandidateStatus.REVIEW_READY.value:
                trained_models[cand.candidate_id] = cand_model

            self.expansion.verify_parent_immutable(parent_model, parent_digest)
            return {
                "candidate_id": cand.candidate_id,
                "label": cand.label,
                "status": status,
                "promoted_to_canonical": False,
                "rejection_reasons": rejected_reasons,
                "parent_digest": parent_digest,
                "candidate_digest": train_report["final_model_digest"],
                "expansion_receipt": expansion_receipt,
                "expansion_evidence": exp_ev.to_dict(),
                "training": {k: v for k, v in train_report.items() if k != "losses"},
                "evaluation": {
                    "axes": cand_eval["axes"],
                    "per_domain": cand_eval["per_domain"],
                },
                "paired_comparison": paired,
                "efficiency": eff,
            }

        search_summary = self.search.run_search(all_candidates, _evaluate_candidate)

        # Step 12: Select next research objective from best review-ready candidate (or parent if none)
        best_id = search_summary["best_review_ready"]
        next_model = trained_models.get(best_id, parent_model) if best_id else parent_model
        next_eval = self.evaluator.evaluate_panel(
            best_id or "parent-baseline",
            heldout_panel,
            make_task_predictor(next_model, tokenizer),
            retention_panel=retention_panel,
            parent_retention_accuracy=parent_ret_acc,
        )
        next_profile = self.diagnostics.analyze(
            best_id or "parent-baseline",
            next_eval["records"],
            ood_records=next_eval["ood_records"],
            counterfactual_records=next_eval["counterfactual_pairs"],
        )
        next_objective = {
            "selected_from_model": best_id or "parent-baseline",
            "next_weakest_domain": next_profile.weakest_domain,
            "next_failure_mode": next_profile.primary_failure_mode,
            "next_hypothesis": next_profile.hypotheses[0].to_dict() if next_profile.hypotheses else None,
            "requires_independent_review_before_promotion": True,
        }

        self.expansion.verify_parent_immutable(parent_model, parent_digest)
        return {
            "parent_digest": parent_digest,
            "parent_immutable_verified": True,
            "auto_promoted": False,
            "baseline_evaluation": {
                "axes": baseline_eval["axes"],
                "per_domain": baseline_eval["per_domain"],
                "panel_digest": baseline_eval["panel_digest"],
            },
            "baseline_diagnostics": profile.to_dict(),
            "primary_hypothesis": primary_hyp.to_dict(),
            "target_training_tasks_count": len(target_train_tasks),
            "interrupt_resume_proof": interrupt_resume_proof,
            "search_summary": search_summary,
            "next_research_objective": next_objective,
        }

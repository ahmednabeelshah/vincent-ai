"""12-Step Autonomous Scientific Improvement Loop & Independent Review Registry.

Connects all Vincent Intelligence Factory subsystems into a deterministic,
evidence-driven research loop with ZERO external LLM API dependency and
strict prohibition on automatic canonical promotion:

  1. Evaluate current model on sealed held-out & retention panels
  2. Identify measurable capability weakness via diagnostic probes
  3. Generate testable, falsifiable research hypothesis
  4. Select appropriate neural or learning intervention
  5. Generate eligible train-only procedural tasks (sealed firewall checked)
  6. Construct isolated candidate (immutable parent preserved)
  7. Train within authorized free-CPU budget
  8. Evaluate against competitive matched-budget controls
  9. Measure retention and computational efficiency
 10. Reject failed candidates with structured receipts
 11. Register qualifying candidates for independent human/primary review
 12. Select next research objective based on updated capability profile
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .compiler import ArchitectureCompiler, VincentFactoryLM
from .contracts import CandidateStatus, ResearchHypothesis, ResourceBudget, model_state_digest, require, stable_digest
from .curriculum import CurriculumEngine
from .diagnostics import CapabilityProfile, FailureAnalysisEngine
from .evaluator import EvaluationReport, SealedEvaluationPanel, UniversalEvaluator
from .expansion import ProgressiveExpansionEngine
from .orchestrator import AsciiCodec, TrainingConfig, UnifiedTrainingOrchestrator
from .search import BoundedArchitectureSearch, ExperimentLedger, SearchCandidateSpec, SearchOutcome


@dataclass
class ReviewCandidateEntry:
    """Registered candidate awaiting independent review — NEVER auto-promoted."""

    candidate_id: str
    candidate_name: str
    parent_state_digest: str
    candidate_state_digest: str
    hypothesis_id: str
    status: str
    auto_promoted: bool
    requires_independent_review: bool
    heldout_accuracy: float
    baseline_accuracy: float
    accuracy_gain: float
    retention_accuracy: float
    retention_delta: float
    mcnemar_p: float
    holm_adjusted_p: float
    training_wall_seconds: float
    tokens_processed: int
    peak_rss_bytes: int

    def __post_init__(self) -> None:
        require(self.auto_promoted is False, "Automatic canonical promotion is strictly forbidden")
        require(self.requires_independent_review is True, "Independent review is mandatory")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class CandidateRegistry:
    """Durable registry of rejected and review-ready candidates (never auto-promotes)."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else None
        self.entries: List[ReviewCandidateEntry] = []
        if self.path is not None and self.path.exists():
            self.entries = [ReviewCandidateEntry(**row) for row in json.loads(self.path.read_text(encoding="utf-8"))]

    def register(self, entry: ReviewCandidateEntry) -> None:
        require(entry.auto_promoted is False, "Refusing automatic promotion")
        require(entry.status not in (CandidateStatus.REVIEW_READY.value, CandidateStatus.SCIENTIFICALLY_QUALIFIED.value), "Legacy registry cannot grant independent scientific acceptance")
        if any(e.to_dict() == entry.to_dict() for e in self.entries):
            return
        self.entries.append(entry)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps([e.to_dict() for e in self.entries], indent=2, sort_keys=True),
                encoding="utf-8",
            )

    def review_ready(self) -> List[ReviewCandidateEntry]:
        return []  # historic legacy review status is not an acceptance credential

    def rejected(self) -> List[ReviewCandidateEntry]:
        return [e for e in self.entries if e.status == CandidateStatus.REJECTED.value]


@dataclass
class ResearchCycleReport:
    """Complete structured evidence report for one 12-step autonomous research cycle."""

    cycle_id: str
    baseline_state_digest: str
    parent_immutable_verified: bool
    baseline_evaluation: Dict[str, Any]
    diagnostic_profile: Dict[str, Any]
    selected_hypothesis: Dict[str, Any]
    search_outcomes: List[Dict[str, Any]]
    rejected_candidates: List[str]
    registered_for_review: Optional[Dict[str, Any]]
    next_research_objective: Dict[str, Any]
    external_llm_api_used: bool = False
    auto_promoted: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AutonomousResearchLoop:
    """Deterministic 12-step scientific improvement engine."""

    def __init__(
        self,
        *,
        budget: Optional[ResourceBudget] = None,
        curriculum: Optional[CurriculumEngine] = None,
        compiler: Optional[ArchitectureCompiler] = None,
        registry_path: Optional[Path] = None,
        ledger_path: Optional[Path] = None,
    ) -> None:
        self.budget = budget or ResourceBudget()
        self.curriculum = curriculum or CurriculumEngine()
        self.compiler = compiler or ArchitectureCompiler()
        self.diagnostics = FailureAnalysisEngine(self.curriculum)
        self.evaluator = UniversalEvaluator(self.curriculum)
        self.expansion = ProgressiveExpansionEngine(self.compiler)
        self.orchestrator = UnifiedTrainingOrchestrator(self.budget)
        self.ledger = ExperimentLedger(ledger_path)
        self.search = BoundedArchitectureSearch(
            budget=self.budget,
            compiler=self.compiler,
            expansion_engine=self.expansion,
            orchestrator=self.orchestrator,
            evaluator=self.evaluator,
            ledger=self.ledger,
        )
        self.candidate_registry = CandidateRegistry(registry_path)

    def run_cycle(
        self,
        current_model: VincentFactoryLM,
        *,
        domains: Sequence[str],
        retention_domains: Sequence[str],
        heldout_panel: SealedEvaluationPanel,
        retention_panel: SealedEvaluationPanel,
        train_per_domain: int = 48,
        steps_per_candidate: int = 45,
        seed: int = 261218,
        include_unsuccessful_control: bool = True,
    ) -> Tuple[ResearchCycleReport, Optional[VincentFactoryLM]]:
        """Execute all 12 steps end-to-end and return structured evidence + best candidate."""
        parent_digest_before = model_state_digest(current_model)
        codec = self.orchestrator.codec

        # Step 1: Baseline evaluation on sealed held-out & retention panels
        baseline_eval = self.evaluator.evaluate(
            "baseline_parent",
            codec.make_predict_fn(current_model),
            heldout_panel,
            retention_panel=retention_panel,
            evaluate_counterfactuals=True,
            evaluate_robustness=True,
            evaluate_self_correction=True,
        )

        # Step 2: Diagnostic failure-mode probing on calibration split (never tunes on sealed panel)
        cal_tasks = self.curriculum.build_split_panel(domains, split="calibration", per_domain=6, complexity=1)
        obs = self.diagnostics.run_diagnostic_probes(
            codec.make_predict_fn(current_model),
            cal_tasks,
            run_interventions=True,
        )
        profile: CapabilityProfile = self.diagnostics.analyze(obs)

        # Step 3 & 4: Select top falsifiable hypothesis & corresponding intervention
        hypothesis: ResearchHypothesis = profile.recommendations[0]
        target_domain = hypothesis.target_domain
        target_component = str(hypothesis.intervention_spec.get("component", "working_memory"))
        if target_component not in self.compiler.registry.list_components():
            target_component = "working_memory"

        # Step 5: Generate eligible train-only tasks & enforce sealed panel firewall
        train_tasks = self.curriculum.build_split_panel([target_domain], split="train", per_domain=train_per_domain, complexity=1)
        replay_tasks = self.curriculum.build_split_panel(retention_domains, split="train", per_domain=train_per_domain, complexity=1)
        self.evaluator.assert_not_in_sealed_panels(train_tasks + replay_tasks)

        # Step 6–10: Build candidate slate, train within budget, compare vs matched controls, reject failures
        candidates = [
            SearchCandidateSpec(
                candidate_name="control_matched_unexpanded",
                expansion_kind=None,
                expansion_spec={},
                training_config=TrainingConfig(
                    mode="full", lr=5e-3, steps=steps_per_candidate, batch_size=12, replay_ratio=0.45, seed=seed
                ),
                description="Matched-budget unexpanded control with continual replay",
            ),
            SearchCandidateSpec(
                candidate_name=f"intervention_{target_component}",
                expansion_kind="cognitive_module",
                expansion_spec={"component": target_component},
                training_config=TrainingConfig(
                    mode="full", lr=5e-3, steps=steps_per_candidate, batch_size=12, replay_ratio=0.45, seed=seed
                ),
                description=f"Zero-init {target_component} extension targeting {target_domain}",
            ),
        ]
        if include_unsuccessful_control:
            candidates.append(
                SearchCandidateSpec(
                    candidate_name="intentional_unsuccessful_destabilized",
                    expansion_kind=None,
                    expansion_spec={},
                    training_config=TrainingConfig(
                        mode="fast",
                        optimizer_name="sgd",
                        lr=0.8,
                        steps=steps_per_candidate,
                        batch_size=12,
                        replay_ratio=0.0,
                        seed=seed,
                    ),
                    description="Intentionally unsuccessful destabilized control (high-LR SGD, zero replay)",
                )
            )

        outcomes, best_bundle = self.search.run_search(
            current_model,
            candidates,
            train_tasks=train_tasks,
            replay_tasks=replay_tasks,
            calibration_tasks=cal_tasks,
            heldout_panel=heldout_panel,
            retention_panel=retention_panel,
            baseline_report=baseline_eval,
            max_retention_drop=0.10,
            min_accuracy_gain=0.05,
        )

        # Step 10 & 11: Record rejected candidates & register qualifying candidate for independent review
        rejected_names = [o.candidate_name for o in outcomes if o.status == CandidateStatus.REJECTED.value]
        for o in outcomes:
            if o.status == CandidateStatus.REJECTED.value:
                self.candidate_registry.register(
                    ReviewCandidateEntry(
                        candidate_id=f"cand-{o.candidate_digest[:12]}",
                        candidate_name=o.candidate_name,
                        parent_state_digest=parent_digest_before,
                        candidate_state_digest=o.receipt_digest,
                        hypothesis_id=hypothesis.hypothesis_id,
                        status=CandidateStatus.REJECTED.value,
                        auto_promoted=False,
                        requires_independent_review=True,
                        heldout_accuracy=o.heldout_accuracy,
                        baseline_accuracy=o.baseline_accuracy,
                        accuracy_gain=o.accuracy_gain,
                        retention_accuracy=o.retention_accuracy,
                        retention_delta=o.retention_delta,
                        mcnemar_p=o.raw_p_value,
                        holm_adjusted_p=o.holm_adjusted_p,
                        training_wall_seconds=o.training_wall_seconds,
                        tokens_processed=o.tokens_processed,
                        peak_rss_bytes=o.peak_rss_bytes,
                    )
                )

        registered_entry: Optional[ReviewCandidateEntry] = None
        best_model: Optional[VincentFactoryLM] = None
        if best_bundle is not None:
            best_spec, best_model, best_eval, best_train = best_bundle
            best_outcome = next(o for o in outcomes if o.candidate_name == best_spec.candidate_name)
            registered_entry = ReviewCandidateEntry(
                candidate_id=f"cand-{best_spec.digest()[:12]}",
                candidate_name=best_spec.candidate_name,
                parent_state_digest=parent_digest_before,
                candidate_state_digest=best_train.final_state_digest,
                hypothesis_id=hypothesis.hypothesis_id,
                status=CandidateStatus.EXPLORATORY.value,
                auto_promoted=False,
                requires_independent_review=True,
                heldout_accuracy=best_outcome.heldout_accuracy,
                baseline_accuracy=best_outcome.baseline_accuracy,
                accuracy_gain=best_outcome.accuracy_gain,
                retention_accuracy=best_outcome.retention_accuracy,
                retention_delta=best_outcome.retention_delta,
                mcnemar_p=best_outcome.raw_p_value,
                holm_adjusted_p=best_outcome.holm_adjusted_p,
                training_wall_seconds=best_outcome.training_wall_seconds,
                tokens_processed=best_outcome.tokens_processed,
                peak_rss_bytes=best_outcome.peak_rss_bytes,
            )
            self.candidate_registry.register(registered_entry)

        # Step 12: Select next research objective from updated capability state
        post_model = best_model if best_model is not None else current_model
        post_obs = self.diagnostics.run_diagnostic_probes(
            codec.make_predict_fn(post_model),
            cal_tasks,
            run_interventions=False,
        )
        post_profile = self.diagnostics.analyze(post_obs)
        next_obj = {
            "next_target_domain": post_profile.weakest_domain,
            "current_calibration_accuracy": post_profile.weakest_accuracy,
            "recommended_hypothesis": post_profile.recommendations[0].to_dict(),
            "suggested_next_complexity": 2 if post_profile.weakest_accuracy >= 0.85 else 1,
        }

        parent_immutable = model_state_digest(current_model) == parent_digest_before
        require(parent_immutable, "Immutable baseline parent mutated during research loop")

        cycle_id = f"cycle-{stable_digest([parent_digest_before, hypothesis.hypothesis_id, [o.receipt_digest for o in outcomes]])[:12]}"
        report = ResearchCycleReport(
            cycle_id=cycle_id,
            baseline_state_digest=parent_digest_before,
            parent_immutable_verified=parent_immutable,
            baseline_evaluation=baseline_eval.to_dict(),
            diagnostic_profile=profile.to_dict(),
            selected_hypothesis=hypothesis.to_dict(),
            search_outcomes=[o.to_dict() for o in outcomes],
            rejected_candidates=rejected_names,
            registered_for_review=None,  # independent sealed acceptance is separate
            next_research_objective=next_obj,
            external_llm_api_used=False,
            auto_promoted=False,
        )
        return report, best_model

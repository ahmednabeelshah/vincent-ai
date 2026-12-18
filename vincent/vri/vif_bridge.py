"""Versioned Integration Bridge between Vincent Research Intelligence (VRI) and Vincent Intelligence Factory (VIF).

Implements the complete 15-step VRI <-> VIF scientific invention loop using VIF
(`vincent.factory.*`) as the experimental laboratory without modifying VIF source code:
  1. Evaluate Vincent's capabilities (VIF UniversalEvaluator)
  2. Identify a measurable weakness (VIF FailureAnalysisEngine + VRI ScientificReasoningEngine)
  3. Generate competing scientific hypotheses (VRI ScientificReasoningEngine)
  4. Invent candidate mechanisms (VRI MathDiscoveryEngine + ArchitectureInventionEngine)
  5. Translate candidates into valid architecture/algorithm specs & validate safety/controls
  6. Send candidates to VIF (function-preserving attachment on isolated clone)
  7. Generate appropriate training tasks (VIF CurriculumEngine + sealed firewall)
  8. Execute bounded multi-seed experiments (VIF UnifiedTrainingOrchestrator)
  9. Compare against conventional, parameter-matched, random-search, and fixed-search controls
 10. Analyse failures and successes (VRI IndependentVerificationEngine)
 11. Update research memory (VRI ResearchMemory, preserving negative results & dedup)
 12. Improve the research strategy (VRI MetaResearchEngine)
 13. Register qualified candidates for independent human review (VIF CandidateRegistry; NO auto-promotion)
 14. Select the next research objective & generate subsequent hypothesis
 15. Repeat within approved resource budgets
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from vincent.factory import (
    ArchitectureCompiler,
    CandidateRegistry,
    CandidateStatus,
    CurriculumEngine,
    EvaluationReport,
    FailureAnalysisEngine,
    ReviewCandidateEntry,
    SealedEvaluationPanel,
    TrainingConfig,
    TrainingReceipt,
    UnifiedTrainingOrchestrator,
    UniversalEvaluator,
    VincentFactoryLM,
    model_state_digest,
)

from .arch_invention import ArchGraphSpec, ArchitectureInventionEngine, InventedNeuralModule
from .contracts import (
    VIF_BRIDGE_CONTRACT_VERSION,
    VRI_SCHEMA_VERSION,
    InventionCandidate,
    InventionKind,
    ScientificHypothesis,
    VRIBudget,
    VerificationVerdict,
    process_memory_stats,
    require,
    stable_digest,
)
from .math_discovery import MathDiscoveryEngine, SynthesizedOptimizerRule
from .memory import ResearchMemory
from .meta_research import MetaResearchEngine, ResearchProposal
from .reasoning import EvidenceAnalysisReport, ScientificReasoningEngine
from .synthesis import AlgorithmSynthesisEngine, SynthesizedCandidateBundle
from .verification import IndependentVerificationEngine


@dataclass(frozen=True)
class VIFExperimentRequest:
    """Versioned contract payload sent from VRI to VIF experimental laboratory."""

    contract_version: str
    request_id: str
    invention_id: str
    invention_name: str
    hypothesis_id: str
    arm_role: str  # "invented" | "conventional_control" | "matched_control" | "random_control" | "fixed_control" | "destabilized_control"
    graph_spec: Optional[Dict[str, Any]]
    training_config: Dict[str, Any]
    seeds: Tuple[int, ...]
    target_domain: str
    retention_domains: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VIFExperimentResponse:
    """Versioned contract response returned by VIF to VRI."""

    contract_version: str
    request_id: str
    invention_id: str
    invention_name: str
    arm_role: str
    parent_state_digest: str
    parent_immutable_verified: bool
    function_preserved_at_step0: bool
    max_abs_step0_logit_diff: float
    added_parameters: int
    reproducibility_verified: bool
    contamination_free: bool
    eval_reports_by_seed: Dict[int, EvaluationReport]
    train_receipts_by_seed: Dict[int, TrainingReceipt]
    models_by_seed: Dict[int, VincentFactoryLM]
    pre_rejection_reasons: List[str] = field(default_factory=list)
    wall_seconds: float = 0.0
    tokens_processed: int = 0
    peak_rss_bytes: int = 0


class VIFLaboratoryBridge:
    """Versioned adapter executing VRI-synthesized candidates inside VIF safely."""

    CONTRACT_VERSION = VIF_BRIDGE_CONTRACT_VERSION

    def __init__(
        self,
        *,
        budget: VRIBudget,
        curriculum: Optional[CurriculumEngine] = None,
        compiler: Optional[ArchitectureCompiler] = None,
        registry_path: Optional[Path] = None,
    ) -> None:
        self.budget = budget
        self.vif_budget = budget.to_vif_budget()
        self.curriculum = curriculum or CurriculumEngine()
        self.compiler = compiler or ArchitectureCompiler()
        self.diagnostics = FailureAnalysisEngine(self.curriculum)
        self.evaluator = UniversalEvaluator(self.curriculum)
        self.orchestrator = UnifiedTrainingOrchestrator(self.vif_budget)
        self.candidate_registry = CandidateRegistry(registry_path)

    def evaluate_model(
        self,
        model: VincentFactoryLM,
        *,
        label: str,
        heldout_panel: SealedEvaluationPanel,
        retention_panel: SealedEvaluationPanel,
        parent_retention_accuracy: Optional[float] = None,
        full_probes: bool = True,
    ) -> EvaluationReport:
        predict_fn = self.orchestrator.codec.make_predict_fn(model)
        return self.evaluator.evaluate(
            label,
            predict_fn,
            heldout_panel,
            retention_panel=retention_panel,
            parent_retention_accuracy=parent_retention_accuracy,
            evaluate_counterfactuals=True,
            evaluate_robustness=full_probes,
            evaluate_self_correction=False,
        )

    def diagnose_model(
        self,
        model: VincentFactoryLM,
        *,
        domains: Sequence[str],
        per_domain: int = 6,
    ) -> Dict[str, Any]:
        cal_tasks = self.curriculum.build_split_panel(domains, split="calibration", per_domain=per_domain, complexity=1)
        obs = self.diagnostics.run_diagnostic_probes(
            self.orchestrator.codec.make_predict_fn(model),
            cal_tasks,
            run_interventions=True,
        )
        return self.diagnostics.analyze(obs).to_dict()

    @staticmethod
    def _attach_isolated(
        parent_model: VincentFactoryLM,
        module: Optional[torch.nn.Module],
        ext_name: str,
    ) -> Tuple[VincentFactoryLM, bool, float, int]:
        """Clone parent_model, attach zero-init module, and verify exact step-0 preservation."""
        child = copy.deepcopy(parent_model)
        if module is None:
            return child, True, 0.0, 0

        vocab = int(parent_model.vocab_size)
        probe_x = torch.tensor([[1, 2, 3, 4]], dtype=torch.long) % vocab
        was_training = parent_model.training
        parent_model.eval()
        with torch.no_grad():
            before_logits = parent_model(probe_x)["logits"].detach().clone()
        parent_model.train(was_training)

        mod_copy = copy.deepcopy(module)
        safe_name = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in ext_name)
        if not safe_name or not safe_name[0].isalpha():
            safe_name = f"vri_{safe_name}"
        child.attach_extension(safe_name, mod_copy)

        child.eval()
        with torch.no_grad():
            after_logits = child(probe_x)["logits"].detach()
        max_diff = float((after_logits - before_logits).abs().max().item())
        preserved = max_diff <= 1e-5
        added_params = int(sum(p.numel() for p in mod_copy.parameters()))
        return child, preserved, max_diff, added_params

    def execute_experiment(
        self,
        *,
        parent_model: VincentFactoryLM,
        request: VIFExperimentRequest,
        module: Optional[torch.nn.Module],
        train_tasks: Sequence[Any],
        replay_tasks: Sequence[Any],
        heldout_panel: SealedEvaluationPanel,
        retention_panel: SealedEvaluationPanel,
        parent_retention_accuracy: float,
        check_reproducibility: bool = False,
    ) -> VIFExperimentResponse:
        """Execute a versioned multi-seed experiment in VIF while keeping parent_model immutable."""
        require(request.contract_version == self.CONTRACT_VERSION, "VIF bridge contract version mismatch")
        parent_digest_before = model_state_digest(parent_model)
        t0 = time.perf_counter()

        # Verify zero contamination with sealed panels before any training
        contam_free = True
        pre_reject: List[str] = []
        try:
            self.evaluator.assert_not_in_sealed_panels(list(train_tasks) + list(replay_tasks))
        except ValueError as exc:
            contam_free = False
            pre_reject.append(f"contamination_violation:{exc}")

        working_parent, preserved, max_diff, added_params = self._attach_isolated(
            parent_model, module, f"vri_{request.invention_id}"
        )
        if not preserved:
            pre_reject.append(f"step0_preservation_failed:{max_diff:.2e}")

        eval_by_seed: Dict[int, EvaluationReport] = {}
        receipts_by_seed: Dict[int, TrainingReceipt] = {}
        models_by_seed: Dict[int, VincentFactoryLM] = {}
        total_tokens = 0
        max_rss = 0
        repro_ok = False

        if contam_free and preserved:
            base_cfg_dict = dict(request.training_config)
            for idx, seed in enumerate(request.seeds):
                cfg_dict = dict(base_cfg_dict)
                cfg_dict["seed"] = int(seed)
                cfg = TrainingConfig(**cfg_dict)
                try:
                    trained, rec = self.orchestrator.train_candidate(
                        working_parent,
                        train_tasks,
                        cfg,
                        replay_tasks=replay_tasks,
                    )
                    if check_reproducibility and idx == 0:
                        # Replay 2-step prefix deterministically on a fresh clone to confirm bit-exact reproducibility
                        mini_cfg_dict = dict(cfg_dict)
                        mini_cfg_dict["steps"] = min(2, cfg.steps)
                        mini_cfg = TrainingConfig(**mini_cfg_dict)
                        _, r_a = self.orchestrator.train_candidate(
                            working_parent, train_tasks, mini_cfg, replay_tasks=replay_tasks
                        )
                        _, r_b = self.orchestrator.train_candidate(
                            working_parent, train_tasks, mini_cfg, replay_tasks=replay_tasks
                        )
                        repro_ok = r_a.final_state_digest == r_b.final_state_digest
                    rep = self.evaluate_model(
                        trained,
                        label=f"{request.invention_name}_s{seed}",
                        heldout_panel=heldout_panel,
                        retention_panel=retention_panel,
                        parent_retention_accuracy=parent_retention_accuracy,
                        full_probes=False,
                    )
                    eval_by_seed[seed] = rep
                    receipts_by_seed[seed] = rec
                    models_by_seed[seed] = trained
                    total_tokens += int(rec.tokens_processed)
                    if rec.steps_completed != cfg.steps:
                        pre_reject.append(f"incomplete_budget_seed_{seed}")
                    if check_reproducibility and idx == 0:
                        total_tokens += int(r_a.tokens_processed) + int(r_b.tokens_processed)
                    max_rss = max(max_rss, int(rec.peak_rss_bytes))
                except ValueError as exc:
                    pre_reject.append(f"train_failed_seed_{seed}:{exc}")

        parent_immutable = model_state_digest(parent_model) == parent_digest_before
        require(parent_immutable, "Immutable parent checkpoint mutated during VIF execution")
        wall_s = round(time.perf_counter() - t0, 5)
        max_rss = max(max_rss, process_memory_stats()["peak_rss_bytes"])

        return VIFExperimentResponse(
            contract_version=self.CONTRACT_VERSION,
            request_id=request.request_id,
            invention_id=request.invention_id,
            invention_name=request.invention_name,
            arm_role=request.arm_role,
            parent_state_digest=parent_digest_before,
            parent_immutable_verified=parent_immutable,
            function_preserved_at_step0=preserved,
            max_abs_step0_logit_diff=round(max_diff, 8),
            added_parameters=added_params,
            reproducibility_verified=repro_ok,
            contamination_free=contam_free,
            eval_reports_by_seed=eval_by_seed,
            train_receipts_by_seed=receipts_by_seed,
            models_by_seed=models_by_seed,
            pre_rejection_reasons=pre_reject,
            wall_seconds=wall_s,
            tokens_processed=total_tokens,
            peak_rss_bytes=max_rss,
        )

    def register_for_human_review(
        self,
        *,
        verdict: VerificationVerdict,
        hypothesis_id: str,
        parent_state_digest: str,
        candidate_state_digest: str,
    ) -> ReviewCandidateEntry:
        """Register a qualified candidate in VIF CandidateRegistry (NEVER auto-promotes)."""
        status = CandidateStatus.EXPLORATORY.value if verdict.qualified_for_review else CandidateStatus.REJECTED.value
        entry = ReviewCandidateEntry(
            candidate_id=verdict.invention_id,
            candidate_name=verdict.invention_name,
            parent_state_digest=parent_state_digest,
            candidate_state_digest=candidate_state_digest,
            hypothesis_id=hypothesis_id,
            status=status,
            auto_promoted=False,
            requires_independent_review=True,
            heldout_accuracy=verdict.mean_heldout_accuracy,
            baseline_accuracy=verdict.baseline_mean_accuracy,
            accuracy_gain=verdict.accuracy_gain_vs_baseline,
            retention_accuracy=verdict.retention_mean_accuracy,
            retention_delta=verdict.retention_delta,
            mcnemar_p=verdict.mcnemar_raw_p,
            holm_adjusted_p=verdict.holm_adjusted_p,
            training_wall_seconds=verdict.wall_seconds,
            tokens_processed=verdict.tokens_processed,
            peak_rss_bytes=verdict.peak_rss_bytes,
        )
        self.candidate_registry.register(entry)
        return entry


@dataclass
class IntegratedCycleReceipt:
    """Complete scientific audit receipt for one 15-step VRI <-> VIF cycle."""

    schema: str
    vif_contract_version: str
    cycle_index: int
    cycle_id: str
    operating_mode: str
    parent_state_digest: str
    parent_immutable_verified: bool
    baseline_evaluation: Dict[str, Any]
    evidence_analysis: Dict[str, Any]
    selected_hypothesis: Dict[str, Any]
    synthesized_inventions: List[Dict[str, Any]]
    sandbox_rejected_inventions: List[Dict[str, Any]]
    control_outcomes: Dict[str, Dict[str, Any]]
    verification_verdicts: List[Dict[str, Any]]
    meta_strategy_updates: List[Dict[str, Any]]
    registered_for_review: List[Dict[str, Any]]
    rejected_candidates: List[str]
    subsequent_hypothesis: Dict[str, Any]
    memory_audit: Dict[str, Any]
    cycle_wall_seconds: float
    auto_promoted: bool = False
    external_llm_api_used: bool = False
    frontier_creativity_claimed: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class IntegratedVRIPipeline:
    """Executes the full 15-step VRI <-> VIF scientific discovery & validation cycle."""

    def __init__(
        self,
        *,
        budget: VRIBudget,
        bridge: VIFLaboratoryBridge,
        memory: ResearchMemory,
        reasoning: Optional[ScientificReasoningEngine] = None,
        math_engine: Optional[MathDiscoveryEngine] = None,
        arch_engine: Optional[ArchitectureInventionEngine] = None,
        synthesis: Optional[AlgorithmSynthesisEngine] = None,
        meta_research: Optional[MetaResearchEngine] = None,
        verifier: Optional[IndependentVerificationEngine] = None,
        seed: int = 261218,
    ) -> None:
        self.budget = budget
        self.bridge = bridge
        self.memory = memory
        self.reasoning = reasoning or ScientificReasoningEngine()
        self.math_engine = math_engine or MathDiscoveryEngine(seed=seed)
        self.arch_engine = arch_engine or ArchitectureInventionEngine(seed=seed)
        self.synthesis = synthesis or AlgorithmSynthesisEngine(self.arch_engine)
        self.meta_research = meta_research or MetaResearchEngine(
            math_engine=self.math_engine, arch_engine=self.arch_engine, seed=seed
        )
        self.verifier = verifier or IndependentVerificationEngine()

    def run_15_step_cycle(
        self,
        *,
        parent_model: VincentFactoryLM,
        domains: Sequence[str],
        retention_domains: Sequence[str],
        heldout_panel: SealedEvaluationPanel,
        retention_panel: SealedEvaluationPanel,
        cycle_index: int = 1,
        operating_mode: str = "adaptive",
        human_objective: Optional[Dict[str, Any]] = None,
        seeds: Sequence[int] = (261218, 261235),
        steps_per_arm: int = 36,
        train_per_domain: int = 48,
        include_unsafe_and_destabilized_tests: bool = True,
    ) -> Tuple[IntegratedCycleReceipt, Optional[VincentFactoryLM]]:
        """Execute all 15 integrated VRI <-> VIF steps deterministically within CPU budget."""
        t0 = time.perf_counter()
        parent_digest = model_state_digest(parent_model)
        active_seeds = tuple(int(s) for s in seeds[: self.budget.max_seeds_per_verification])
        require(bool(active_seeds) and len(active_seeds)==len(set(active_seeds)), "distinct nonempty training seeds required")
        steps = min(int(steps_per_arm), self.budget.max_steps_per_candidate)

        # Step 1: Evaluate Vincent's baseline capabilities on sealed held-out & retention panels
        baseline_eval = self.bridge.evaluate_model(
            parent_model,
            label="vincent_baseline_parent",
            heldout_panel=heldout_panel,
            retention_panel=retention_panel,
            full_probes=True,
        )
        base_ret_acc = float(baseline_eval.dimensions["catastrophic_forgetting"]["retention_accuracy"])
        baseline_by_seed = {s: baseline_eval for s in active_seeds}

        # Step 2 & 3: Identify measurable weakness & generate competing falsifiable hypotheses
        diag_profile = self.bridge.diagnose_model(parent_model, domains=domains, per_domain=6)
        analysis: EvidenceAnalysisReport = self.reasoning.generate_competing_hypotheses(
            eval_report=baseline_eval.to_dict(),
            diagnostic_profile=diag_profile,
            memory_records=self.memory.evidence,
            human_objective=human_objective if operating_mode == "assisted" else None,
            max_hypotheses=4,
        )
        for h in analysis.competing_hypotheses:
            self.memory.record_hypothesis(h.to_dict())
        self.memory.add_unresolved_questions(analysis.unresolved_questions)

        prioritized = self.meta_research.prioritize_hypotheses(analysis.competing_hypotheses)
        selected_hyp: ScientificHypothesis = prioritized[0]
        target_domain = selected_hyp.target_domain

        # Step 4: Invent candidate mechanisms (NOT pre-enumerated in initial config)
        n_invented = min(2, self.budget.max_candidates_per_cycle - 4 - int(include_unsafe_and_destabilized_tests))
        require(n_invented >= 1, "Candidate budget cannot fund four controls and one invention")
        proposals: List[ResearchProposal] = self.meta_research.generate_adaptive_proposals(
            hypothesis=selected_hyp,
            d_model=int(parent_model.d_model),
            count=n_invented,
            seed=active_seeds[0] + cycle_index * 101,
        )
        fixed_prop = self.meta_research.fixed_control.propose(
            d_model=int(parent_model.d_model), seed=active_seeds[0]
        )
        random_prop = self.meta_research.random_control.propose(
            d_model=int(parent_model.d_model), seed=active_seeds[0] + cycle_index * 37
        )

        # Step 5: Translate candidates into typed IR, audit safety, generate tests & controls
        valid_bundles: List[Tuple[ResearchProposal, SynthesizedCandidateBundle, InventionCandidate]] = []
        sandbox_rejected: List[Dict[str, Any]] = []

        for prop in proposals:
            bundle = self.synthesis.synthesize_and_validate(prop.graph_spec, budget=self.budget)
            est = self.arch_engine.estimate_graph_resources(prop.graph_spec)
            inv = InventionCandidate(
                invention_id=f"inv-{bundle.ir.ir_id[-10:]}",
                name=prop.graph_spec.name,
                invention_kind=InventionKind.HYBRID_ALGORITHMIC_MECHANISM.value,
                hypothesis_id=selected_hyp.hypothesis_id,
                strategy_origin=prop.strategy_arm,
                novelty_score=prop.novelty_score,
                structural_descriptor=prop.graph_spec.structural_descriptor(),
                math_expression=prop.graph_spec.math_activation,
                arch_graph=prop.graph_spec.to_dict(),
                ir_program=bundle.ir.to_dict(),
                estimated_parameters=est["parameters"],
                estimated_flops_per_token=est["flops_per_token_forward"],
                estimated_ram_bytes=est["ram_peak_bytes"],
                estimated_storage_bytes=est["storage_fp32_bytes"],
                parent_invention_id=prop.graph_spec.parent_graph_id,
            )
            self.memory.record_invention(inv.to_dict())
            if bundle.validation.passed:
                valid_bundles.append((prop, bundle, inv))
            else:
                sandbox_rejected.append({"invention": inv.to_dict(), "validation": bundle.validation.to_dict()})
                self.memory.record_rejection(
                    approach_id=inv.invention_id,
                    approach_name=inv.name,
                    fingerprint=inv.fingerprint(),
                    reasons=bundle.validation.rejection_reasons,
                )

        # Demonstrate sandbox rejection of an unsafe/unstable synthesized candidate
        if include_unsafe_and_destabilized_tests and proposals:
            unsafe_bundle = self.synthesis.synthesize_and_validate(
                proposals[0].graph_spec,
                budget=self.budget,
                custom_source_override="import os\ndef bad(): return os.listdir('.')\n",
            )
            unstable_bundle = self.synthesis.synthesize_and_validate(
                proposals[0].graph_spec,
                budget=self.budget,
                inject_instability=True,
            )
            for tag, bad_b in (("unsafe_ast_candidate", unsafe_bundle), ("nan_unstable_candidate", unstable_bundle)):
                sandbox_rejected.append({"candidate_tag": tag, "validation": bad_b.validation.to_dict()})
                self.memory.record_rejection(
                    approach_id=f"rej-{tag}",
                    approach_name=tag,
                    fingerprint=stable_digest([tag, bad_b.ir.ir_id]),
                    reasons=bad_b.validation.rejection_reasons,
                )

        # Step 7: Generate eligible train-only tasks for the detected weakness + retention replay
        train_tasks = self.bridge.curriculum.build_split_panel(
            [target_domain], split="train", per_domain=train_per_domain, complexity=1
        )
        replay_tasks = self.bridge.curriculum.build_split_panel(
            retention_domains, split="train", per_domain=train_per_domain, complexity=1
        )
        self.bridge.evaluator.assert_not_in_sealed_panels(train_tasks + replay_tasks)

        # Step 6, 8, 9: Send controls and invented candidates to VIF for bounded multi-seed experiments
        def _run_arm(
            *,
            inv_id: str,
            inv_name: str,
            arm_role: str,
            module: Optional[torch.nn.Module],
            graph_spec: Optional[ArchGraphSpec],
            lr: float,
            replay_ratio: float,
            mode: str = "full",
            optimizer_name: str = "adamw",
            check_repro: bool = False,
        ) -> VIFExperimentResponse:
            tcfg = TrainingConfig(
                mode=mode,
                optimizer_name=optimizer_name,
                lr=lr,
                steps=steps,
                batch_size=12,
                replay_ratio=replay_ratio,
                seed=active_seeds[0],
            )
            req = VIFExperimentRequest(
                contract_version=self.bridge.CONTRACT_VERSION,
                request_id=f"req-{stable_digest([inv_id, parent_digest, tcfg.digest(), active_seeds])[:12]}",
                invention_id=inv_id,
                invention_name=inv_name,
                hypothesis_id=selected_hyp.hypothesis_id,
                arm_role=arm_role,
                graph_spec=graph_spec.to_dict() if graph_spec else None,
                training_config=tcfg.to_dict(),
                seeds=active_seeds,
                target_domain=target_domain,
                retention_domains=tuple(retention_domains),
            )
            return self.bridge.execute_experiment(
                parent_model=parent_model,
                request=req,
                module=module,
                train_tasks=train_tasks,
                replay_tasks=replay_tasks,
                heldout_panel=heldout_panel,
                retention_panel=retention_panel,
                parent_retention_accuracy=base_ret_acc,
                check_reproducibility=check_repro,
            )

        # Execute the 4 independent controls: conventional unexpanded, parameter-matched, fixed-search, random-search
        conv_resp = _run_arm(
            inv_id="ctrl-conventional",
            inv_name="conventional_unexpanded_control",
            arm_role="conventional_control",
            module=None,
            graph_spec=None,
            lr=5e-3,
            replay_ratio=0.45,
        )
        matched_mod = valid_bundles[0][1].matched_control if valid_bundles else None
        matched_resp = _run_arm(
            inv_id="ctrl-matched-residual",
            inv_name="parameter_matched_residual_control",
            arm_role="matched_control",
            module=matched_mod,
            graph_spec=None,
            lr=5e-3,
            replay_ratio=0.45,
        )
        fixed_bundle = self.synthesis.synthesize_and_validate(fixed_prop.graph_spec, budget=self.budget)
        fixed_resp = _run_arm(
            inv_id="ctrl-fixed-search",
            inv_name="fixed_search_control",
            arm_role="fixed_control",
            module=fixed_bundle.module,
            graph_spec=fixed_prop.graph_spec,
            lr=fixed_prop.lr,
            replay_ratio=fixed_prop.replay_ratio,
        )
        random_bundle = self.synthesis.synthesize_and_validate(random_prop.graph_spec, budget=self.budget)
        random_resp = _run_arm(
            inv_id="ctrl-random-search",
            inv_name="random_search_control",
            arm_role="random_control",
            module=random_bundle.module,
            graph_spec=random_prop.graph_spec,
            lr=random_prop.lr,
            replay_ratio=random_prop.replay_ratio,
        )

        def _mean_acc(resp: VIFExperimentResponse) -> float:
            if not resp.eval_reports_by_seed:
                return 0.0
            vals = [r.dimensions["generated_answer_accuracy"]["accuracy"] for r in resp.eval_reports_by_seed.values()]
            return sum(vals) / len(vals)

        control_means = {
            "conventional_unexpanded": round(_mean_acc(conv_resp), 5),
            "parameter_matched_residual": round(_mean_acc(matched_resp), 5),
            "fixed_search": round(_mean_acc(fixed_resp), 5),
            "random_search": round(_mean_acc(random_resp), 5),
        }

        controls_complete = all(set(r.eval_reports_by_seed)==set(active_seeds) and not r.pre_rejection_reasons
                                for r in (conv_resp, matched_resp, fixed_resp, random_resp))

        # Execute invented candidates + optional genuinely unsuccessful destabilized candidate
        candidate_runs: List[Dict[str, Any]] = []
        resp_by_inv_id: Dict[str, VIFExperimentResponse] = {}
        proposal_by_inv_id: Dict[str, ResearchProposal] = {}
        inv_by_id: Dict[str, InventionCandidate] = {}

        for idx, (prop, bundle, inv) in enumerate(valid_bundles):
            tcfg = TrainingConfig(
                mode="full",
                lr=prop.lr,
                steps=steps,
                batch_size=12,
                replay_ratio=prop.replay_ratio,
                seed=active_seeds[0],
            )
            exp_fp = self.memory.experiment_fingerprint(
                parent_state_digest=parent_digest,
                panel_digest=heldout_panel.sealed_digest,
                invention_fingerprint=inv.fingerprint(),
                training_config_digest=tcfg.digest(),
                seeds=active_seeds,
            )
            if self.memory.has_experiment(exp_fp):
                self.memory.record_duplicate_skip(exp_fp)
                continue

            resp = _run_arm(
                inv_id=inv.invention_id,
                inv_name=inv.name,
                arm_role="invented",
                module=bundle.module,
                graph_spec=prop.graph_spec,
                lr=prop.lr,
                replay_ratio=prop.replay_ratio,
                check_repro=(idx == 0),
            )
            resp_by_inv_id[inv.invention_id] = resp
            proposal_by_inv_id[inv.invention_id] = prop
            inv_by_id[inv.invention_id] = inv
            candidate_runs.append(
                {
                    "invention_id": inv.invention_id,
                    "invention_name": inv.name,
                    "experiment_fingerprint": exp_fp,
                    "eval_reports_by_seed": resp.eval_reports_by_seed,
                    "train_receipts_by_seed": resp.train_receipts_by_seed,
                    "models_by_seed": resp.models_by_seed,
                    "added_parameters": resp.added_parameters,
                    "reproducibility_verified": resp.reproducibility_verified,
                    "contamination_free": resp.contamination_free,
                    "pre_rejection_reasons": resp.pre_rejection_reasons,
                    "wall_seconds": resp.wall_seconds,
                    "peak_rss_bytes": resp.peak_rss_bytes,
                    "tokens_processed": resp.tokens_processed,
                }
            )

        if include_unsafe_and_destabilized_tests:
            bad_resp = _run_arm(
                inv_id="inv-destabilized-neg-ctrl",
                inv_name="unsuccessful_destabilized_candidate",
                arm_role="destabilized_control",
                module=None,
                graph_spec=None,
                lr=0.85,
                replay_ratio=0.0,
                mode="fast",
                optimizer_name="sgd",
            )
            resp_by_inv_id["inv-destabilized-neg-ctrl"] = bad_resp
            candidate_runs.append(
                {
                    "invention_id": "inv-destabilized-neg-ctrl",
                    "invention_name": "unsuccessful_destabilized_candidate",
                    "experiment_fingerprint": stable_digest(["destabilized", parent_digest, cycle_index]),
                    "eval_reports_by_seed": bad_resp.eval_reports_by_seed,
                    "train_receipts_by_seed": bad_resp.train_receipts_by_seed,
                    "models_by_seed": bad_resp.models_by_seed,
                    "added_parameters": 0,
                    "reproducibility_verified": bad_resp.reproducibility_verified,
                    "contamination_free": bad_resp.contamination_free,
                    "pre_rejection_reasons": bad_resp.pre_rejection_reasons,
                    "wall_seconds": bad_resp.wall_seconds,
                    "peak_rss_bytes": bad_resp.peak_rss_bytes,
                    "tokens_processed": bad_resp.tokens_processed,
                }
            )

        # Step 10: Independent scientific verification with Holm-Bonferroni correction
        verdicts: List[VerificationVerdict] = self.verifier.verify_arm_suite(
            baseline_reports_by_seed=baseline_by_seed,
            candidate_runs=candidate_runs,
            matched_control_mean_acc=control_means["parameter_matched_residual"],
            random_control_mean_acc=control_means["random_search"],
            fixed_control_mean_acc=control_means["fixed_search"],
            min_gain_vs_baseline=selected_hyp.minimum_effect_size,
            max_retention_drop=selected_hyp.max_retention_drop,
        )

        # Step 11, 12, 13: Update ResearchMemory, adapt MetaResearch strategy, register review-ready candidates
        strategy_updates: List[Dict[str, Any]] = []
        registered_entries: List[Dict[str, Any]] = []
        rejected_names: List[str] = []
        best_model: Optional[VincentFactoryLM] = None
        best_gain = -1.0

        run_fp_map = {r["invention_id"]: r["experiment_fingerprint"] for r in candidate_runs}
        for verdict in verdicts:
            resp = resp_by_inv_id[verdict.invention_id]
            ep_status = self.reasoning.classify_evidence_tier(
                has_matched_control=False,  # exploratory proxy, not an isolated matched causal intervention
                has_counterfactual_intervention=False,
                seeds_replicated=len(verdict.seeds_evaluated),
                retention_checked=True,
                holm_adjusted_p=verdict.holm_adjusted_p,
                effect_size=verdict.accuracy_gain_vs_baseline,
            )
            self.memory.record_experiment(
                fingerprint=run_fp_map[verdict.invention_id],
                experiment_record={
                    **verdict.to_dict(),
                    "hypothesis_id": selected_hyp.hypothesis_id,
                    "target_domain": target_domain,
                    "mechanism_family": selected_hyp.mechanism_family,
                    "epistemic_status": ep_status,
                    "accuracy_gain": verdict.accuracy_gain_vs_baseline,
                },
            )
            if controls_complete and verdict.invention_id in proposal_by_inv_id and operating_mode in ("adaptive", "autonomous"):
                upd = self.meta_research.update_from_outcome(
                    proposal=proposal_by_inv_id[verdict.invention_id],
                    accuracy_gain=min(verdict.accuracy_gain_vs_baseline, verdict.mean_heldout_accuracy - max(control_means.values())),
                    retention_delta=verdict.retention_delta,
                    qualified=False,  # never reward acceptance as feedback
                )
                self.memory.record_strategy_update(upd)
                strategy_updates.append(upd)

            cand_digest = (
                next(iter(resp.train_receipts_by_seed.values())).final_state_digest
                if resp.train_receipts_by_seed
                else parent_digest
            )
            entry = self.bridge.register_for_human_review(
                verdict=verdict,
                hypothesis_id=selected_hyp.hypothesis_id,
                parent_state_digest=parent_digest,
                candidate_state_digest=cand_digest,
            )
            if verdict.qualified_for_review:
                registered_entries.append(entry.to_dict())
                if verdict.accuracy_gain_vs_baseline > best_gain and resp.models_by_seed:
                    best_gain = verdict.accuracy_gain_vs_baseline
                    best_model = resp.models_by_seed[active_seeds[0]]
            else:
                rejected_names.append(verdict.invention_name)

        # Step 14: Generate subsequent research hypothesis from post-cycle evidence
        post_model = best_model if best_model is not None else parent_model
        post_eval = self.bridge.evaluate_model(
            post_model,
            label="post_cycle_state",
            heldout_panel=heldout_panel,
            retention_panel=retention_panel,
            parent_retention_accuracy=base_ret_acc,
            full_probes=False,
        )
        post_diag = self.bridge.diagnose_model(post_model, domains=domains, per_domain=6)
        subsequent_hyp = self.reasoning.generate_followup_hypothesis(
            previous_hypothesis=selected_hyp,
            verdicts=[v.to_dict() for v in verdicts],
            post_eval_report=post_eval.to_dict(),
            post_diagnostic_profile=post_diag,
            memory_records=self.memory.evidence,
        )
        self.memory.record_hypothesis(subsequent_hyp.to_dict())

        parent_immutable = model_state_digest(parent_model) == parent_digest
        require(parent_immutable, "Immutable parent checkpoint modified during VRI cycle")

        control_summary = {
            "conventional_unexpanded": {
                "mean_heldout_accuracy": control_means["conventional_unexpanded"],
                "wall_seconds": conv_resp.wall_seconds,
                "tokens_processed": conv_resp.tokens_processed,
            },
            "parameter_matched_residual": {
                "mean_heldout_accuracy": control_means["parameter_matched_residual"],
                "added_parameters": matched_resp.added_parameters,
                "wall_seconds": matched_resp.wall_seconds,
                "tokens_processed": matched_resp.tokens_processed,
            },
            "fixed_search": {
                "mean_heldout_accuracy": control_means["fixed_search"],
                "added_parameters": fixed_resp.added_parameters,
                "wall_seconds": fixed_resp.wall_seconds,
                "tokens_processed": fixed_resp.tokens_processed,
            },
            "random_search": {
                "mean_heldout_accuracy": control_means["random_search"],
                "added_parameters": random_resp.added_parameters,
                "wall_seconds": random_resp.wall_seconds,
                "tokens_processed": random_resp.tokens_processed,
            },
        }

        cid = f"vri-cycle-{stable_digest([cycle_index, parent_digest, selected_hyp.hypothesis_id, [v.receipt_digest for v in verdicts]])[:12]}"
        receipt = IntegratedCycleReceipt(
            schema=VRI_SCHEMA_VERSION,
            vif_contract_version=self.bridge.CONTRACT_VERSION,
            cycle_index=cycle_index,
            cycle_id=cid,
            operating_mode=operating_mode,
            parent_state_digest=parent_digest,
            parent_immutable_verified=parent_immutable,
            baseline_evaluation=baseline_eval.to_dict(),
            evidence_analysis=analysis.to_dict(),
            selected_hypothesis=selected_hyp.to_dict(),
            synthesized_inventions=[inv.to_dict() for _, _, inv in valid_bundles],
            sandbox_rejected_inventions=sandbox_rejected,
            control_outcomes=control_summary,
            verification_verdicts=[v.to_dict() for v in verdicts],
            meta_strategy_updates=strategy_updates,
            registered_for_review=registered_entries,
            rejected_candidates=rejected_names,
            subsequent_hypothesis=subsequent_hyp.to_dict(),
            memory_audit=self.memory.export_audit_bundle(),
            cycle_wall_seconds=round(time.perf_counter() - t0, 4),
            auto_promoted=False,
            external_llm_api_used=False,
            frontier_creativity_claimed=False,
        )
        return receipt, best_model

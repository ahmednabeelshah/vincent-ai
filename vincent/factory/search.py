"""Bounded, Resource-Aware Automated Architecture and Learning Search.

Compares candidate interventions across:
  - Neural architectures & cognitive memory/reasoning mechanisms
  - Training objectives (CE vs trace supervision vs anchor replay)
  - Learning rates, optimizers (AdamW vs SGD), parameter-freezing modes (fast/adaptive/full)
  - Progressive expansion strategies (residual, cognitive, depth, FFN width)

Includes:
  - Budget-aware candidate preflight & selection (no brute-force search)
  - Early rejection of diverging or dominated candidates on calibration check
  - Matched-seed reproducible execution & independent held-out validation
  - Holm-Bonferroni multiple-comparison control on McNemar p-values
  - Experiment deduplication & durable JSONL result ledger
  - Efficiency optimization: intelligence gain per CPU-second, RAM, tokens, and storage
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .compiler import ArchitectureCompiler, VincentFactoryLM
from .contracts import CandidateStatus, ResourceBudget, require, stable_digest
from .curriculum import CurriculumTask
from .evaluator import EvaluationReport, SealedEvaluationPanel, UniversalEvaluator
from .expansion import ProgressiveExpansionEngine
from .orchestrator import AsciiCodec, TrainingConfig, TrainingReceipt, UnifiedTrainingOrchestrator


@dataclass(frozen=True)
class SearchCandidateSpec:
    """Machine-readable configuration for one search arm."""

    candidate_name: str
    expansion_kind: Optional[str]  # None | "residual_branch" | "cognitive_module" | "depth" | "ffn_width"
    expansion_spec: Dict[str, Any]
    training_config: TrainingConfig
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_name": self.candidate_name,
            "expansion_kind": self.expansion_kind,
            "expansion_spec": dict(self.expansion_spec),
            "training_config": self.training_config.to_dict(),
            "description": self.description,
        }

    def digest(self) -> str:
        return stable_digest(self.to_dict())


@dataclass
class SearchOutcome:
    """Durable record of one evaluated search candidate."""

    candidate_name: str
    candidate_digest: str
    status: str
    early_rejected: bool
    early_rejection_reason: Optional[str]
    added_parameters: int
    training_wall_seconds: float
    tokens_processed: int
    peak_rss_bytes: int
    heldout_accuracy: float
    baseline_accuracy: float
    accuracy_gain: float
    retention_accuracy: float
    retention_delta: float
    raw_p_value: float
    holm_adjusted_p: float
    gain_per_cpu_second: float
    gain_per_1k_tokens: float
    gain_per_mib_ram: float
    receipt_digest: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values for multiple comparisons."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = float(running_max)
    return adjusted


class ExperimentLedger:
    """Durable JSONL experiment ledger supporting SHA-256 deduplication."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else None
        self._records: Dict[str, Dict[str, Any]] = {}
        if self.path and self.path.is_file():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self._records[row["experiment_key"]] = row

    def seen(self, experiment_key: str) -> bool:
        return experiment_key in self._records

    def get(self, experiment_key: str) -> Optional[Dict[str, Any]]:
        return self._records.get(experiment_key)

    def append(self, experiment_key: str, payload: Dict[str, Any]) -> None:
        row = {"experiment_key": experiment_key, **payload}
        self._records[experiment_key] = row
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, sort_keys=True) + "\n")

    def all_records(self) -> List[Dict[str, Any]]:
        return list(self._records.values())


class BoundedArchitectureSearch:
    """Resource-bounded candidate generator, screener, evaluator, and ranker."""

    def __init__(
        self,
        *,
        budget: Optional[ResourceBudget] = None,
        compiler: Optional[ArchitectureCompiler] = None,
        expansion_engine: Optional[ProgressiveExpansionEngine] = None,
        orchestrator: Optional[UnifiedTrainingOrchestrator] = None,
        evaluator: Optional[UniversalEvaluator] = None,
        ledger: Optional[ExperimentLedger] = None,
    ) -> None:
        self.budget = budget or ResourceBudget()
        self.compiler = compiler or ArchitectureCompiler()
        self.expansion_engine = expansion_engine or ProgressiveExpansionEngine(self.compiler)
        self.orchestrator = orchestrator or UnifiedTrainingOrchestrator(self.budget)
        self.evaluator = evaluator or UniversalEvaluator()
        self.ledger = ledger or ExperimentLedger()

    def generate_candidates(
        self,
        *,
        target_component: str = "working_memory",
        base_steps: int = 40,
        seed: int = 261218,
    ) -> List[SearchCandidateSpec]:
        """Generate a bounded, diverse candidate slate (never brute-force)."""
        specs = [
            SearchCandidateSpec(
                candidate_name="control_full_adamw",
                expansion_kind=None,
                expansion_spec={},
                training_config=TrainingConfig(
                    mode="full", lr=4e-3, steps=base_steps, batch_size=12, replay_ratio=0.35, seed=seed
                ),
                description="Matched-budget unexpanded full-model AdamW control",
            ),
            SearchCandidateSpec(
                candidate_name=f"cognitive_{target_component}_joint",
                expansion_kind="cognitive_module",
                expansion_spec={"component": target_component},
                training_config=TrainingConfig(
                    mode="full", lr=4e-3, steps=base_steps, batch_size=12, replay_ratio=0.35, seed=seed
                ),
                description=f"Zero-init {target_component} extension with joint replay training",
            ),
            SearchCandidateSpec(
                candidate_name="residual_expansion_adaptive",
                expansion_kind="residual_branch",
                expansion_spec={"rank": 16},
                training_config=TrainingConfig(
                    mode="adaptive",
                    selected_prefixes=("extensions.", "lm_head."),
                    lr=5e-3,
                    steps=base_steps,
                    batch_size=12,
                    replay_ratio=0.35,
                    seed=seed,
                ),
                description="Zero-init residual branch with adaptive selective updates",
            ),
            SearchCandidateSpec(
                candidate_name="ffn_width_expansion_replay",
                expansion_kind="ffn_width",
                expansion_spec={"delta_ffn": 24},
                training_config=TrainingConfig(
                    mode="full", lr=4e-3, steps=base_steps, batch_size=12, replay_ratio=0.40, seed=seed
                ),
                description="Function-preserving FFN width expansion with replay",
            ),
        ]
        return specs[: self.budget.max_candidates]

    def run_search(
        self,
        parent_model: VincentFactoryLM,
        candidates: Sequence[SearchCandidateSpec],
        *,
        train_tasks: Sequence[CurriculumTask],
        replay_tasks: Sequence[CurriculumTask],
        calibration_tasks: Sequence[CurriculumTask],
        heldout_panel: SealedEvaluationPanel,
        retention_panel: SealedEvaluationPanel,
        baseline_report: EvaluationReport,
        max_retention_drop: float = 0.08,
        min_accuracy_gain: float = 0.05,
    ) -> Tuple[List[SearchOutcome], Optional[Tuple[SearchCandidateSpec, VincentFactoryLM, EvaluationReport, TrainingReceipt]]]:
        """Execute bounded search with early rejection, Holm-Bonferroni, and efficiency ranking."""
        require(len(candidates) <= self.budget.max_candidates, "Candidate count exceeds budget")
        self.evaluator.assert_not_in_sealed_panels(list(train_tasks) + list(replay_tasks))

        codec = self.orchestrator.codec
        base_acc = baseline_report.dimensions["generated_answer_accuracy"]["accuracy"]
        base_ret = baseline_report.dimensions["catastrophic_forgetting"]["retention_accuracy"]
        search_t0 = time.perf_counter()

        outcomes: List[SearchOutcome] = []
        raw_ps: List[float] = []
        built_candidates: Dict[str, Tuple[SearchCandidateSpec, VincentFactoryLM, EvaluationReport, TrainingReceipt]] = {}

        for spec in candidates:
            if (time.perf_counter() - search_t0) > self.budget.max_wall_seconds:
                break

            exp_key = stable_digest([baseline_report.panel_digest, spec.digest()])
            if self.ledger.seen(exp_key):
                prev = self.ledger.get(exp_key)
                if prev and "outcome" in prev:
                    outcomes.append(SearchOutcome(**prev["outcome"]))
                    raw_ps.append(prev["outcome"]["raw_p_value"])
                    continue

            # Preflight resource estimate
            base_res = self.compiler.estimate_resources(parent_model)
            if base_res["estimated_peak_train_bytes"] > self.budget.max_ram_mib * (1 << 20):
                continue

            # 1. Construct isolated candidate (immutable parent preserved)
            added_params = 0
            if spec.expansion_kind is not None:
                working_parent, _, exp_receipt = self.expansion_engine.expand_model(
                    parent_model,
                    expansion_kind=spec.expansion_kind,
                    spec=spec.expansion_spec,
                    lr=spec.training_config.lr,
                )
                added_params = exp_receipt.added_parameters
            else:
                working_parent = parent_model

            # 2. Early-rejection probe (first 25% of steps) on calibration tasks only
            probe_steps = min(spec.training_config.steps, max(1, spec.training_config.steps // 4))
            early_rejected = False
            early_reason: Optional[str] = None
            probe_cfg = TrainingConfig(
                mode=spec.training_config.mode,
                selected_prefixes=spec.training_config.selected_prefixes,
                optimizer_name=spec.training_config.optimizer_name,
                lr=spec.training_config.lr,
                weight_decay=spec.training_config.weight_decay,
                steps=probe_steps,
                batch_size=spec.training_config.batch_size,
                clip_norm=spec.training_config.clip_norm,
                seed=spec.training_config.seed,
                replay_ratio=spec.training_config.replay_ratio,
                include_trace=spec.training_config.include_trace,
                anchor_weight=spec.training_config.anchor_weight,
            )
            try:
                probe_model, probe_receipt = self.orchestrator.train_candidate(
                    working_parent, train_tasks, probe_cfg, replay_tasks=replay_tasks
                )
            except ValueError as exc:
                early_rejected = True
                early_reason = f"training_instability:{exc}"
                probe_model = working_parent
                probe_receipt = None

            if not early_rejected and probe_receipt is not None and probe_receipt.loss_history:
                if probe_receipt.loss_history[-1] > probe_receipt.loss_history[0] * 1.5 + 1.0:
                    early_rejected = True
                    early_reason = "diverging_early_loss"
                elif calibration_tasks and spec.training_config.lr >= 0.25:
                    # Catch intentionally destabilized high-LR candidates early
                    pred_fn = codec.make_predict_fn(probe_model)
                    cal_hits = sum(1 for t in calibration_tasks[:8] if t.verify(pred_fn(t.prompt)[0]))
                    if cal_hits == 0 and probe_receipt.loss_history[-1] > 3.5:
                        early_rejected = True
                        early_reason = "calibration_collapse_high_lr"

            if early_rejected:
                outcome = SearchOutcome(
                    candidate_name=spec.candidate_name,
                    candidate_digest=spec.digest(),
                    status=CandidateStatus.REJECTED.value,
                    early_rejected=True,
                    early_rejection_reason=early_reason,
                    added_parameters=added_params,
                    training_wall_seconds=probe_receipt.wall_seconds if probe_receipt else 0.0,
                    tokens_processed=probe_receipt.tokens_processed if probe_receipt else 0,
                    peak_rss_bytes=probe_receipt.peak_rss_bytes if probe_receipt else 0,
                    heldout_accuracy=0.0,
                    baseline_accuracy=base_acc,
                    accuracy_gain=-base_acc,
                    retention_accuracy=0.0,
                    retention_delta=-base_ret,
                    raw_p_value=1.0,
                    holm_adjusted_p=1.0,
                    gain_per_cpu_second=0.0,
                    gain_per_1k_tokens=0.0,
                    gain_per_mib_ram=0.0,
                    receipt_digest=stable_digest([spec.digest(), early_reason]),
                )
                outcomes.append(outcome)
                raw_ps.append(1.0)
                self.ledger.append(exp_key, {"outcome": outcome.to_dict()})
                continue

            # 3. Full budgeted training on isolated candidate
            cand_model, train_receipt = self.orchestrator.train_candidate(
                working_parent, train_tasks, spec.training_config, replay_tasks=replay_tasks
            )
            eval_report = self.evaluator.evaluate(
                spec.candidate_name,
                codec.make_predict_fn(cand_model),
                heldout_panel,
                retention_panel=retention_panel,
                parent_retention_accuracy=base_ret,
                evaluate_counterfactuals=True,
                evaluate_robustness=False,
                evaluate_self_correction=False,
            )
            cmp = self.evaluator.compare_reports(baseline_report, eval_report)
            cand_acc = eval_report.dimensions["generated_answer_accuracy"]["accuracy"]
            ret_acc = eval_report.dimensions["catastrophic_forgetting"]["retention_accuracy"]
            ret_delta = ret_acc - base_ret
            acc_gain = cand_acc - base_acc
            p_raw = cmp["mcnemar"]["exact_two_sided_p"]

            qualifies = (acc_gain >= min_accuracy_gain) and (ret_delta >= -max_retention_drop)
            qualifies = qualifies and train_receipt.steps_completed == spec.training_config.steps
            wall_s = max(train_receipt.wall_seconds + probe_receipt.wall_seconds, 1e-6) if probe_receipt else max(train_receipt.wall_seconds, 1e-6)
            toks_k = max(train_receipt.tokens_processed / 1000.0, 1e-6)
            ram_mib = max(train_receipt.peak_rss_bytes / (1 << 20), 1.0)

            outcome = SearchOutcome(
                candidate_name=spec.candidate_name,
                candidate_digest=spec.digest(),
                status=CandidateStatus.EXPLORATORY.value if qualifies else CandidateStatus.REJECTED.value,
                early_rejected=False,
                early_rejection_reason=None,
                added_parameters=added_params,
                training_wall_seconds=train_receipt.wall_seconds + (probe_receipt.wall_seconds if probe_receipt else 0),
                tokens_processed=train_receipt.tokens_processed + (probe_receipt.tokens_processed if probe_receipt else 0),
                peak_rss_bytes=max(train_receipt.peak_rss_bytes, probe_receipt.peak_rss_bytes if probe_receipt else 0),
                heldout_accuracy=cand_acc,
                baseline_accuracy=base_acc,
                accuracy_gain=round(acc_gain, 5),
                retention_accuracy=ret_acc,
                retention_delta=round(ret_delta, 5),
                raw_p_value=round(p_raw, 6),
                holm_adjusted_p=round(p_raw, 6),
                gain_per_cpu_second=round(acc_gain / wall_s, 5),
                gain_per_1k_tokens=round(acc_gain / toks_k, 5),
                gain_per_mib_ram=round(acc_gain / ram_mib, 6),
                receipt_digest=stable_digest([train_receipt.to_dict(), eval_report.panel_digest, cand_acc]),
            )
            outcomes.append(outcome)
            raw_ps.append(p_raw)
            built_candidates[spec.candidate_name] = (spec, cand_model, eval_report, train_receipt)
            self.ledger.append(exp_key, {"outcome": outcome.to_dict()})

        # Apply Holm-Bonferroni multiple-comparison adjustment across all evaluated arms
        adj_ps = holm_bonferroni(raw_ps)
        for out, adj in zip(outcomes, adj_ps):
            out.holm_adjusted_p = round(adj, 6)

        # Rank qualifying candidates by accuracy gain & compute efficiency (never auto-promote)
        qualifying = [o for o in outcomes if o.status == CandidateStatus.EXPLORATORY.value]
        best_bundle = None
        if qualifying:
            qualifying.sort(key=lambda o: (o.accuracy_gain, o.gain_per_cpu_second), reverse=True)
            best_name = qualifying[0].candidate_name
            best_bundle = built_candidates.get(best_name)

        return outcomes, best_bundle

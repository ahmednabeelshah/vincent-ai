"""Sections 9, 10 & 14: Autonomous Research Orchestration & Continuous Scheduler Readiness.

Preserves all Phase 3 corrections from commits 39bbf3e5..6fb80d24 and completes:
  1. `DurableExperimentQueue` — Cross-process `fcntl.flock` transaction locking,
     job-ID collision rejection, dependency management, AND monotonic `fence_epoch` +
     `lease_token` stale-worker fencing (`PermissionError("stale_worker_fenced:...")`).
  2. `AutonomousResearchOrchestrator` — Full 15-step autonomous research cycle with:
       - Strictly matched search budgets (`search_budget_matched: True`): Adaptive,
         Fixed, and Random search ALL evaluate identical candidate counts (`K=2`),
         identical steps, identical tokens, and identical seeds!
       - Exploratory-only winner selection per strategy (zero confirmation leakage)
       - Mandatory reproducibility probe on EVERY candidate (`check_repro=True`)
       - Fail-closed validation of ALL controls
       - Retention-preserving training (`parent_output_distillation` / `frozen_parent_extension` /
         `gradient_conflict_projection`) applied fairly to both inventions and strong controls
       - Measured information gain vs hypothetical EIG separation
  3. `ContinuousResearchScheduler` — Persistent, lease-protected, budget-enforcing
     controller refusing indefinite scheduling prior to qualification & owner approval.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import fcntl
from functools import wraps
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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
    VincentFactoryLM,
    model_state_digest,
)
from vincent.factory.cognitive import MatchedResidualControl
from vincent.vri.arch_invention import ArchitectureInventionEngine
from vincent.vri.meta_research import FixedSearchControl, RandomSearchControl

from .algo_engineering import ComputeEngineeringLab
from .arch_invention import ExpandableArchitectureInventor
from .contracts import (
    OperatingMode,
    SCIENTIST_SCHEMA_VERSION,
    WORK_INTEGRATION_CONTRACT_VERSION,
    ImmutableAcceptancePolicy,
    Phase3Budget,
    WorkIntegrationEnvelope,
    process_memory_stats,
    require,
    stable_digest,
)
from .knowledge import ScientificKnowledgeBase
from .math_invention import AdvancedMathInventor
from .programmes import build_four_research_programmes
from .reasoning import AutonomousScientificReasoner, DynamicScientificHypothesis
from .retention_learning import train_with_retention_mechanism
from .strategy import AdaptiveResearchStrategyEngine, Phase3Proposal
from .verification import ConfirmationVerdict, SealedVerificationAuthority


@dataclass
class ExperimentQueueItem:
    """Durable experiment queue job with dependency, lease, and monotonic stale-worker fencing."""

    job_id: str
    track: str
    config_fingerprint: str
    depends_on: List[str] = field(default_factory=list)
    status: str = "queued"
    attempts: int = 0
    max_retries: int = 2
    lease_holder: Optional[str] = None
    lease_expires_at: float = 0.0
    fence_epoch: int = 0
    lease_token: Optional[str] = None
    error_message: Optional[str] = None
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _queue_transaction(method):
    """Serialize queue transactions across CPU worker processes via fcntl.flock."""

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        if getattr(self, "_transaction_active", False):
            return method(self, *args, **kwargs)
        lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            self._transaction_active = True
            try:
                if self.path.is_file():
                    self._load()
                return method(self, *args, **kwargs)
            finally:
                self._transaction_active = False
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    return wrapped


class DurableExperimentQueue:
    """Persistent, cross-process serialized queue with dependencies, leases & stale-worker fencing."""

    def __init__(self, path: Path, *, max_concurrent_leases: int = 2, lease_timeout_s: float = 120.0) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_concurrent_leases = max(1, int(max_concurrent_leases))
        self.lease_timeout_s = float(lease_timeout_s)
        self.items: Dict[str, ExperimentQueueItem] = {}
        if self.path.is_file():
            self._load()

    def _load(self) -> None:
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        self.items = {k: ExperimentQueueItem(**v) for k, v in raw.get("items", {}).items()}

    def _persist(self) -> None:
        raw = json.dumps(
            {
                "schema": SCIENTIST_SCHEMA_VERSION,
                "max_concurrent_leases": self.max_concurrent_leases,
                "items": {k: v.to_dict() for k, v in sorted(self.items.items())},
            },
            indent=2,
            sort_keys=True,
        )
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=self.path.parent, prefix=".vri3-q-", delete=False
        ) as tf:
            tf.write(raw)
            tf.flush()
            os.fsync(tf.fileno())
            tmp = Path(tf.name)
        os.replace(tmp, self.path)

    def _assert_active_fence(
        self,
        item: ExperimentQueueItem,
        *,
        lease_token: Optional[str] = None,
        worker_id: Optional[str] = None,
        fence_epoch: Optional[int] = None,
    ) -> None:
        """Reject any stale or unauthorized worker attempting to mutate a leased job."""
        if item.status != "leased":
            raise PermissionError(
                f"stale_worker_fenced:job={item.job_id}:status={item.status}:epoch={item.fence_epoch}"
            )
        if lease_token is not None and item.lease_token != lease_token:
            raise PermissionError(
                f"stale_worker_fenced:job={item.job_id}:token_mismatch:{lease_token}!={item.lease_token}"
            )
        if worker_id is not None and item.lease_holder != worker_id:
            raise PermissionError(
                f"stale_worker_fenced:job={item.job_id}:holder_mismatch:{worker_id}!={item.lease_holder}"
            )
        if fence_epoch is not None and item.fence_epoch != fence_epoch:
            raise PermissionError(
                f"stale_worker_fenced:job={item.job_id}:epoch_mismatch:{fence_epoch}!={item.fence_epoch}"
            )

    @_queue_transaction
    def enqueue(
        self,
        *,
        job_id: str,
        track: str,
        config_fingerprint: str,
        depends_on: Sequence[str] = (),
        max_retries: int = 2,
        payload: Optional[Dict[str, Any]] = None,
    ) -> Tuple[ExperimentQueueItem, bool]:
        """Enqueue a job unless its config_fingerprint is already active/completed; reject ID collisions."""
        for existing in self.items.values():
            if existing.config_fingerprint == config_fingerprint and existing.status in ("queued", "leased", "completed"):
                return existing, False
        require(job_id not in self.items, "Queue job ID collision")
        item = ExperimentQueueItem(
            job_id=job_id,
            track=track,
            config_fingerprint=config_fingerprint,
            depends_on=list(depends_on),
            max_retries=max_retries,
            payload=dict(payload or {}),
        )
        self.items[job_id] = item
        self._persist()
        return item, True

    @_queue_transaction
    def active_lease_count(self, now: Optional[float] = None) -> int:
        ts = time.time() if now is None else now
        return sum(1 for it in self.items.values() if it.status == "leased" and it.lease_expires_at > ts)

    @_queue_transaction
    def reclaim_expired_leases(self, now: Optional[float] = None) -> int:
        ts = time.time() if now is None else now
        reclaimed = 0
        for it in self.items.values():
            if it.status == "leased" and it.lease_expires_at <= ts:
                it.status = "queued" if it.attempts <= it.max_retries else "failed"
                it.lease_holder = None
                it.lease_token = None
                it.lease_expires_at = 0.0
                it.error_message = "lease_timeout_reclaimed"
                reclaimed += 1
        if reclaimed:
            self._persist()
        return reclaimed

    @_queue_transaction
    def acquire_next_lease(self, worker_id: str, *, now: Optional[float] = None) -> Optional[ExperimentQueueItem]:
        """Acquire a concurrency-bounded, fenced lease for the next dependency-ready queued item."""
        ts = time.time() if now is None else now
        self.reclaim_expired_leases(ts)
        if self.active_lease_count(ts) >= self.max_concurrent_leases:
            return None
        for job_id in sorted(self.items):
            it = self.items[job_id]
            if it.status != "queued":
                continue
            deps_ok = all(dep in self.items and self.items[dep].status == "completed" for dep in it.depends_on)
            if not deps_ok:
                continue
            it.status = "leased"
            it.attempts += 1
            it.fence_epoch += 1
            it.lease_holder = worker_id
            it.lease_token = f"{job_id}:e{it.fence_epoch}:{worker_id}"
            it.lease_expires_at = ts + self.lease_timeout_s
            self._persist()
            return copy.deepcopy(it)
        return None

    @_queue_transaction
    def mark_completed(
        self,
        job_id: str,
        *,
        lease_token: Optional[str] = None,
        worker_id: Optional[str] = None,
        fence_epoch: Optional[int] = None,
    ) -> None:
        require(job_id in self.items, f"Unknown queue job: {job_id}")
        it = self.items[job_id]
        self._assert_active_fence(it, lease_token=lease_token, worker_id=worker_id, fence_epoch=fence_epoch)
        it.status = "completed"
        it.lease_holder = None
        it.lease_token = None
        it.lease_expires_at = 0.0
        self._persist()

    @_queue_transaction
    def mark_transient_failure(
        self,
        job_id: str,
        error: str,
        *,
        lease_token: Optional[str] = None,
        worker_id: Optional[str] = None,
        fence_epoch: Optional[int] = None,
    ) -> str:
        """Re-queue job on transient error if retries remain; strictly fence stale workers."""
        require(job_id in self.items, f"Unknown queue job: {job_id}")
        it = self.items[job_id]
        self._assert_active_fence(it, lease_token=lease_token, worker_id=worker_id, fence_epoch=fence_epoch)
        it.lease_holder = None
        it.lease_token = None
        it.lease_expires_at = 0.0
        it.error_message = error
        it.status = "queued" if it.attempts <= it.max_retries else "failed"
        self._persist()
        return it.status

    @_queue_transaction
    def summary(self) -> Dict[str, Any]:
        counts: Dict[str, int] = {}
        for it in self.items.values():
            counts[it.status] = counts.get(it.status, 0) + 1
        return {
            "total_jobs": len(self.items),
            "status_counts": counts,
            "max_concurrent_leases": self.max_concurrent_leases,
            "active_leases": self.active_lease_count(),
        }


class AutonomousResearchOrchestrator:
    """Executes the 15-step Phase 3 cycle with matched budgets, retention protection & fresh confirmation."""

    def __init__(
        self,
        *,
        work_dir: Path,
        budget: Optional[Phase3Budget] = None,
        verification_authority: Optional[SealedVerificationAuthority] = None,
        mode: OperatingMode = OperatingMode.ADAPTIVE,
        retention_mechanism: str = "parent_output_distillation",
        seed: int = 261218,
    ) -> None:
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.budget = budget or Phase3Budget()
        self.mode = mode
        self.retention_mechanism = retention_mechanism
        self.seed = int(seed)

        if verification_authority is not None:
            self.verification = verification_authority
            self.curriculum = verification_authority.curriculum
        else:
            self.curriculum = CurriculumEngine(master_seed=seed)
            self.verification = SealedVerificationAuthority(
                policy=ImmutableAcceptancePolicy(),
                curriculum=self.curriculum,
            )

        self.compiler = ArchitectureCompiler()
        self.diagnostics = FailureAnalysisEngine(self.curriculum)
        self.trainer = UnifiedTrainingOrchestrator(self.budget.to_vif_budget())
        self.candidate_registry = CandidateRegistry(self.work_dir / "review_registry.json")

        self.knowledge = ScientificKnowledgeBase(storage_dir=self.work_dir / "knowledge")
        self.reasoner = AutonomousScientificReasoner()
        self.math_inventor = AdvancedMathInventor(seed=seed)
        self.arch_inventor = ExpandableArchitectureInventor(seed=seed)
        self.compute_lab = ComputeEngineeringLab()
        self.strategy = AdaptiveResearchStrategyEngine(
            math_inventor=self.math_inventor,
            arch_inventor=self.arch_inventor,
            seed=seed,
        )
        self.queue = DurableExperimentQueue(
            self.work_dir / "experiment_queue.json",
            max_concurrent_leases=self.budget.max_parallel_tracks,
            lease_timeout_s=self.budget.lease_timeout_seconds,
        )

        self.completed_cycles: int = 0
        self.cycle_receipts: List[Dict[str, Any]] = []
        self._session_checkpoints: Dict[int, Tuple[Path, str]] = {}

    def _eval_on_panel(
        self,
        model: VincentFactoryLM,
        *,
        label: str,
        panel: SealedEvaluationPanel,
        retention_panel: SealedEvaluationPanel,
        parent_retention_acc: Optional[float] = None,
    ) -> EvaluationReport:
        return self.verification.evaluator.evaluate(
            label,
            self.trainer.codec.make_predict_fn(model),
            panel,
            retention_panel=retention_panel,
            parent_retention_accuracy=parent_retention_acc,
            evaluate_counterfactuals=True,
            evaluate_robustness=False,
            evaluate_self_correction=False,
        )

    @staticmethod
    def _verify_step0_preservation(parent_model: VincentFactoryLM, module: Optional[torch.nn.Module], ext_name: str) -> Tuple[bool, float, int]:
        if module is None:
            return True, 0.0, 0
        child = copy.deepcopy(parent_model)
        probe = torch.tensor([[1, 2, 3, 4]], dtype=torch.long) % int(parent_model.vocab_size)
        was_tr = parent_model.training
        parent_model.eval()
        with torch.no_grad():
            before = parent_model(probe)["logits"].detach().clone()
        parent_model.train(was_tr)
        mod_copy = copy.deepcopy(module)
        safe = "".join(c if (c.isalnum() or c == "_") else "_" for c in ext_name)
        if not safe or not safe[0].isalpha():
            safe = f"p3_{safe}"
        child.attach_extension(safe, mod_copy)
        child.eval()
        with torch.no_grad():
            after = child(probe)["logits"].detach()
        diff = float((after - before).abs().max().item())
        return diff <= 1e-5, diff, int(sum(p.numel() for p in mod_copy.parameters()))

    def _train_and_eval_arm(
        self,
        *,
        parent_model: VincentFactoryLM,
        module: Optional[torch.nn.Module],
        arm_id: str,
        arm_name: str,
        train_tasks: Sequence[Any],
        replay_tasks: Sequence[Any],
        exploratory_panel: SealedEvaluationPanel,
        confirmation_panel: SealedEvaluationPanel,
        retention_panel: SealedEvaluationPanel,
        base_ret_acc: float,
        seeds: Sequence[int],
        lr: float,
        steps: int,
        retention_mechanism: str,
        use_legacy_destabilized: bool = False,
        check_repro: bool = True,
    ) -> Dict[str, Any]:
        """Train on isolated clone with matched step/token accounting, verify reproducibility, and evaluate."""
        parent_sha = model_state_digest(parent_model)
        contam_free = True
        pre_reasons: List[str] = []
        try:
            self.verification.assert_train_tasks_uncontaminated(list(train_tasks) + list(replay_tasks))
        except ValueError as exc:
            contam_free = False
            pre_reasons.append(f"contamination:{exc}")

        preserved, max_diff, added_params = self._verify_step0_preservation(parent_model, module, arm_id)
        if not preserved:
            pre_reasons.append(f"step0_preservation_failed:{max_diff:.2e}")

        exp_accs: List[float] = []
        conf_reports: Dict[int, EvaluationReport] = {}
        models: Dict[int, VincentFactoryLM] = {}
        digests_by_seed: Dict[int, str] = {}
        # Preserve ChatGPT b065df5b guard: repro_ok stays False until proven!
        repro_ok = False
        wall_tot, toks_tot, peak_rss = 0.0, 0, 0
        bounded_steps = min(steps, self.budget.max_steps_per_candidate)

        if contam_free and preserved:
            for idx, s in enumerate(seeds):
                try:
                    if use_legacy_destabilized:
                        cfg = TrainingConfig(
                            mode="fast",
                            optimizer_name="sgd",
                            lr=0.85,
                            steps=bounded_steps,
                            batch_size=12,
                            replay_ratio=0.0,
                            anchor_weight=0.0,
                            seed=int(s),
                        )
                        trained, rec = self.trainer.train_candidate(parent_model, train_tasks, cfg, replay_tasks=replay_tasks)
                        wall_tot += float(rec.wall_seconds)
                        toks_tot += int(rec.tokens_processed)
                        peak_rss = max(peak_rss, int(rec.peak_rss_bytes))
                        digests_by_seed[int(s)] = rec.final_state_digest
                        if check_repro and idx == 0:
                            mini = TrainingConfig(mode="fast", optimizer_name="sgd", lr=0.85, steps=min(2, bounded_steps), batch_size=12, replay_ratio=0.0, seed=int(s))
                            _, ra = self.trainer.train_candidate(parent_model, train_tasks, mini, replay_tasks=replay_tasks)
                            _, rb = self.trainer.train_candidate(parent_model, train_tasks, mini, replay_tasks=replay_tasks)
                            repro_ok = ra.final_state_digest == rb.final_state_digest
                    else:
                        trained, info = train_with_retention_mechanism(
                            parent_model,
                            mechanism=retention_mechanism,
                            train_tasks=train_tasks,
                            replay_tasks=replay_tasks,
                            extension_module=module,
                            extension_name=f"ext_{arm_id[-8:]}",
                            steps=bounded_steps,
                            batch_size=12,
                            lr=lr,
                            seed=int(s),
                        )
                        wall_tot += float(info["wall_seconds"])
                        toks_tot += int(info["tokens_processed"])
                        peak_rss = max(peak_rss, int(info["peak_rss_bytes"]))
                        digests_by_seed[int(s)] = str(info["final_state_digest"])
                        if check_repro and idx == 0:
                            _, ra = train_with_retention_mechanism(
                                parent_model,
                                mechanism=retention_mechanism,
                                train_tasks=train_tasks,
                                replay_tasks=replay_tasks,
                                extension_module=module,
                                extension_name=f"ext_{arm_id[-8:]}",
                                steps=min(2, bounded_steps),
                                batch_size=12,
                                lr=lr,
                                seed=int(s),
                            )
                            _, rb = train_with_retention_mechanism(
                                parent_model,
                                mechanism=retention_mechanism,
                                train_tasks=train_tasks,
                                replay_tasks=replay_tasks,
                                extension_module=module,
                                extension_name=f"ext_{arm_id[-8:]}",
                                steps=min(2, bounded_steps),
                                batch_size=12,
                                lr=lr,
                                seed=int(s),
                            )
                            repro_ok = ra["final_state_digest"] == rb["final_state_digest"]

                    exp_rep = self._eval_on_panel(
                        trained,
                        label=f"{arm_name}_exp_s{s}",
                        panel=exploratory_panel,
                        retention_panel=retention_panel,
                        parent_retention_acc=base_ret_acc,
                    )
                    conf_rep = self._eval_on_panel(
                        trained,
                        label=f"{arm_name}_conf_s{s}",
                        panel=confirmation_panel,
                        retention_panel=retention_panel,
                        parent_retention_acc=base_ret_acc,
                    )
                    exp_accs.append(float(exp_rep.dimensions["generated_answer_accuracy"]["accuracy"]))
                    conf_reports[int(s)] = conf_rep
                    models[int(s)] = trained
                except ValueError as exc:
                    pre_reasons.append(f"train_error_s{s}:{exc}")

        require(model_state_digest(parent_model) == parent_sha, "Immutable parent mutated")
        return {
            "candidate_id": arm_id,
            "candidate_name": arm_name,
            "exploratory_mean_accuracy": (sum(exp_accs) / len(exp_accs)) if exp_accs else 0.0,
            "confirmation_reports_by_seed": conf_reports,
            "train_receipts_by_seed": {},
            "models_by_seed": models,
            "final_state_digests": digests_by_seed,
            "added_parameters": added_params,
            "reproducibility_verified": repro_ok,
            "contamination_free": contam_free,
            "pre_rejection_reasons": pre_reasons,
            "steps_per_seed": bounded_steps,
            "wall_seconds": round(wall_tot, 5),
            "tokens_processed": toks_tot,
            "peak_rss_bytes": max(peak_rss, process_memory_stats()["peak_rss_bytes"]),
        }

    def run_15_step_cycle(
        self,
        *,
        parent_model: VincentFactoryLM,
        domains: Sequence[str],
        retention_domains: Sequence[str],
        exploratory_panel: SealedEvaluationPanel,
        retention_panel: SealedEvaluationPanel,
        cycle_index: int,
        seeds: Sequence[int] = (261218, 261235),
        base_steps: int = 18,
        train_per_domain: int = 44,
        human_objective: Optional[Dict[str, Any]] = None,
        run_compute_track: bool = True,
        include_destabilized_negative_control: bool = True,
    ) -> Dict[str, Any]:
        """Execute all 15 Phase 3 steps with matched search budgets, fencing & fresh confirmation."""
        t0 = time.perf_counter()
        parent_digest = model_state_digest(parent_model)
        active_seeds = tuple(int(s) for s in seeds[: self.budget.max_seeds_per_confirmation])
        search_k = 2  # Strictly matched candidate count across Adaptive, Fixed, and Random strategies!

        # Step 1: Mint a FRESH one-time confirmation panel for this cycle
        confirmation_panel = self.verification.mint_fresh_confirmation_panel(
            domains=domains,
            per_domain=8,
            base_seed=self.seed + cycle_index * 7919,
        )

        base_exp_rep = self._eval_on_panel(
            parent_model, label="baseline_exploratory", panel=exploratory_panel, retention_panel=retention_panel
        )
        base_conf_rep = self._eval_on_panel(
            parent_model, label="baseline_confirmation", panel=confirmation_panel, retention_panel=retention_panel
        )
        base_ret_acc = float(base_conf_rep.dimensions["catastrophic_forgetting"]["retention_accuracy"])

        # Step 2 & 3: Detect anomalies & dynamically synthesize competing hypotheses
        cal_tasks = self.curriculum.build_split_panel(domains, split="calibration", per_domain=6, complexity=1)
        obs = self.diagnostics.run_diagnostic_probes(self.trainer.codec.make_predict_fn(parent_model), cal_tasks, run_interventions=True)
        diag_profile = self.diagnostics.analyze(obs).to_dict()
        anomalies, hypotheses = self.reasoner.synthesize_hypotheses(
            eval_report=base_exp_rep.to_dict(),
            diagnostic_profile=diag_profile,
            knowledge=self.knowledge,
            human_objective=human_objective if self.mode == OperatingMode.ASSISTED else None,
            max_hypotheses=4,
        )
        for h in hypotheses:
            self.knowledge.record_hypothesis(h.to_dict())

        # Step 4: Prioritize opportunities & plan long-term research agenda
        selected_hyp: DynamicScientificHypothesis = hypotheses[0]
        agenda = self.strategy.plan_long_term_agenda(hypotheses=hypotheses, knowledge=self.knowledge, horizon_cycles=3)
        target_domain = selected_hyp.target_domain

        # Parallel Track 2: Computational Engineering Research with fenced leases
        compute_receipts: List[Dict[str, Any]] = []
        if run_compute_track:
            for ir in self.compute_lab.synthesize_default_candidates():
                self.queue.enqueue(
                    job_id=f"c{cycle_index}_{ir.algorithm_id}",
                    track="compute_engineering",
                    config_fingerprint=ir.digest(),
                )
                leased = self.queue.acquire_next_lease(worker_id=f"cpu-compute-c{cycle_index}")
                if leased is not None:
                    bench = self.compute_lab.benchmark_candidate(ir, seed=active_seeds[0])
                    compute_receipts.append(bench.to_dict())
                    self.knowledge.record_algorithm(bench.to_dict())
                    self.queue.mark_completed(
                        leased.job_id,
                        lease_token=leased.lease_token,
                        worker_id=leased.lease_holder,
                        fence_epoch=leased.fence_epoch,
                    )

        # Step 5 & 6: Invent K=2 adaptive proposals with strictly matched steps
        proposals = self.strategy.propose_adaptive_candidates(
            hypothesis=selected_hyp,
            d_model=int(parent_model.d_model),
            budget=self.budget,
            base_steps=base_steps,
            count=search_k,
            retention_mechanism=self.retention_mechanism,
            match_budget_steps=True,
            seed=active_seeds[0] + cycle_index * 197,
        )
        for prop in proposals:
            self.knowledge.record_architecture(prop.arch_spec.to_dict())
            for md in prop.math_discoveries:
                self.knowledge.record_math_discovery(md)

        train_tasks = self.curriculum.build_split_panel([target_domain], split="train", per_domain=train_per_domain, complexity=1)
        replay_tasks = self.curriculum.build_split_panel(retention_domains, split="train", per_domain=train_per_domain, complexity=1)
        self.verification.assert_train_tasks_uncontaminated(train_tasks + replay_tasks)

        # Step 7 & 8: Run STRONG controls under STRICTLY MATCHED budgets (same retention mechanism, steps, tokens, seeds, and K=2 for Fixed/Random!)
        conv_bundle = self._train_and_eval_arm(
            parent_model=parent_model,
            module=None,
            arm_id=f"ctrl_conv_c{cycle_index}",
            arm_name="strong_conventional_control",
            train_tasks=train_tasks,
            replay_tasks=replay_tasks,
            exploratory_panel=exploratory_panel,
            confirmation_panel=confirmation_panel,
            retention_panel=retention_panel,
            base_ret_acc=base_ret_acc,
            seeds=active_seeds,
            lr=4.5e-3,
            steps=base_steps,
            retention_mechanism=self.retention_mechanism,
            check_repro=True,
        )

        first_mod = self.arch_inventor.compile(proposals[0].arch_spec)
        matched_rank = max(4, int(round(first_mod.parameter_count() / max(2 * int(parent_model.d_model), 1))))
        matched_bundle = self._train_and_eval_arm(
            parent_model=parent_model,
            module=MatchedResidualControl(d_model=int(parent_model.d_model), rank=matched_rank),
            arm_id=f"ctrl_match_c{cycle_index}",
            arm_name="parameter_matched_residual_control",
            train_tasks=train_tasks,
            replay_tasks=replay_tasks,
            exploratory_panel=exploratory_panel,
            confirmation_panel=confirmation_panel,
            retention_panel=retention_panel,
            base_ret_acc=base_ret_acc,
            seeds=active_seeds,
            lr=4.5e-3,
            steps=base_steps,
            retention_mechanism=self.retention_mechanism,
            check_repro=True,
        )

        # Matched-budget Fixed Search (K=2 candidates, same base_steps, exploratory-only winner selection!)
        base_arch_eng = ArchitectureInventionEngine(seed=active_seeds[0])
        fixed_candidates: List[Dict[str, Any]] = []
        for k_idx in range(search_k):
            fp = FixedSearchControl().propose(d_model=int(parent_model.d_model), seed=active_seeds[0] + k_idx)
            fixed_lr = 4.0e-3 if k_idx == 0 else 5.0e-3
            fixed_candidates.append(
                self._train_and_eval_arm(
                    parent_model=parent_model,
                    module=base_arch_eng.compile_module(fp.graph_spec),
                    arm_id=f"ctrl_fixed_c{cycle_index}_k{k_idx}",
                    arm_name=f"fixed_search_control_k{k_idx}",
                    train_tasks=train_tasks,
                    replay_tasks=replay_tasks,
                    exploratory_panel=exploratory_panel,
                    confirmation_panel=confirmation_panel,
                    retention_panel=retention_panel,
                    base_ret_acc=base_ret_acc,
                    seeds=active_seeds,
                    lr=fixed_lr,
                    steps=base_steps,
                    retention_mechanism=self.retention_mechanism,
                    check_repro=True,
                )
            )
        fixed_winner = max(fixed_candidates, key=lambda b: (b["exploratory_mean_accuracy"], b["candidate_id"]))

        # Matched-budget Random Search (K=2 candidates, same base_steps, exploratory-only winner selection!)
        random_candidates: List[Dict[str, Any]] = []
        for k_idx in range(search_k):
            rp = RandomSearchControl(base_arch_eng).propose(
                d_model=int(parent_model.d_model), seed=active_seeds[0] + cycle_index * 53 + k_idx * 97
            )
            random_candidates.append(
                self._train_and_eval_arm(
                    parent_model=parent_model,
                    module=base_arch_eng.compile_module(rp.graph_spec),
                    arm_id=f"ctrl_rand_c{cycle_index}_k{k_idx}",
                    arm_name=f"random_search_control_k{k_idx}",
                    train_tasks=train_tasks,
                    replay_tasks=replay_tasks,
                    exploratory_panel=exploratory_panel,
                    confirmation_panel=confirmation_panel,
                    retention_panel=retention_panel,
                    base_ret_acc=base_ret_acc,
                    seeds=active_seeds,
                    lr=rp.lr,
                    steps=base_steps,
                    retention_mechanism=self.retention_mechanism,
                    check_repro=True,
                )
            )
        random_winner = max(random_candidates, key=lambda b: (b["exploratory_mean_accuracy"], b["candidate_id"]))

        def _conf_mean(b: Dict[str, Any]) -> float:
            reps = b["confirmation_reports_by_seed"]
            return round(
                sum(r.dimensions["generated_answer_accuracy"]["accuracy"] for r in reps.values()) / len(reps), 5
            ) if reps else 0.0

        def _ret_mean(b: Dict[str, Any]) -> float:
            reps = b["confirmation_reports_by_seed"]
            return round(
                sum(r.dimensions["catastrophic_forgetting"]["retention_accuracy"] for r in reps.values()) / len(reps), 5
            ) if reps else 0.0

        # Preserve ChatGPT d8e69054 guard: fail closed on incomplete or invalid control evidence!
        for control in [conv_bundle, matched_bundle] + fixed_candidates + random_candidates:
            require(
                set(control["confirmation_reports_by_seed"]) == set(active_seeds),
                f"Incomplete control evidence: {control['candidate_name']}",
            )
            require(not control["pre_rejection_reasons"], f"Invalid control evidence: {control['candidate_name']}")
            require(control["reproducibility_verified"], f"Control failed reproducibility: {control['candidate_name']}")

        strong_controls = {
            "strong_conventional_control": _conf_mean(conv_bundle),
            "parameter_matched_residual_control": _conf_mean(matched_bundle),
            "fixed_search_control": _conf_mean(fixed_winner),
            "random_search_control": _conf_mean(random_winner),
        }
        strong_control_reports = {
            "strong_conventional_control": conv_bundle["confirmation_reports_by_seed"],
            "parameter_matched_residual_control": matched_bundle["confirmation_reports_by_seed"],
            "fixed_search_control": fixed_winner["confirmation_reports_by_seed"],
            "random_search_control": random_winner["confirmation_reports_by_seed"],
        }

        # Execute Adaptive K=2 proposals through durable fenced queue
        candidate_bundles: List[Dict[str, Any]] = []
        prop_by_id: Dict[str, Phase3Proposal] = {}
        cfg_by_id: Dict[str, Dict[str, Any]] = {}

        for prop in proposals:
            cfg_meta = {
                "parent_digest": parent_digest,
                "arch_digest": prop.arch_spec.digest(),
                "lr": prop.lr,
                "retention_mechanism": prop.retention_mechanism,
                "steps": prop.allocated_steps,
                "seeds": list(active_seeds),
            }
            fp = self.knowledge.config_fingerprint(cfg_meta)
            allowed, _reason = self.knowledge.check_repeat_experiment_allowed(fp)
            if not allowed:
                continue

            self.queue.enqueue(
                job_id=f"c{cycle_index}_{prop.proposal_id}",
                track="neural_discovery",
                config_fingerprint=fp,
            )
            leased = self.queue.acquire_next_lease(worker_id=f"cpu-neural-c{cycle_index}")
            if leased is None:
                continue

            mod = self.arch_inventor.compile(prop.arch_spec)
            bundle = self._train_and_eval_arm(
                parent_model=parent_model,
                module=mod,
                arm_id=prop.proposal_id,
                arm_name=prop.arch_spec.name,
                train_tasks=train_tasks,
                replay_tasks=replay_tasks,
                exploratory_panel=exploratory_panel,
                confirmation_panel=confirmation_panel,
                retention_panel=retention_panel,
                base_ret_acc=base_ret_acc,
                seeds=active_seeds,
                lr=prop.lr,
                steps=prop.allocated_steps,
                retention_mechanism=prop.retention_mechanism,
                check_repro=True,
            )
            self.queue.mark_completed(
                leased.job_id,
                lease_token=leased.lease_token,
                worker_id=leased.lease_holder,
                fence_epoch=leased.fence_epoch,
            )
            candidate_bundles.append(bundle)
            prop_by_id[prop.proposal_id] = prop
            cfg_by_id[prop.proposal_id] = cfg_meta

        if include_destabilized_negative_control:
            neg_cfg = {"destabilized_negative_control": True, "cycle": cycle_index, "parent": parent_digest}
            neg_bundle = self._train_and_eval_arm(
                parent_model=parent_model,
                module=None,
                arm_id=f"neg_destab_c{cycle_index}",
                arm_name="unsuccessful_destabilized_control",
                train_tasks=train_tasks,
                replay_tasks=replay_tasks,
                exploratory_panel=exploratory_panel,
                confirmation_panel=confirmation_panel,
                retention_panel=retention_panel,
                base_ret_acc=base_ret_acc,
                seeds=active_seeds,
                lr=0.85,
                steps=base_steps,
                retention_mechanism="full_finetune_replay",
                use_legacy_destabilized=True,
                check_repro=True,
            )
            candidate_bundles.append(neg_bundle)
            cfg_by_id[neg_bundle["candidate_id"]] = neg_cfg

        # Step 9, 10, 11: Independent SealedVerificationAuthority on FRESH one-time confirmation panel
        verdicts: List[ConfirmationVerdict] = self.verification.qualify_on_fresh_confirmation_panel(
            exploratory_panel=exploratory_panel,
            confirmation_panel=confirmation_panel,
            baseline_confirmation_report=base_conf_rep,
            strong_control_confirmation_scores=strong_controls,
            candidate_bundles=candidate_bundles,
            strong_control_reports_by_name=strong_control_reports,
        )

        # Step 12 & 13: Update ScientificKnowledgeBase, adapt StrategyEngine with MEASURED IG, register review entries
        strategy_updates: List[Dict[str, Any]] = []
        registered_entries: List[Dict[str, Any]] = []
        rejected_candidates: List[str] = []
        bundle_map = {b["candidate_id"]: b for b in candidate_bundles}

        for v in verdicts:
            b = bundle_map[v.candidate_id]
            self.knowledge.record_experiment_outcome(
                config=cfg_by_id[v.candidate_id],
                outcome={
                    **v.to_dict(),
                    "hypothesis_id": selected_hyp.hypothesis_id,
                    "target_domain": target_domain,
                    "mechanism_family": selected_hyp.mechanism_family,
                },
            )
            if v.candidate_id in prop_by_id and self.mode in (OperatingMode.ADAPTIVE, OperatingMode.AUTONOMOUS):
                upd = self.strategy.update_from_verification(
                    proposal=prop_by_id[v.candidate_id],
                    target_domain=target_domain,
                    prior_probability=selected_hyp.prior_probability,
                    excess_over_strong_control=v.excess_over_strong_control,
                    retention_delta=v.retention_delta,
                    wall_seconds=v.wall_seconds,
                    qualified=v.qualified_for_review,
                )
                strategy_updates.append(upd)

            cand_digest = (
                next(iter(b["final_state_digests"].values()))
                if b.get("final_state_digests")
                else parent_digest
            )
            entry = ReviewCandidateEntry(
                candidate_id=v.candidate_id,
                candidate_name=v.candidate_name,
                parent_state_digest=parent_digest,
                candidate_state_digest=cand_digest,
                hypothesis_id=selected_hyp.hypothesis_id,
                status=CandidateStatus.REVIEW_READY.value if v.qualified_for_review else CandidateStatus.REJECTED.value,
                auto_promoted=False,
                requires_independent_review=True,
                heldout_accuracy=v.confirmation_mean_accuracy,
                baseline_accuracy=v.baseline_confirmation_accuracy,
                accuracy_gain=v.gain_vs_baseline,
                retention_accuracy=v.retention_mean_accuracy,
                retention_delta=v.retention_delta,
                mcnemar_p=v.mcnemar_raw_p_vs_baseline,
                holm_adjusted_p=v.holm_adjusted_p_vs_baseline,
                training_wall_seconds=v.wall_seconds,
                tokens_processed=v.tokens_processed,
                peak_rss_bytes=v.peak_rss_bytes,
            )
            self.candidate_registry.register(entry)
            if v.qualified_for_review:
                registered_entries.append(entry.to_dict())
            else:
                rejected_candidates.append(v.candidate_name)

        # Step 14: Theory revision if all invented candidates falsified; else synthesize next objective
        invented_verdicts = [v for v in verdicts if v.candidate_id in prop_by_id]
        if invented_verdicts and not any(v.qualified_for_review for v in invented_verdicts):
            all_reasons = [r for v in invented_verdicts for r in v.rejection_reasons]
            next_hyp = self.reasoner.revise_theory_after_failure(
                failed_hypothesis=selected_hyp,
                failure_reasons=all_reasons[:4],
                knowledge=self.knowledge,
            )
        else:
            _, next_hyps = self.reasoner.synthesize_hypotheses(
                eval_report=base_conf_rep.to_dict(),
                diagnostic_profile=diag_profile,
                knowledge=self.knowledge,
                max_hypotheses=2,
            )
            next_hyp = next_hyps[0]
        self.knowledge.record_hypothesis(next_hyp.to_dict())
        self.knowledge.add_unresolved_question(
            f"Can '{next_hyp.mechanism_family}' beat matched strong controls ({strong_controls}) with retention >= {base_ret_acc - 0.02:.2f}?",
            domain=next_hyp.target_domain,
            priority=next_hyp.expected_information_gain_bits,
        )

        # Preserve ChatGPT 7d995098 guard: select Adaptive winner using EXPLORATORY accuracy ONLY!
        eligible = [v for v in invented_verdicts if not bundle_map[v.candidate_id]["pre_rejection_reasons"]]
        selected = max(
            eligible,
            key=lambda v: (bundle_map[v.candidate_id]["exploratory_mean_accuracy"], v.candidate_id),
            default=None,
        )
        adaptive_mean = round(sum(v.confirmation_mean_accuracy for v in invented_verdicts) / len(invented_verdicts), 5) if invented_verdicts else 0.0
        adaptive_best = round(selected.confirmation_mean_accuracy, 5) if selected else 0.0
        adaptive_best_ret = round(selected.retention_mean_accuracy, 5) if selected else 0.0

        adaptive_total_steps = sum(bundle_map[v.candidate_id]["steps_per_seed"] * len(active_seeds) for v in invented_verdicts)
        fixed_total_steps = sum(b["steps_per_seed"] * len(active_seeds) for b in fixed_candidates)
        random_total_steps = sum(b["steps_per_seed"] * len(active_seeds) for b in random_candidates)
        adaptive_total_tokens = sum(bundle_map[v.candidate_id]["tokens_processed"] for v in invented_verdicts)
        fixed_total_tokens = sum(b["tokens_processed"] for b in fixed_candidates)
        random_total_tokens = sum(b["tokens_processed"] for b in random_candidates)

        budget_matched = (
            len(invented_verdicts) == len(fixed_candidates) == len(random_candidates) == search_k
            and adaptive_total_steps == fixed_total_steps == random_total_steps
            and adaptive_total_tokens == fixed_total_tokens == random_total_tokens
        )
        # Strict superiority gate: matched budget + beats ALL controls + statistically significant vs strong control + preserves retention!
        superiority_allowed = bool(
            budget_matched
            and selected is not None
            and selected.qualified_for_review
            and selected.excess_over_strong_control >= self.verification.policy.min_excess_over_strong_control
            and selected.holm_adjusted_p_vs_strong_control <= self.verification.policy.max_holm_alpha
        )

        strategy_comparison = {
            "fresh_confirmation_panel_digest": confirmation_panel.sealed_digest,
            "retention_mechanism_used_across_all_arms": self.retention_mechanism,
            "baseline_untrained_target": round(float(base_conf_rep.dimensions["generated_answer_accuracy"]["accuracy"]), 5),
            "baseline_retention": round(base_ret_acc, 5),
            "strong_conventional_control": {"confirmation_accuracy": strong_controls["strong_conventional_control"], "retention_accuracy": _ret_mean(conv_bundle)},
            "parameter_matched_residual_control": {"confirmation_accuracy": strong_controls["parameter_matched_residual_control"], "retention_accuracy": _ret_mean(matched_bundle)},
            "fixed_search_control": {
                "candidates_evaluated": len(fixed_candidates),
                "total_steps": fixed_total_steps,
                "total_tokens": fixed_total_tokens,
                "selected_candidate_id": fixed_winner["candidate_id"],
                "confirmation_accuracy": strong_controls["fixed_search_control"],
                "retention_accuracy": _ret_mean(fixed_winner),
            },
            "random_search_control": {
                "candidates_evaluated": len(random_candidates),
                "total_steps": random_total_steps,
                "total_tokens": random_total_tokens,
                "selected_candidate_id": random_winner["candidate_id"],
                "confirmation_accuracy": strong_controls["random_search_control"],
                "retention_accuracy": _ret_mean(random_winner),
            },
            "adaptive_search_budget": {
                "candidates_evaluated": len(invented_verdicts),
                "total_steps": adaptive_total_steps,
                "total_tokens": adaptive_total_tokens,
            },
            "adaptive_selection_basis": "exploratory_accuracy_only",
            "search_budget_matched": budget_matched,
            "strategy_superiority_claim_allowed": superiority_allowed,
            "adaptive_selected_candidate_id": selected.candidate_id if selected else None,
            "adaptive_vri_mean_accuracy": adaptive_mean,
            "adaptive_vri_best_accuracy": adaptive_best,
            "adaptive_vri_best_retention": adaptive_best_ret,
            "adaptive_beats_fixed_control": adaptive_best > strong_controls["fixed_search_control"],
            "adaptive_beats_random_control": adaptive_best > strong_controls["random_search_control"],
            "adaptive_beats_conventional_control": adaptive_best > strong_controls["strong_conventional_control"],
        }

        require(model_state_digest(parent_model) == parent_digest, "Immutable parent mutated")
        receipt = {
            "schema": SCIENTIST_SCHEMA_VERSION,
            "cycle_index": cycle_index,
            "operating_mode": self.mode.value,
            "retention_mechanism": self.retention_mechanism,
            "acceptance_policy_digest": self.verification.policy.digest(),
            "exploratory_panel_digest": exploratory_panel.sealed_digest,
            "fresh_confirmation_panel_digest": confirmation_panel.sealed_digest,
            "parent_state_digest": parent_digest,
            "parent_immutable_verified": True,
            "anomalies_detected": [a.to_dict() for a in anomalies],
            "competing_hypotheses": [h.to_dict() for h in hypotheses],
            "selected_hypothesis": selected_hyp.to_dict(),
            "long_term_agenda": agenda,
            "invented_proposals": [p.to_dict() for p in proposals],
            "compute_engineering_receipts": compute_receipts,
            "strategy_comparison": strategy_comparison,
            "confirmation_verdicts": [v.to_dict() for v in verdicts],
            "strategy_updates": strategy_updates,
            "registered_for_review": registered_entries,
            "rejected_candidates": rejected_candidates,
            "subsequent_hypothesis": next_hyp.to_dict(),
            "queue_summary": self.queue.summary(),
            "knowledge_summary": self.knowledge.synthesize_evidence_summary(),
            "cycle_wall_seconds": round(time.perf_counter() - t0, 4),
            "auto_promoted": False,
            "external_llm_api_used": False,
            "frontier_creativity_claimed": False,
        }
        self.completed_cycles = cycle_index
        self.cycle_receipts.append(receipt)
        return receipt

    def save_checkpoint(self, *, parent_state_digest: str) -> Tuple[Path, str]:
        payload = {
            "schema": SCIENTIST_SCHEMA_VERSION,
            "mode": self.mode.value,
            "retention_mechanism": self.retention_mechanism,
            "completed_cycles": self.completed_cycles,
            "parent_state_digest": parent_state_digest,
            "policy_digest": self.verification.policy.digest(),
            "knowledge_state": self.knowledge.to_dict(),
            "strategy_state": self.strategy.snapshot_state(),
            "cycle_receipts": list(self.cycle_receipts),
        }
        sha = stable_digest(payload)
        payload["checkpoint_sha256"] = sha
        dest = self.work_dir / f"scientist_cycle_{self.completed_cycles:03d}.ckpt.json"
        raw = json.dumps(payload, indent=2, sort_keys=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.work_dir, prefix=".sci-ckpt-", delete=False) as tf:
            tf.write(raw)
            tf.flush()
            os.fsync(tf.fileno())
            tmp = Path(tf.name)
        os.replace(tmp, dest)
        self._session_checkpoints[self.completed_cycles] = (dest, sha)
        return dest, sha

    def restore_checkpoint(self, path: Path, expected_sha256: str) -> Dict[str, Any]:
        src = Path(path)
        require(src.is_file() and not src.is_symlink(), f"Invalid checkpoint: {src}")
        data = json.loads(src.read_text(encoding="utf-8"))
        require(data.get("schema") == SCIENTIST_SCHEMA_VERSION, "Checkpoint schema mismatch")
        recorded = str(data.get("checkpoint_sha256", ""))
        body = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
        actual = stable_digest(body)
        require(actual == recorded == expected_sha256, "Checkpoint SHA-256 verification failed")
        require(data.get("policy_digest") == self.verification.policy.digest(), "Acceptance policy digest mismatch")

        self.mode = OperatingMode(str(data["mode"]))
        self.retention_mechanism = str(data.get("retention_mechanism", self.retention_mechanism))
        self.completed_cycles = int(data["completed_cycles"])
        self.cycle_receipts = list(data["cycle_receipts"])
        self.knowledge.load_from_dict(data["knowledge_state"])
        self.strategy.restore_state(data["strategy_state"])
        return data

    def export_work_integration_envelope(
        self,
        *,
        scheduler_state: Dict[str, Any],
        checkpoint_refs: Sequence[Dict[str, Any]],
    ) -> WorkIntegrationEnvelope:
        progs = build_four_research_programmes()
        last = self.cycle_receipts[-1] if self.cycle_receipts else {}
        eid = f"work-env-{stable_digest([self.completed_cycles, self.knowledge.digest(), self.verification.policy.digest()])[:12]}"
        return WorkIntegrationEnvelope(
            contract_version=WORK_INTEGRATION_CONTRACT_VERSION,
            envelope_id=eid,
            source_branch="research/vincent-autonomous-scientist",
            research_objectives=[p.to_dict() for p in progs.values()],
            scientific_hypotheses=list(self.knowledge.hypotheses.values()),
            architecture_and_algorithm_specs=list(self.knowledge.architectures.values()) + list(self.knowledge.algorithms.values()),
            candidate_compilation_receipts=list(last.get("compute_engineering_receipts", [])),
            experiment_submissions=[v.to_dict() for v in self.queue.items.values()],
            resource_budget=self.budget.to_dict(),
            execution_receipts=list(self.cycle_receipts),
            independent_verification={
                "policy": self.verification.policy.to_dict(),
                "policy_digest": self.verification.policy.digest(),
                "fresh_panels_consumed": len(self.verification._consumed_confirmation_panels),
            },
            research_memory_snapshot=self.knowledge.synthesize_evidence_summary(),
            checkpoint_references=list(checkpoint_refs),
            candidate_qualification=[e.to_dict() for e in self.candidate_registry.entries],
            scheduler_state=dict(scheduler_state),
            human_approval_requirements={
                "canonical_model_promotion": "explicit_owner_approval_required",
                "indefinite_scheduling": "blocked_pending_actual_617m_qualification_and_owner_approval",
                "private_checkpoint_execution": "chatgpt_work_primary_coordinator_and_durable_journal_required",
            },
        )


class ContinuousResearchScheduler:
    """Section 10: Persistent, lease-protected, budget-enforcing scheduler-compatible controller."""

    def __init__(
        self,
        *,
        state_path: Path,
        budget: Phase3Budget,
        indefinite_approved_by_owner: bool = False,
        actual_model_qualified: bool = False,
    ) -> None:
        self.state_path = Path(state_path)
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.budget = budget
        self.indefinite_approved_by_owner = bool(indefinite_approved_by_owner)
        self.actual_model_qualified = bool(actual_model_qualified)
        self.state: Dict[str, Any] = {
            "schema": SCIENTIST_SCHEMA_VERSION,
            "ticks_completed": 0,
            "total_wall_seconds": 0.0,
            "active_lease": None,
            "indefinite_scheduling_active": False,
            "progress_reports": [],
            "human_approval_gates": {
                "indefinite_scheduling_cleared": False,
                "canonical_promotion_cleared": False,
            },
        }
        if self.state_path.is_file():
            self.state = json.loads(self.state_path.read_text(encoding="utf-8"))

    def _persist(self) -> None:
        raw = json.dumps(self.state, indent=2, sort_keys=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.state_path.parent, prefix=".sched-", delete=False) as tf:
            tf.write(raw)
            tf.flush()
            os.fsync(tf.fileno())
            tmp = Path(tf.name)
        os.replace(tmp, self.state_path)

    def admit_tick(self, *, requested_cycles: int = 1, indefinite: bool = False) -> Dict[str, Any]:
        if indefinite and not (self.indefinite_approved_by_owner and self.actual_model_qualified):
            raise PermissionError(
                "Indefinite scheduling refused: requires integrated actual-model qualification AND explicit owner approval."
            )
        require(self.budget.allow_indefinite_scheduling is False, "Budget prohibits indefinite scheduling")
        require(requested_cycles >= 1, "requested_cycles must be >= 1")
        if self.state["ticks_completed"] + requested_cycles > self.budget.max_cycles_per_session:
            raise ValueError("Scheduler session cycle budget exceeded")
        if self.state["total_wall_seconds"] >= self.budget.max_wall_seconds:
            raise ValueError("Scheduler wall-time budget exhausted")
        if self.state["active_lease"] is not None:
            if float(self.state["active_lease"].get("expires_at", 0.0)) > time.time():
                raise RuntimeError("Concurrent scheduler lease already held")
        return {"admitted": True, "indefinite_scheduling_active": False}

    def run_bounded_tick(
        self,
        *,
        worker_id: str,
        fn: Callable[[], Dict[str, Any]],
        indefinite: bool = False,
    ) -> Dict[str, Any]:
        self.admit_tick(requested_cycles=1, indefinite=indefinite)
        t0 = time.perf_counter()
        self.state["active_lease"] = {
            "worker_id": worker_id,
            "acquired_at": t0,
            "expires_at": time.time() + self.budget.lease_timeout_seconds,
        }
        self._persist()
        try:
            result = fn()
            elapsed = round(time.perf_counter() - t0, 4)
            self.state["ticks_completed"] += 1
            self.state["total_wall_seconds"] = round(self.state["total_wall_seconds"] + elapsed, 4)
            self.state["progress_reports"].append(
                {
                    "tick": self.state["ticks_completed"],
                    "worker_id": worker_id,
                    "wall_seconds": elapsed,
                    "cycle_index": result.get("cycle_index"),
                    "qualified_count": len(result.get("registered_for_review", [])),
                    "rejected_count": len(result.get("rejected_candidates", [])),
                }
            )
            return result
        finally:
            self.state["active_lease"] = None
            self._persist()

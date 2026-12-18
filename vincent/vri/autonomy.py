"""Progressive Autonomy Controller, Interruption/Continuation, Rollback & Scheduler Entry.

Implements VRI's three progressive operating modes:
  1. `assisted`: human-defined target objective / constraints
  2. `autonomous`: independently generated competing hypotheses and invented experiments
  3. `adaptive`: meta-research strategy improves across cycles from accumulated evidence

Supports exact interruption, atomic SHA-256 session checkpointing, exact continuation,
rollback, independent auditing, and a bounded scheduler-compatible entry point that
strictly refuses indefinite scheduling prior to independent validation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

from vincent.factory import CurriculumEngine, SealedEvaluationPanel, VincentFactoryLM

from .contracts import OperatingMode, VRI_SCHEMA_VERSION, VRIBudget, model_state_digest, require, stable_digest
from .memory import ResearchMemory
from .vif_bridge import IntegratedCycleReceipt, IntegratedVRIPipeline, VIFLaboratoryBridge


@dataclass
class VRISessionCheckpoint:
    """Atomic, SHA-256-verified VRI multi-cycle session state for exact continuation."""

    schema: str
    session_id: str
    operating_mode: str
    completed_cycles: int
    target_cycles: int
    parent_state_digest: str
    memory_state: Dict[str, Any]
    meta_research_state: Dict[str, Any]
    cycle_receipts: List[Dict[str, Any]]
    checkpoint_sha256: str = ""
    used_development_semantics: List[str] = field(default_factory=list)
    session_binding: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class VRIAutonomyController:
    """Manages multi-cycle VRI operation with interruption, continuation, rollback & audit."""

    def __init__(
        self,
        *,
        pipeline: IntegratedVRIPipeline,
        session_dir: Path,
        mode: OperatingMode = OperatingMode.ADAPTIVE,
        session_id: Optional[str] = None,
    ) -> None:
        self.pipeline = pipeline
        self.session_dir = Path(session_dir)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.mode = mode
        self.session_id = session_id or f"vri-sess-{stable_digest([mode.value, str(self.session_dir)])[:10]}"
        self.completed_cycles: int = 0
        self.used_development_semantics: set[str] = set()
        self.session_binding = ""
        self.cycle_receipts: List[Dict[str, Any]] = []
        self._rollback_checkpoints: Dict[str, Tuple[Path, str]] = {}

    def _checkpoint_path(self, cycle_num: int) -> Path:
        return self.session_dir / f"{self.session_id}_cycle_{cycle_num:03d}.ckpt.json"

    def save_session_checkpoint(
        self,
        *,
        parent_state_digest: str,
        target_cycles: int,
    ) -> Tuple[Path, str]:
        """Atomically persist complete VRI session state (memory + meta-research + receipts)."""
        payload: Dict[str, Any] = {
            "schema": VRI_SCHEMA_VERSION,
            "session_id": self.session_id,
            "operating_mode": self.mode.value,
            "completed_cycles": self.completed_cycles,
            "target_cycles": int(target_cycles),
            "parent_state_digest": parent_state_digest,
            "memory_state": self.pipeline.memory.to_dict(),
            "meta_research_state": self.pipeline.meta_research.snapshot_state(),
            "cycle_receipts": list(self.cycle_receipts),
            "used_development_semantics": sorted(self.used_development_semantics),
            "session_binding": self.session_binding,
        }
        sha = stable_digest(payload)
        payload["checkpoint_sha256"] = sha
        dest = self._checkpoint_path(self.completed_cycles)

        raw = json.dumps(payload, indent=2, sort_keys=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=self.session_dir, prefix=".vri-ckpt-", delete=False
        ) as tf:
            tf.write(raw)
            tf.flush()
            os.fsync(tf.fileno())
            tmp = Path(tf.name)
        try:
            os.link(tmp, dest)  # immutable cycle checkpoint
        finally:
            tmp.unlink(missing_ok=True)
        self._rollback_checkpoints[f"cycle_{self.completed_cycles}"] = (dest, sha)
        return dest, sha

    def restore_session_checkpoint(self, path: Path, expected_sha256: str) -> VRISessionCheckpoint:
        """Verify SHA-256 integrity and restore exact VRI session state."""
        src = Path(path)
        require(src.is_file() and not src.is_symlink(), f"Invalid checkpoint path: {src}")
        data = json.loads(src.read_text(encoding="utf-8"))
        require(data.get("schema") == VRI_SCHEMA_VERSION, "Session checkpoint schema mismatch")
        recorded_sha = str(data.get("checkpoint_sha256", ""))
        body = {k: v for k, v in data.items() if k != "checkpoint_sha256"}
        actual_sha = stable_digest(body)
        require(actual_sha == recorded_sha == expected_sha256, "Session checkpoint SHA-256 verification failed")

        self.session_id = str(data["session_id"])
        self.mode = OperatingMode(str(data["operating_mode"]))
        self.completed_cycles = int(data["completed_cycles"])
        self.cycle_receipts = list(data["cycle_receipts"])
        self.used_development_semantics = set(data.get("used_development_semantics", []))
        self.session_binding = str(data.get("session_binding", ""))
        self.pipeline.memory.load_from_dict(data["memory_state"])
        self.pipeline.meta_research.restore_state(data["meta_research_state"])
        return VRISessionCheckpoint(**data)

    def rollback_to_cycle(self, cycle_num: int) -> Dict[str, Any]:
        """Roll back research memory and meta-research state to an earlier verified cycle."""
        key = f"cycle_{cycle_num}"
        require(key in self._rollback_checkpoints, f"No saved rollback checkpoint for {key}")
        path, sha = self._rollback_checkpoints[key]
        restored = self.restore_session_checkpoint(path, sha)
        return {
            "rolled_back_to_cycle": restored.completed_cycles,
            "checkpoint_sha256": sha,
            "memory_digest": self.pipeline.memory.digest(),
        }

    def _fresh_development_panel(self, template: SealedEvaluationPanel, cycle: int) -> SealedEvaluationPanel:
        """Legacy heldout-shaped data are DEVELOPMENT only; no acceptance panel enters VRI."""
        evaluator = self.pipeline.bridge.evaluator
        seed = int(stable_digest([self.session_id, template.sealed_digest, cycle])[:12], 16)
        gen = CurriculumEngine(master_seed=seed)
        tasks = []
        for i, original in enumerate(template.tasks):
            for attempt in range(128):
                task = gen.generate_one(original.domain, split=template.split, index=i*128+attempt,
                    complexity=original.complexity, ood_structure=original.is_ood_structure)
                if task.semantic_id in self.used_development_semantics:
                    continue
                try:
                    evaluator.curriculum.firewall.register(task)
                except ValueError:
                    continue
                self.used_development_semantics.add(task.semantic_id)
                tasks.append(task)
                break
            else:
                raise ValueError("Fresh development panel exhausted; no panel reuse permitted")
        name = f"{template.panel_name}-development-{cycle}"
        panel = SealedEvaluationPanel(panel_name=name, split=template.split, seed=seed,
            tasks=tuple(tasks), sealed_digest=stable_digest([name, template.split, seed, [t.problem_id for t in tasks]]))
        evaluator._sealed_panels[name] = panel
        return panel

    def run_session(
        self,
        *,
        parent_model: VincentFactoryLM,
        domains: Sequence[str],
        retention_domains: Sequence[str],
        heldout_panel: SealedEvaluationPanel,
        retention_panel: SealedEvaluationPanel,
        total_cycles: int = 2,
        stop_after_cycle: Optional[int] = None,
        resume_from: Optional[Tuple[Path, str]] = None,
        human_objective: Optional[Dict[str, Any]] = None,
        seeds: Sequence[int] = (261218, 261235),
        steps_per_arm: int = 36,
        train_per_domain: int = 48,
        include_unsafe_and_destabilized_tests: bool = True,
    ) -> Dict[str, Any]:
        """Run bounded multi-cycle session with exact interruption and continuation support."""
        require(1 <= total_cycles <= self.pipeline.budget.max_cycles_per_session, "total_cycles exceeds budget")
        parent_digest = model_state_digest(parent_model)
        binding = stable_digest([parent_digest, list(domains), list(retention_domains), heldout_panel.sealed_digest,
            retention_panel.sealed_digest, total_cycles, list(seeds), steps_per_arm, train_per_domain,
            human_objective, self.pipeline.budget.digest()])

        resumed_from_cycle = 0
        if resume_from is not None:
            ckpt_path, ckpt_sha = resume_from
            ckpt = self.restore_session_checkpoint(ckpt_path, ckpt_sha)
            require(ckpt.parent_state_digest == parent_digest, "Parent checkpoint digest mismatch on resume")
            resumed_from_cycle = ckpt.completed_cycles
            require(ckpt.session_binding == binding, "Session settings changed: exact continuation refused")
        require(not self.session_binding or self.session_binding == binding, "Session settings changed")
        self.session_binding = binding
        self.used_development_semantics.update(heldout_panel.semantic_ids() | retention_panel.semantic_ids())

        target_end = min(total_cycles, stop_after_cycle) if stop_after_cycle is not None else total_cycles
        last_ckpt_path: Optional[Path] = None
        last_ckpt_sha: Optional[str] = None

        for cycle_idx in range(self.completed_cycles + 1, target_end + 1):
            development = self._fresh_development_panel(heldout_panel, cycle_idx)
            retention = self._fresh_development_panel(retention_panel, cycle_idx)
            receipt, _best_model = self.pipeline.run_15_step_cycle(
                parent_model=parent_model,
                domains=domains,
                retention_domains=retention_domains,
                heldout_panel=development,
                retention_panel=retention,
                cycle_index=cycle_idx,
                operating_mode=self.mode.value,
                human_objective=human_objective,
                seeds=seeds,
                steps_per_arm=steps_per_arm,
                train_per_domain=train_per_domain,
                include_unsafe_and_destabilized_tests=include_unsafe_and_destabilized_tests and cycle_idx == 1,
            )
            self.completed_cycles = cycle_idx
            self.cycle_receipts.append({**receipt.to_dict(), "evaluation_role": "development_only",
                "development_panel_digest": development.sealed_digest, "development_retention_digest": retention.sealed_digest})
            last_ckpt_path, last_ckpt_sha = self.save_session_checkpoint(
                parent_state_digest=parent_digest,
                target_cycles=total_cycles,
            )

        return {
            "schema": VRI_SCHEMA_VERSION,
            "session_id": self.session_id,
            "operating_mode": self.mode.value,
            "resumed_from_cycle": resumed_from_cycle,
            "completed_cycles": self.completed_cycles,
            "target_cycles": total_cycles,
            "interrupted": self.completed_cycles < total_cycles,
            "checkpoint_path": str(last_ckpt_path) if last_ckpt_path else None,
            "checkpoint_sha256": last_ckpt_sha,
            "memory_digest": self.pipeline.memory.digest(),
            "meta_strategy_weights": self.pipeline.meta_research.bandit.strategy_weights(),
            "cycle_receipts": list(self.cycle_receipts),
            "auto_promoted": False,
        }

    def export_independent_audit(self) -> Dict[str, Any]:
        """Generate a full independent audit bundle over session history & memory."""
        return {
            "schema": VRI_SCHEMA_VERSION,
            "session_id": self.session_id,
            "operating_mode": self.mode.value,
            "completed_cycles": self.completed_cycles,
            "memory_audit": self.pipeline.memory.export_audit_bundle(),
            "meta_research_state": self.pipeline.meta_research.snapshot_state(),
            "review_ready_count": len(self.pipeline.bridge.candidate_registry.review_ready()),
            "rejected_count": len(self.pipeline.bridge.candidate_registry.rejected()),
            "auto_promoted": False,
            "external_llm_api_used": False,
        }


class SchedulerEntryPoint:
    """Scheduler-compatible entry point for future unattended bounded VRI execution.

    FAIL-CLOSED GUARD: Refuses indefinite scheduling (`indefinite=True`) until
    independent validation explicitly clears unattended recurring operation.
    """

    def __init__(self, *, indefinite_scheduling_approved: bool = False) -> None:
        self.indefinite_scheduling_approved = bool(indefinite_scheduling_approved)

    def validate_schedule_request(
        self,
        *,
        budget: VRIBudget,
        max_cycles: int,
        indefinite: bool = False,
    ) -> Dict[str, Any]:
        require(not indefinite or self.indefinite_scheduling_approved, "Indefinite scheduling is blocked prior to independent validation")
        require(budget.allow_indefinite_scheduling is False, "VRIBudget forbids indefinite scheduling")
        require(1 <= max_cycles <= budget.max_cycles_per_session, "max_cycles exceeds approved session cap")
        return {
            "admitted": True,
            "bounded_max_cycles": int(max_cycles),
            "indefinite_scheduling_enabled": False,
            "budget_digest": budget.digest(),
        }

    def run_single_bounded_tick(
        self,
        *,
        controller: VRIAutonomyController,
        parent_model: VincentFactoryLM,
        domains: Sequence[str],
        retention_domains: Sequence[str],
        heldout_panel: SealedEvaluationPanel,
        retention_panel: SealedEvaluationPanel,
        seeds: Sequence[int] = (261218,),
        steps_per_arm: int = 24,
        train_per_domain: int = 32,
        indefinite: bool = False,
    ) -> Dict[str, Any]:
        """Execute exactly one bounded autonomous discovery tick suitable for a future cron/scheduler."""
        gate = self.validate_schedule_request(
            budget=controller.pipeline.budget,
            max_cycles=1,
            indefinite=indefinite,
        )
        next_target = controller.completed_cycles + 1
        require(next_target <= controller.pipeline.budget.max_cycles_per_session, "Bounded session exhausted")
        res = controller.run_session(
            parent_model=parent_model,
            domains=domains,
            retention_domains=retention_domains,
            heldout_panel=heldout_panel,
            retention_panel=retention_panel,
            total_cycles=controller.pipeline.budget.max_cycles_per_session,
            stop_after_cycle=next_target,
            seeds=seeds,
            steps_per_arm=steps_per_arm,
            train_per_domain=train_per_domain,
            include_unsafe_and_destabilized_tests=False,
        )
        return {
            "scheduler_gate": gate,
            "tick_result": res,
            "indefinite_scheduling_enabled": False,
            "auto_promoted": False,
        }

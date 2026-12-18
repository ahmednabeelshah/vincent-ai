"""Bounded, Resource-Aware Automated Architecture & Learning Search Engine.

Compares neural architectures, cognitive mechanisms, training objectives,
learning rates, curriculum structures, parameter-freezing policies, and
expansion strategies under strict CPU/RAM/token/storage budgets.

Includes:
- Experiment configuration generation & SHA-256 deduplication
- Pre-execution resource estimation & budget filtering
- Early rejection of diverging/underperforming candidates
- Holm-Bonferroni multiple-comparison control
- Efficiency ranking: gain per CPU second, RAM, tokens, and storage
- Durable JSONL experiment registry
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from .contracts import CandidateStatus, ResourceBudget, require, stable_digest


@dataclass(frozen=True)
class ExperimentCandidateSpec:
    """Machine-readable experiment specification."""

    candidate_id: str
    label: str
    intervention_kind: str  # "baseline" | "cognitive_module" | "residual_expansion" | "width_expansion" | "depth_expansion" | "learning_policy" | "control"
    module_kind: Optional[str] = None
    module_kwargs: Dict[str, Any] = field(default_factory=dict)
    training_mode: str = "full"  # "fast" | "adaptive" | "full"
    lr: float = 3e-3
    steps: int = 80
    batch_size: int = 8
    replay_ratio: float = 0.35
    retention_l2_coef: float = 0.0
    include_trace: bool = False
    seed: int = 261218
    estimated_ram_mib: float = 64.0
    estimated_tokens: int = 8_000
    estimated_disk_mib: float = 2.0

    def config_fingerprint(self) -> str:
        """Canonical config SHA-256 for experiment deduplication (excludes candidate_id/label)."""
        core = {
            "intervention_kind": self.intervention_kind,
            "module_kind": self.module_kind,
            "module_kwargs": self.module_kwargs,
            "training_mode": self.training_mode,
            "lr": self.lr,
            "steps": self.steps,
            "batch_size": self.batch_size,
            "replay_ratio": self.replay_ratio,
            "retention_l2_coef": self.retention_l2_coef,
            "include_trace": self.include_trace,
            "seed": self.seed,
        }
        return stable_digest(core)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def holm_bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down multiple-comparison p-value adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, max(running_max, p * (m - rank)))
        running_max = val
        adjusted[orig_idx] = round(val, 6)
    return adjusted


class ExperimentRegistry:
    """Durable append-only JSONL registry of experiments and candidate statuses."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else None
        self._records: List[Dict[str, Any]] = []
        self._seen_fingerprints: Set[str] = set()
        if self.path and self.path.is_file():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self._records.append(rec)
                    if "config_fingerprint" in rec:
                        self._seen_fingerprints.add(rec["config_fingerprint"])

    def is_duplicate(self, fingerprint: str) -> bool:
        return fingerprint in self._seen_fingerprints

    def record(self, entry: Dict[str, Any]) -> None:
        self._records.append(entry)
        if "config_fingerprint" in entry:
            self._seen_fingerprints.add(entry["config_fingerprint"])
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, sort_keys=True) + "\n")

    def all_records(self) -> List[Dict[str, Any]]:
        return list(self._records)

    def review_ready_candidates(self) -> List[Dict[str, Any]]:
        return [r for r in self._records if r.get("status") == CandidateStatus.REVIEW_READY.value]

    def rejected_candidates(self) -> List[Dict[str, Any]]:
        return [r for r in self._records if r.get("status") == CandidateStatus.REJECTED.value]


class BoundedSearchEngine:
    """Budget-aware candidate generator, deduplicator, executor, and efficiency ranker."""

    def __init__(
        self,
        budget: ResourceBudget,
        registry: Optional[ExperimentRegistry] = None,
    ) -> None:
        self.budget = budget
        self.registry = registry or ExperimentRegistry()

    def generate_candidates(
        self,
        *,
        primary_module: str,
        module_kwargs: Optional[Dict[str, Any]] = None,
        steps: int = 80,
        seed: int = 261218,
    ) -> List[ExperimentCandidateSpec]:
        """Generate a bounded, scientifically controlled candidate slate (no brute force)."""
        candidates = [
            ExperimentCandidateSpec(
                candidate_id="cand-cognitive-primary",
                label=f"Cognitive intervention ({primary_module}) + replay",
                intervention_kind="cognitive_module",
                module_kind=primary_module,
                module_kwargs=dict(module_kwargs or {}),
                training_mode="full",
                lr=4e-3,
                steps=min(steps, self.budget.max_steps_per_candidate),
                batch_size=8,
                replay_ratio=0.35,
                seed=seed,
            ),
            ExperimentCandidateSpec(
                candidate_id="cand-matched-control",
                label="Matched-parameter residual control + replay",
                intervention_kind="control",
                module_kind="matched_residual_control",
                module_kwargs={"rank": 16},
                training_mode="full",
                lr=4e-3,
                steps=min(steps, self.budget.max_steps_per_candidate),
                batch_size=8,
                replay_ratio=0.35,
                seed=seed,
            ),
            ExperimentCandidateSpec(
                candidate_id="cand-adaptive-scope",
                label=f"Adaptive selective-scope ({primary_module}) + replay",
                intervention_kind="cognitive_module",
                module_kind=primary_module,
                module_kwargs=dict(module_kwargs or {}),
                training_mode="adaptive",
                lr=5e-3,
                steps=min(steps, self.budget.max_steps_per_candidate),
                batch_size=8,
                replay_ratio=0.35,
                seed=seed,
            ),
        ]
        return candidates[: self.budget.max_candidates]

    def filter_and_deduplicate(
        self,
        candidates: Sequence[ExperimentCandidateSpec],
    ) -> Tuple[List[ExperimentCandidateSpec], List[Dict[str, Any]]]:
        """Reject over-budget and duplicate experiments before spending CPU time."""
        admitted: List[ExperimentCandidateSpec] = []
        skipped: List[Dict[str, Any]] = []
        seen_local: Set[str] = set()

        for cand in candidates:
            fp = cand.config_fingerprint()
            if fp in seen_local or self.registry.is_duplicate(fp):
                skipped.append({"candidate_id": cand.candidate_id, "reason": "duplicate_experiment", "fingerprint": fp})
                continue
            if cand.estimated_ram_mib > self.budget.max_ram_mib:
                skipped.append({"candidate_id": cand.candidate_id, "reason": "ram_budget_exceeded"})
                continue
            if cand.estimated_tokens > self.budget.max_training_tokens:
                skipped.append({"candidate_id": cand.candidate_id, "reason": "token_budget_exceeded"})
                continue
            if cand.estimated_disk_mib > self.budget.max_disk_mib:
                skipped.append({"candidate_id": cand.candidate_id, "reason": "disk_budget_exceeded"})
                continue
            if len(admitted) >= self.budget.max_candidates:
                skipped.append({"candidate_id": cand.candidate_id, "reason": "max_candidates_cap"})
                continue
            seen_local.add(fp)
            admitted.append(cand)
        return admitted, skipped

    @staticmethod
    def compute_efficiency_score(
        *,
        accuracy_gain: float,
        wall_seconds: float,
        peak_rss_mib: float,
        tokens_seen: int,
        disk_mib: float = 1.0,
    ) -> Dict[str, float]:
        """Compute intelligence gain per unit of CPU time, RAM, tokens, and storage."""
        cpu_s = max(wall_seconds, 1e-3)
        ram_gib = max(peak_rss_mib / 1024.0, 0.05)
        k_tokens = max(tokens_seen / 1000.0, 0.01)
        storage = max(disk_mib, 0.1)
        return {
            "gain_per_cpu_second": round(accuracy_gain / cpu_s, 6),
            "gain_per_1k_tokens": round(accuracy_gain / k_tokens, 6),
            "gain_per_ram_gib": round(accuracy_gain / ram_gib, 6),
            "gain_per_disk_mib": round(accuracy_gain / storage, 6),
            "composite_efficiency_index": round(accuracy_gain / (cpu_s * ram_gib * (1.0 + 0.1 * k_tokens)), 6),
        }

    def run_search(
        self,
        candidates: Sequence[ExperimentCandidateSpec],
        evaluate_candidate_fn: Callable[[ExperimentCandidateSpec], Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Execute admitted candidates, apply Holm-Bonferroni correction, and log to registry."""
        admitted, skipped = self.filter_and_deduplicate(candidates)
        outcomes: List[Dict[str, Any]] = []
        raw_pvals: List[float] = []

        for cand in admitted:
            res = evaluate_candidate_fn(cand)
            res["config_fingerprint"] = cand.config_fingerprint()
            res["spec"] = cand.to_dict()
            p_val = float(res.get("paired_comparison", {}).get("mcnemar_exact_p", 1.0))
            raw_pvals.append(p_val)
            outcomes.append(res)

        adj_pvals = holm_bonferroni_adjust(raw_pvals)
        for res, adj_p in zip(outcomes, adj_pvals):
            res["holm_bonferroni_p"] = adj_p
            self.registry.record(res)

        qualifying = [r for r in outcomes if r.get("status") == CandidateStatus.REVIEW_READY.value]
        qualifying.sort(
            key=lambda r: (
                -float(r.get("paired_comparison", {}).get("accuracy_delta", 0.0)),
                -float(r.get("efficiency", {}).get("composite_efficiency_index", 0.0)),
            )
        )
        return {
            "admitted_count": len(admitted),
            "skipped": skipped,
            "outcomes": outcomes,
            "qualifying_candidates": [r["candidate_id"] for r in qualifying],
            "best_review_ready": qualifying[0]["candidate_id"] if qualifying else None,
            "auto_promoted": False,
        }

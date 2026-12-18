"""E. Research Memory for Vincent Research Intelligence (VRI).

Maintains durable, machine-readable, cryptographically fingerprinted records of:
  - Hypotheses
  - Experiments (with exact SHA-256 deduplication preventing repeated runs)
  - Successful AND failed inventions (explicitly preserving negative results)
  - Scientific evidence & epistemic tiers
  - Architecture lineage
  - Computational costs (wall time, CPU time, tokens, peak RSS)
  - Rejected approaches
  - Unresolved questions & strategy updates

Supports atomic snapshot save, exact continuation restore, rollback, and audit export.
"""
from __future__ import annotations

import copy
import fcntl
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Sequence

from .contracts import VRI_SCHEMA_VERSION, require, stable_digest


class ResearchMemory:
    """Durable scientific research memory with deduplication and negative-result retention."""

    def __init__(self, storage_dir: Optional[Path] = None) -> None:
        self.storage_dir = Path(storage_dir) if storage_dir is not None else None
        self.hypotheses: Dict[str, Dict[str, Any]] = {}
        self.experiments: Dict[str, Dict[str, Any]] = {}
        self.inventions: Dict[str, Dict[str, Any]] = {}
        self.evidence: List[Dict[str, Any]] = []
        self.lineage: List[Dict[str, Any]] = []
        self.costs: Dict[str, Any] = {
            "total_wall_seconds": 0.0,
            "total_tokens_processed": 0,
            "max_peak_rss_bytes": 0,
            "total_experiments_run": 0,
            "duplicate_experiments_skipped": 0,
        }
        self.rejected_approaches: List[Dict[str, Any]] = []
        self.unresolved_questions: List[str] = []
        self.strategy_updates: List[Dict[str, Any]] = []
        self._snapshots: Dict[str, Dict[str, Any]] = {}
        self._persisted_digest: Optional[str] = None

        if self.storage_dir is not None:
            self.storage_dir.mkdir(parents=True, exist_ok=True)
            state_file = self.storage_dir / "research_memory.json"
            if state_file.is_file():
                data = json.loads(state_file.read_text(encoding="utf-8"))
                self.load_from_dict(data)
                self._persisted_digest = stable_digest(data)

    def experiment_fingerprint(
        self,
        *,
        parent_state_digest: str,
        panel_digest: str,
        invention_fingerprint: str,
        training_config_digest: str,
        seeds: Sequence[int],
    ) -> str:
        """Canonical SHA-256 fingerprint preventing duplicate experiments."""
        return stable_digest(
            {
                "parent_state_digest": parent_state_digest,
                "panel_digest": panel_digest,
                "invention_fingerprint": invention_fingerprint,
                "training_config_digest": training_config_digest,
                "seeds": list(seeds),
            }
        )

    def has_experiment(self, fingerprint: str) -> bool:
        return fingerprint in self.experiments

    def get_experiment(self, fingerprint: str) -> Optional[Dict[str, Any]]:
        return self.experiments.get(fingerprint)

    def record_duplicate_skip(self, fingerprint: str) -> None:
        self.costs["duplicate_experiments_skipped"] += 1
        self._persist()

    def record_hypothesis(self, hypothesis_dict: Dict[str, Any]) -> None:
        hid = str(hypothesis_dict["hypothesis_id"])
        self.hypotheses[hid] = copy.deepcopy(hypothesis_dict)
        self._persist()

    def record_invention(self, invention_dict: Dict[str, Any]) -> None:
        iid = str(invention_dict["invention_id"])
        self.inventions[iid] = copy.deepcopy(invention_dict)
        parent = invention_dict.get("parent_invention_id")
        self.lineage.append(
            {
                "invention_id": iid,
                "parent_invention_id": parent,
                "invention_kind": invention_dict.get("invention_kind"),
                "strategy_origin": invention_dict.get("strategy_origin"),
                "estimated_parameters": invention_dict.get("estimated_parameters", 0),
            }
        )
        self._persist()

    def record_experiment(
        self,
        *,
        fingerprint: str,
        experiment_record: Dict[str, Any],
    ) -> None:
        """Record an experiment outcome, updating costs, evidence, and negative-result archive."""
        rec = copy.deepcopy(experiment_record)
        rec["experiment_fingerprint"] = fingerprint
        if fingerprint in self.experiments:
            require(self.experiments[fingerprint] == rec, "conflicting immutable experiment receipt")
            return  # exact replay is not another completed experiment or another budget charge
        self.experiments[fingerprint] = rec

        self.costs["total_wall_seconds"] = round(
            float(self.costs["total_wall_seconds"]) + float(rec.get("wall_seconds", 0.0)), 5
        )
        self.costs["total_tokens_processed"] = int(self.costs["total_tokens_processed"]) + int(
            rec.get("tokens_processed", 0)
        )
        self.costs["max_peak_rss_bytes"] = max(
            int(self.costs["max_peak_rss_bytes"]), int(rec.get("peak_rss_bytes", 0))
        )
        self.costs["total_experiments_run"] = int(self.costs["total_experiments_run"]) + 1

        self.evidence.append(
            {
                "experiment_fingerprint": fingerprint,
                "invention_id": rec.get("invention_id"),
                "invention_name": rec.get("invention_name"),
                "hypothesis_id": rec.get("hypothesis_id"),
                "target_domain": rec.get("target_domain"),
                "mechanism_family": rec.get("mechanism_family"),
                "epistemic_status": rec.get("epistemic_status", "diagnostic_intervention"),
                "qualified_for_review": bool(rec.get("qualified_for_review", False)),
                "accuracy_gain": float(rec.get("accuracy_gain", 0.0)),
                "retention_delta": float(rec.get("retention_delta", 0.0)),
                **({"retention_measured": bool(rec["retention_measured"])} if "retention_measured" in rec else {}),
                "holm_adjusted_p": float(rec.get("holm_adjusted_p", 1.0)),
            }
        )

        if not rec.get("qualified_for_review", False):
            self.record_rejection(
                approach_id=str(rec.get("invention_id", fingerprint[:12])),
                approach_name=str(rec.get("invention_name", "unnamed")),
                fingerprint=fingerprint,
                reasons=list(rec.get("rejection_reasons", ["failed_verification_gate"])),
                metrics={
                    "accuracy_gain": rec.get("accuracy_gain", 0.0),
                    "retention_delta": rec.get("retention_delta", 0.0),
                    **({"retention_measured": bool(rec["retention_measured"])} if "retention_measured" in rec else {}),
                    "holm_adjusted_p": rec.get("holm_adjusted_p", 1.0),
                },
            )
        else:
            self._persist()

    def record_rejection(
        self,
        *,
        approach_id: str,
        approach_name: str,
        fingerprint: str,
        reasons: Sequence[str],
        metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Preserve failed/unsafe/unstable approaches as durable negative results."""
        entry = {
            "approach_id": approach_id,
            "approach_name": approach_name,
            "fingerprint": fingerprint,
            "reasons": list(reasons),
            "metrics": dict(metrics or {}),
        }
        if not any(r.get("fingerprint") == fingerprint and r.get("approach_id") == approach_id for r in self.rejected_approaches):
            self.rejected_approaches.append(entry)
        self._persist()

    def add_unresolved_questions(self, questions: Sequence[str]) -> None:
        for q in questions:
            if q and q not in self.unresolved_questions:
                self.unresolved_questions.append(q)
        self._persist()

    def record_strategy_update(self, update: Dict[str, Any]) -> None:
        self.strategy_updates.append(copy.deepcopy(update))
        self._persist()

    def negative_results(self) -> List[Dict[str, Any]]:
        return list(self.rejected_approaches)

    def positive_results(self) -> List[Dict[str, Any]]:
        return [e for e in self.evidence if e.get("qualified_for_review")]

    def to_dict(self) -> Dict[str, Any]:
        payload = {
            "schema": VRI_SCHEMA_VERSION,
            "hypotheses": self.hypotheses,
            "experiments": self.experiments,
            "inventions": self.inventions,
            "evidence": self.evidence,
            "lineage": self.lineage,
            "costs": self.costs,
            "rejected_approaches": self.rejected_approaches,
            "unresolved_questions": self.unresolved_questions,
            "strategy_updates": self.strategy_updates,
        }
        return payload

    def digest(self) -> str:
        return stable_digest(self.to_dict())

    def load_from_dict(self, data: Dict[str, Any]) -> None:
        require(data.get("schema") == VRI_SCHEMA_VERSION, "ResearchMemory schema mismatch")
        self.hypotheses = copy.deepcopy(data.get("hypotheses", {}))
        self.experiments = copy.deepcopy(data.get("experiments", {}))
        self.inventions = copy.deepcopy(data.get("inventions", {}))
        self.evidence = copy.deepcopy(data.get("evidence", []))
        self.lineage = copy.deepcopy(data.get("lineage", []))
        self.costs = copy.deepcopy(data.get("costs", self.costs))
        self.rejected_approaches = copy.deepcopy(data.get("rejected_approaches", []))
        self.unresolved_questions = copy.deepcopy(data.get("unresolved_questions", []))
        self.strategy_updates = copy.deepcopy(data.get("strategy_updates", []))

    def save_snapshot(self, label: str) -> str:
        """Create an in-memory rollback point keyed by label and return its SHA-256 digest."""
        snap = copy.deepcopy(self.to_dict())
        sha = stable_digest(snap)
        self._snapshots[label] = {"digest": sha, "state": snap}
        return sha

    def rollback_to_snapshot(self, label: str) -> str:
        require(label in self._snapshots, f"Unknown memory snapshot: {label}")
        snap = self._snapshots[label]
        self.load_from_dict(snap["state"])
        self._persist()
        require(self.digest() == snap["digest"], "Memory rollback integrity mismatch")
        return snap["digest"]

    def _persist(self) -> None:
        if self.storage_dir is None:
            return
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        dest = self.storage_dir / "research_memory.json"
        payload = self.to_dict()
        raw = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
        # Lock only the durable commit; stale writers must reload before any
        # additional mutation. Do not silently overwrite another research cycle.
        lock_path = self.storage_dir / ".research_memory.lock"
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        tmp_path = None
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            on_disk = stable_digest(json.loads(dest.read_text(encoding="utf-8"))) if dest.exists() else None
            require(on_disk == self._persisted_digest, "stale research memory writer; reload")
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.storage_dir, prefix=".vri-mem-", delete=False
            ) as tf:
                tmp_path = Path(tf.name)
                tf.write(raw)
                tf.flush()
                os.fsync(tf.fileno())
            os.replace(tmp_path, dest)
            tmp_path = None
            # Directory durability matters after a process or machine interruption.
            directory_fd = os.open(self.storage_dir, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
            self._persisted_digest = stable_digest(payload)
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            os.close(fd)

    def export_audit_bundle(self) -> Dict[str, Any]:
        """Produce a self-contained machine-readable audit summary."""
        return {
            "schema": VRI_SCHEMA_VERSION,
            "memory_digest": self.digest(),
            "counts": {
                "hypotheses": len(self.hypotheses),
                "experiments": len(self.experiments),
                "inventions": len(self.inventions),
                "positive_evidence": len(self.positive_results()),
                "negative_results_preserved": len(self.rejected_approaches),
                "lineage_edges": len(self.lineage),
                "unresolved_questions": len(self.unresolved_questions),
                "strategy_updates": len(self.strategy_updates),
            },
            "costs": dict(self.costs),
        }

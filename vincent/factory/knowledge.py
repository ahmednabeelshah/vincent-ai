"""Knowledge Acquisition Engine — fail-closed dataset qualification & streaming.

Inspects Vincent's actual `vincent/neural_fusion/frontier_dataset_registry.json`
(29 discovery candidates, 0 training-approved) and enforces strict admission:
- Never automatically admits unverified external datasets.
- Tracks provenance, revision pins, licensing, training-rights verification.
- Quality assessment, exact SHA-256 deduplication, contamination detection
  against sealed evaluation panels, task & difficulty classification.
- Streaming / lazy loading of JSONL corpora.
- Curriculum conversion and reproducible SHA-256 training manifests.
- Phase ordering: general intelligence foundation + trading-first Phase 1
  specialization before broader Phase 2 specialization.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

from .contracts import FACTORY_SCHEMA_VERSION, require, stable_digest
from .curriculum import ContaminationFirewall, CurriculumTask
from .evaluator import SealedEvaluationPanel

PERMISSIVE_LICENSES = frozenset({"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "cc-by-4.0", "cc0-1.0"})
RESTRICTED_LICENSE_MARKERS = ("noncommercial", "non-commercial", "nc", "proprietary", "unknown", "other", "all rights reserved")


@dataclass(frozen=True)
class DatasetRegistration:
    repo: str
    origin: str
    domains: Tuple[str, ...]
    phases: Tuple[int, ...]
    status: str
    revision: Optional[str]
    license_review: Optional[str]
    provenance_review: Optional[str]
    training_approved: bool
    restriction: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QualificationResult:
    repo: str
    admitted: bool
    phase: int
    license_verified: bool
    provenance_verified: bool
    revision_pinned: bool
    reasons: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class KnowledgeAcquisitionEngine:
    """Dataset qualification, deduplication, contamination audit, and lazy streaming."""

    def __init__(self, registry_path: Optional[Path] = None) -> None:
        default_path = Path(__file__).resolve().parents[1] / "neural_fusion" / "frontier_dataset_registry.json"
        self.registry_path = Path(registry_path) if registry_path else default_path
        self._datasets: Dict[str, DatasetRegistration] = {}
        self.trading_phase1_passed: bool = False
        if self.registry_path.is_file():
            self.load_vincent_registry(self.registry_path)

    def load_vincent_registry(self, path: Path) -> Dict[str, Any]:
        """Inspect and load Vincent's actual 29-dataset frontier registry (read-only)."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        self._datasets.clear()
        for row in raw.get("datasets", []):
            reg = DatasetRegistration(
                repo=str(row["repo"]),
                origin=str(row.get("origin", "unknown")),
                domains=tuple(row.get("domains", ())),
                phases=tuple(int(x) for x in row.get("phases", ())),
                status=str(row.get("status", "pending_review")),
                revision=row.get("revision"),
                license_review=row.get("license_review"),
                provenance_review=row.get("provenance_review"),
                training_approved=bool(row.get("training_approved", False)),
                restriction=row.get("restriction"),
            )
            self._datasets[reg.repo] = reg
        return self.audit_registry()

    def register_dataset(self, reg: DatasetRegistration) -> None:
        """Register a dataset candidate; never silently marks unverified data as approved."""
        require(bool(reg.repo), "Dataset repo required")
        if reg.training_approved:
            qual = self.qualify_registration(reg)
            require(qual.admitted, f"Refusing unverified dataset approval for {reg.repo}: {qual.reasons}")
        self._datasets[reg.repo] = reg

    def qualify_registration(self, reg: DatasetRegistration) -> QualificationResult:
        """Fail-closed licensing, provenance, revision, and phase-ordering qualification."""
        reasons: List[str] = []
        rev_ok = isinstance(reg.revision, str) and len(reg.revision.strip()) >= 7
        if not rev_ok:
            reasons.append("missing_pinned_revision")

        lic_text = (reg.license_review or "").strip().lower()
        lic_ok = bool(lic_text) and lic_text in PERMISSIVE_LICENSES and not any(
            m in (reg.restriction or "").lower() for m in RESTRICTED_LICENSE_MARKERS
        )
        if not lic_ok:
            reasons.append("unverified_or_restricted_license")

        prov_ok = isinstance(reg.provenance_review, str) and reg.provenance_review.strip().lower() == "verified"
        if not prov_ok:
            reasons.append("unverified_provenance")

        if not reg.training_approved:
            reasons.append("not_explicitly_training_approved")

        is_trading = any(d in ("finance", "trading") for d in reg.domains) or any(
            k in reg.repo.lower() for k in ("fin", "finance", "trade")
        )
        phase = 1 if is_trading else 2
        if phase == 2 and not self.trading_phase1_passed:
            reasons.append("phase2_locked_until_trading_phase1_passes")

        admitted = len(reasons) == 0
        return QualificationResult(
            repo=reg.repo,
            admitted=admitted,
            phase=phase,
            license_verified=lic_ok,
            provenance_verified=prov_ok,
            revision_pinned=rev_ok,
            reasons=tuple(reasons),
        )

    def audit_registry(self) -> Dict[str, Any]:
        """Audit all registered datasets and enforce fail-closed zero-unverified admission."""
        results = [self.qualify_registration(reg) for reg in self._datasets.values()]
        admitted = [r for r in results if r.admitted]
        phase1 = [r for r in results if r.phase == 1]
        phase2 = [r for r in results if r.phase == 2]
        return {
            "registry_path": str(self.registry_path),
            "total_registered": len(results),
            "admitted_for_training": len(admitted),
            "held_unverified": len(results) - len(admitted),
            "phase1_trading_candidates": len(phase1),
            "phase2_general_candidates": len(phase2),
            "trading_phase1_passed": self.trading_phase1_passed,
            "auto_admission_performed": False,
            "details": [r.to_dict() for r in results],
        }

    @staticmethod
    def iter_jsonl_stream(path: Path) -> Iterator[Dict[str, Any]]:
        """Lazy O(1)-memory streaming JSONL reader."""
        with Path(path).open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                text = raw.strip()
                if not text:
                    continue
                obj = json.loads(text)
                require(isinstance(obj, dict), f"JSONL row {line_no} must be a JSON object")
                yield obj

    @staticmethod
    def classify_task_and_difficulty(prompt: str, answer: str) -> Tuple[str, int]:
        """Deterministic task-domain and difficulty classifier for ingested records."""
        p = prompt.lower()
        if any(k in p for k in ("pnl", "trading", "entry=", "stop-loss", "funding", "fee")):
            domain = "trading"
        elif any(k in p for k in ("and ", "or ", "xor", "true", "false")):
            domain = "logic"
        elif any(k in p for k in ("->", "hops", "edges")):
            domain = "relational"
        elif any(k in p for k in ("update ", "latest_wins", "conflict")):
            domain = "conflicting"
        elif any(k in p for k in ("lookup", "context")):
            domain = "contextual"
        elif any(k in p for k in ("+", "-", "*", "arithmetic", "calculate")):
            domain = "arithmetic"
        else:
            domain = "composition"

        tokens = len(re.findall(r"\S+", prompt))
        if tokens <= 10:
            diff = 1
        elif tokens <= 20:
            diff = 2
        elif tokens <= 35:
            diff = 3
        elif tokens <= 55:
            diff = 4
        else:
            diff = 5
        return domain, diff

    def qualify_stream(
        self,
        records: Iterator[Dict[str, Any]],
        *,
        dataset_name: str,
        version: str,
        license_id: str,
        provenance_verified: bool,
        sealed_panels: Sequence[SealedEvaluationPanel] = (),
        max_records: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Qualify, deduplicate, decontaminate, classify, and convert a record stream."""
        require(license_id.lower() in PERMISSIVE_LICENSES, f"Unapproved license for ingestion: {license_id}")
        require(provenance_verified is True, "Cannot ingest stream without verified provenance")

        firewall = ContaminationFirewall()
        sealed_pids: Set[str] = set()
        sealed_sids: Set[str] = set()
        for panel in sealed_panels:
            for t in (*panel.tasks, *panel.ood_tasks, *panel.counterfactuals):
                firewall.register(t)
            sealed_pids.update(panel.problem_ids())
            sealed_sids.update(panel.semantic_ids())

        seen_hashes: Set[str] = set()
        accepted: List[CurriculumTask] = []
        counts = {"read": 0, "accepted": 0, "quality_rejected": 0, "duplicate_rejected": 0, "contaminated_rejected": 0}

        for row in records:
            if max_records is not None and counts["read"] >= max_records:
                break
            counts["read"] += 1
            prompt = str(row.get("prompt", "")).strip()
            answer = str(row.get("answer", "")).strip()
            if len(prompt) < 4 or not answer or len(prompt) > 4096:
                counts["quality_rejected"] += 1
                continue

            row_hash = stable_digest([prompt, answer])
            if row_hash in seen_hashes:
                counts["duplicate_rejected"] += 1
                continue

            domain, diff = self.classify_task_and_difficulty(prompt, answer)
            pid = str(row.get("problem_id") or stable_digest([dataset_name, version, row_hash]))
            sid = str(row.get("semantic_id") or row_hash)
            if pid in sealed_pids or sid in sealed_sids or firewall.ngram_overlap_ratio(prompt) >= 0.65:
                counts["contaminated_rejected"] += 1
                continue

            seen_hashes.add(row_hash)
            accepted.append(
                CurriculumTask(
                    domain=str(row.get("domain") or domain),
                    split="train",
                    seed=int(row.get("seed", 0)),
                    complexity=int(row.get("complexity", diff)),
                    difficulty_score=round(min(1.0, 0.15 + 0.17 * int(row.get("complexity", diff))), 4),
                    prompt=prompt,
                    answer=answer,
                    trace=str(row.get("trace", "")),
                    problem_id=pid,
                    semantic_id=sid,
                    trace_verified=bool(row.get("trace_verified", True)),
                )
            )
            counts["accepted"] += 1

        manifest = {
            "schema": FACTORY_SCHEMA_VERSION,
            "dataset_name": dataset_name,
            "version": version,
            "license": license_id,
            "provenance_verified": provenance_verified,
            "counts": counts,
            "manifest_sha256": stable_digest([t.problem_id for t in accepted]),
        }
        return {"manifest": manifest, "tasks": accepted}

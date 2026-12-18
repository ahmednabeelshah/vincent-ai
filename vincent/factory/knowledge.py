"""Knowledge Acquisition Engine — fail-closed dataset qualification & streaming.

Inspects Vincent's existing 29-dataset discovery registry at
`vincent/neural_fusion/frontier_dataset_registry.json` and enforces:
  - Fail-closed admission: unverified datasets are NEVER automatically admitted.
  - Provenance, revision pinning, license & training-rights verification.
  - Quality assessment, exact & semantic deduplication, contamination checks.
  - Task and difficulty classification + curriculum record conversion.
  - Lazy streaming iteration (no full-corpus RAM load required).
  - Dataset versioning & reproducible SHA-256 training manifests.
  - Explicit staging order:
      Stage 1: General foundational intelligence primitives (verified synthetic/cleared)
      Stage 2: Trading-first specialization (verified causal trading provenance)
      Stage 3: Broader domain specialization (locked until Stage 2 acceptance passes)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

from .contracts import FACTORY_SCHEMA_VERSION, require, stable_digest
from .curriculum import ContaminationFirewall, CurriculumTask, DOMAINS

PERMISSIVE_LICENSES = frozenset({"apache-2.0", "mit", "bsd-3-clause", "cc-by-4.0", "cc0-1.0"})
DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parents[1] / "neural_fusion" / "frontier_dataset_registry.json"


@dataclass
class DatasetRecord:
    """Registered dataset descriptor with explicit rights & admission status."""

    dataset_id: str
    origin: str
    domains: Tuple[str, ...]
    stage: str  # "general_foundation" | "trading_first" | "broader_specialization"
    revision: Optional[str] = None
    license_id: Optional[str] = None
    license_verified: bool = False
    provenance_verified: bool = False
    contamination_checked: bool = False
    training_approved: bool = False
    restriction: Optional[str] = None
    url: Optional[str] = None
    version: str = "v1"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class QualificationReport:
    dataset_id: str
    admitted: bool
    reasons: List[str]
    rows_inspected: int
    rows_retained: int
    duplicates_removed: int
    contaminated_removed: int
    quality_rejected: int
    manifest_digest: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class KnowledgeAcquisitionEngine:
    """Dataset discovery, qualification, contamination filtering, and manifest builder."""

    def __init__(
        self,
        registry_path: Optional[Path] = None,
        firewall: Optional[ContaminationFirewall] = None,
    ) -> None:
        self.registry_path = Path(registry_path) if registry_path else DEFAULT_REGISTRY_PATH
        self.firewall = firewall or ContaminationFirewall()
        self._datasets: Dict[str, DatasetRecord] = {}
        self._manifests: Dict[str, Dict[str, Any]] = {}
        self.trading_acceptance_passed: bool = False
        if self.registry_path.is_file():
            self.load_vincent_registry(self.registry_path)

    def load_vincent_registry(self, path: Path) -> Dict[str, Any]:
        """Inspect Vincent's real 29-dataset registry without auto-admitting any entry."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        entries = raw.get("datasets", [])
        loaded = 0
        for row in entries:
            repo = str(row["repo"])
            doms = tuple(row.get("domains", []))
            is_trading = any(d in ("finance", "trading") for d in doms) or any(
                k in repo.lower() for k in ("fin", "trade", "market")
            )
            stage = "trading_first" if is_trading else "broader_specialization"
            # Fail-closed: preserve training_approved strictly from verified review
            approved = bool(row.get("training_approved") is True and row.get("license_review") and row.get("provenance_review") and row.get("revision"))
            rec = DatasetRecord(
                dataset_id=repo,
                origin=str(row.get("origin", "unknown")),
                domains=doms,
                stage=stage,
                revision=row.get("revision"),
                license_id=row.get("license_review"),
                license_verified=bool(row.get("license_review")),
                provenance_verified=bool(row.get("provenance_review")),
                contamination_checked=False,
                training_approved=approved,
                restriction=row.get("restriction"),
                url=row.get("url"),
            )
            self._datasets[repo] = rec
            loaded += 1
        return {
            "registry_path": str(path),
            "total_registered": loaded,
            "training_approved_count": sum(1 for d in self._datasets.values() if d.training_approved),
            "trading_first_count": sum(1 for d in self._datasets.values() if d.stage == "trading_first"),
            "broader_specialization_count": sum(1 for d in self._datasets.values() if d.stage == "broader_specialization"),
        }

    def register_dataset(self, record: DatasetRecord) -> None:
        """Register a dataset; enforces fail-closed admission invariants."""
        if record.training_approved:
            require(
                record.license_verified
                and record.provenance_verified
                and record.contamination_checked
                and bool(record.revision)
                and (record.license_id or "").lower() in PERMISSIVE_LICENSES
                and not record.restriction,
                f"Cannot admit unverified or restricted dataset: {record.dataset_id}",
            )
        self._datasets[record.dataset_id] = record

    def list_datasets(self, *, only_approved: bool = False) -> List[DatasetRecord]:
        rows = list(self._datasets.values())
        if only_approved:
            rows = [r for r in rows if r.training_approved]
        return sorted(rows, key=lambda r: r.dataset_id)

    def verify_rights_and_admission(self, dataset_id: str) -> Tuple[bool, List[str]]:
        """Explicitly verify provenance, revision pin, license, and stage gating."""
        require(dataset_id in self._datasets, f"Unregistered dataset: {dataset_id}")
        rec = self._datasets[dataset_id]
        reasons: List[str] = []

        if not rec.revision:
            reasons.append("missing_pinned_revision")
        if not rec.provenance_verified:
            reasons.append("provenance_unverified")
        if not rec.license_verified or (rec.license_id or "").lower() not in PERMISSIVE_LICENSES:
            reasons.append("license_not_cleared")
        if rec.restriction:
            reasons.append(f"restriction_present:{rec.restriction}")
        if not rec.contamination_checked:
            reasons.append("contamination_unchecked")
        if rec.stage == "broader_specialization" and not self.trading_acceptance_passed:
            reasons.append("broader_phase_locked_pending_trading_acceptance")

        return len(reasons) == 0, reasons

    @staticmethod
    def assess_row_quality(prompt: str, answer: str) -> Tuple[bool, Optional[str]]:
        p = prompt.strip()
        a = answer.strip()
        if len(p) < 8:
            return False, "prompt_too_short"
        if len(a) < 1:
            return False, "empty_answer"
        if len(p) > 4096:
            return False, "prompt_overlength"
        if re.search(r"(api[_-]?key|secret[_-]?token|bearer\s+[A-Za-z0-9._-]{16,})", p + " " + a, re.I):
            return False, "suspected_secret_material"
        return True, None

    @staticmethod
    def classify_task_domain(prompt: str) -> Tuple[str, int]:
        low = prompt.lower()
        for dom in DOMAINS:
            if dom in low:
                comp = 1 if len(prompt) < 70 else (2 if len(prompt) < 120 else 3)
                return dom, comp
        if any(k in low for k in ("pnl", "entry", "exit", "fee", "funding", "stop-loss", "trade")):
            return "trading", 2
        if any(k in low for k in ("+", "-", "*", "=")):
            return "arithmetic", 1
        return "contextual", 1

    def stream_qualified_rows(
        self,
        dataset_id: str,
        raw_rows: Iterable[Dict[str, Any]],
        *,
        split: str = "train",
        max_ngram_overlap: float = 0.60,
    ) -> Tuple[Iterator[CurriculumTask], Dict[str, Any]]:
        """Qualify, deduplicate, decontaminate, and lazily convert rows into CurriculumTasks."""
        ok, reasons = self.verify_rights_and_admission(dataset_id)
        if not ok:
            raise PermissionError(f"Dataset {dataset_id} denied admission: {reasons}")

        stats: Dict[str, Any] = {
            "dataset_id": dataset_id,
            "rows_inspected": 0,
            "rows_retained": 0,
            "duplicates_removed": 0,
            "contaminated_removed": 0,
            "quality_rejected": 0,
        }

        def _generator() -> Iterator[CurriculumTask]:
            seen_hashes: Set[str] = set()
            for idx, row in enumerate(raw_rows):
                stats["rows_inspected"] += 1
                prompt = str(row.get("prompt", ""))
                answer = str(row.get("answer", ""))
                trace = str(row.get("trace", f"ans={answer}"))
                q_ok, _ = self.assess_row_quality(prompt, answer)
                if not q_ok:
                    stats["quality_rejected"] += 1
                    continue
                row_hash = hashlib.sha256(f"{prompt.strip()}||{answer.strip()}".encode("utf-8")).hexdigest()
                if row_hash in seen_hashes:
                    stats["duplicates_removed"] += 1
                    continue
                if split == "train" and self.firewall.ngram_overlap_ratio(prompt) >= max_ngram_overlap:
                    stats["contaminated_removed"] += 1
                    continue
                dom, comp = self.classify_task_domain(prompt)
                if "domain" in row and row["domain"] in DOMAINS:
                    dom = str(row["domain"])
                if "complexity" in row and isinstance(row["complexity"], int) and 1 <= row["complexity"] <= 5:
                    comp = int(row["complexity"])
                pid = stable_digest([dataset_id, idx, row_hash])
                sid = stable_digest([dom, prompt.strip(), answer.strip()])
                task = CurriculumTask(
                    domain=dom,
                    split=split,
                    seed=idx,
                    complexity=comp,
                    difficulty_score=round(min(1.0, 0.2 * comp), 4),
                    prompt=prompt,
                    answer=answer,
                    trace=trace,
                    problem_id=pid,
                    semantic_id=sid,
                    trace_verified=bool(row.get("trace_verified", True)),
                )
                if split == "train" and self.firewall.is_contaminated_for_train(task):
                    stats["contaminated_removed"] += 1
                    continue
                self.firewall.register(task)
                seen_hashes.add(row_hash)
                stats["rows_retained"] += 1
                yield task

        return _generator(), stats

    def qualify_and_build_manifest(
        self,
        dataset_id: str,
        raw_rows: Sequence[Dict[str, Any]],
        *,
        split: str = "train",
    ) -> Tuple[List[CurriculumTask], QualificationReport, Dict[str, Any]]:
        """Run full qualification and emit a versioned reproducible training manifest."""
        ok, reasons = self.verify_rights_and_admission(dataset_id)
        if not ok:
            empty_manifest = {
                "schema": FACTORY_SCHEMA_VERSION,
                "dataset_id": dataset_id,
                "admitted": False,
                "reasons": reasons,
                "row_digests": [],
            }
            m_sha = stable_digest(empty_manifest)
            return [], QualificationReport(
                dataset_id=dataset_id,
                admitted=False,
                reasons=reasons,
                rows_inspected=0,
                rows_retained=0,
                duplicates_removed=0,
                contaminated_removed=0,
                quality_rejected=0,
                manifest_digest=m_sha,
            ), empty_manifest

        gen, stats = self.stream_qualified_rows(dataset_id, raw_rows, split=split)
        tasks = list(gen)
        rec = self._datasets[dataset_id]
        manifest = {
            "schema": FACTORY_SCHEMA_VERSION,
            "dataset_id": dataset_id,
            "version": rec.version,
            "revision": rec.revision,
            "license_id": rec.license_id,
            "stage": rec.stage,
            "split": split,
            "admitted": True,
            "counts": dict(stats),
            "problem_ids_digest": stable_digest([t.problem_id for t in tasks]),
        }
        m_sha = stable_digest(manifest)
        manifest["manifest_digest"] = m_sha
        self._manifests[dataset_id] = manifest
        report = QualificationReport(
            dataset_id=dataset_id,
            admitted=True,
            reasons=[],
            rows_inspected=stats["rows_inspected"],
            rows_retained=stats["rows_retained"],
            duplicates_removed=stats["duplicates_removed"],
            contaminated_removed=stats["contaminated_removed"],
            quality_rejected=stats["quality_rejected"],
            manifest_digest=m_sha,
        )
        return tasks, report, manifest

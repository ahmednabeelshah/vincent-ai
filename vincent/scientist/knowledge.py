"""Section 8: Persistent Scientific Knowledge System (`ScientificKnowledgeBase`).

Durable, queryable, cryptographically fingerprinted scientific knowledge graph storing:
  - Hypotheses and competing explanations (with revision chains)
  - Mathematical discoveries (with functional-novelty classifications)
  - Architecture specifications and discovered primitives
  - Algorithm implementations and computational engineering benchmarks
  - Experimental configurations and reproducibility evidence
  - Positive AND permanently preserved negative results
  - Scientific contradictions and contradiction-resolution records
  - Rejected approaches and unresolved research questions
  - Cumulative computational costs and lineage/dependency edges

Enforces repeat-failure prevention: previously failed experiment fingerprints
cannot be re-run unless an explicit scientific modification or replication
justification is supplied and audited.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .contracts import SCIENTIST_SCHEMA_VERSION, require, stable_digest


@dataclass(frozen=True)
class KnowledgeEdge:
    """Directed typed dependency/lineage relation between two scientific artifacts."""

    src_id: str
    dst_id: str
    relation: str  # "derived_from" | "falsifies" | "supports" | "contradicts" | "resolves" | "combines" | "revises"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReplicationJustification:
    """Explicit scientific justification required to re-test a previously failed configuration."""

    justification_kind: str  # "independent_replication" | "modified_control" | "bugfix_revalidation" | "fresh_panel_retest"
    rationale: str
    modification_delta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        require(
            self.justification_kind
            in ("independent_replication", "modified_control", "bugfix_revalidation", "fresh_panel_retest"),
            f"Invalid justification_kind: {self.justification_kind}",
        )
        require(len(self.rationale.strip()) >= 12, "Justification rationale must be specific (>=12 chars)")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ScientificKnowledgeBase:
    """Durable, structured scientific memory supporting synthesis, contradiction resolution & rollback."""

    def __init__(self, storage_dir: Optional[Path] = None) -> None:
        self.storage_dir = Path(storage_dir) if storage_dir is not None else None
        self.hypotheses: Dict[str, Dict[str, Any]] = {}
        self.math_discoveries: Dict[str, Dict[str, Any]] = {}
        self.architectures: Dict[str, Dict[str, Any]] = {}
        self.algorithms: Dict[str, Dict[str, Any]] = {}
        self.experiment_configs: Dict[str, Dict[str, Any]] = {}
        self.positive_results: List[Dict[str, Any]] = []
        self.negative_results: List[Dict[str, Any]] = []  # Permanent archive — never purged
        self.contradictions: Dict[str, Dict[str, Any]] = {}
        self.rejected_approaches: List[Dict[str, Any]] = []
        self.unresolved_questions: List[Dict[str, Any]] = []
        self.reproducibility_evidence: List[Dict[str, Any]] = []
        self.edges: List[Dict[str, Any]] = []
        self.costs: Dict[str, Any] = {
            "total_wall_seconds": 0.0,
            "total_tokens_processed": 0,
            "max_peak_rss_bytes": 0,
            "experiments_executed": 0,
            "repeated_failures_blocked": 0,
            "justified_replications": 0,
        }
        self._snapshots: Dict[str, Dict[str, Any]] = {}

        if self.storage_dir is not None:
            self.storage_dir.mkdir(parents=True, exist_ok=True)
            db_file = self.storage_dir / "scientific_knowledge.json"
            if db_file.is_file():
                self.load_from_dict(json.loads(db_file.read_text(encoding="utf-8")))

    @staticmethod
    def config_fingerprint(config: Dict[str, Any]) -> str:
        return stable_digest(config)

    def add_edge(self, src_id: str, dst_id: str, relation: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        edge = KnowledgeEdge(src_id=src_id, dst_id=dst_id, relation=relation, metadata=dict(metadata or {})).to_dict()
        if edge not in self.edges:
            self.edges.append(edge)
            self._persist()

    def record_hypothesis(self, hypothesis: Dict[str, Any]) -> None:
        hid = str(hypothesis["hypothesis_id"])
        self.hypotheses[hid] = copy.deepcopy(hypothesis)
        parent = hypothesis.get("revised_from_hypothesis_id") or hypothesis.get("metadata", {}).get("parent_hypothesis_id")
        if parent:
            self.add_edge(hid, str(parent), "revises")
        self._persist()

    def record_math_discovery(self, discovery: Dict[str, Any]) -> None:
        pid = str(discovery["program_id"])
        self.math_discoveries[pid] = copy.deepcopy(discovery)
        self._persist()

    def record_architecture(self, spec: Dict[str, Any]) -> None:
        gid = str(spec["graph_id"])
        self.architectures[gid] = copy.deepcopy(spec)
        parent = spec.get("parent_graph_id")
        if parent:
            self.add_edge(gid, str(parent), "derived_from")
        self._persist()

    def record_algorithm(self, algo_record: Dict[str, Any]) -> None:
        aid = str(algo_record["algorithm_id"])
        self.algorithms[aid] = copy.deepcopy(algo_record)
        self._persist()

    def check_repeat_experiment_allowed(
        self,
        fingerprint: str,
        *,
        justification: Optional[ReplicationJustification] = None,
    ) -> Tuple[bool, str]:
        """Prevent repeated failed experiments unless explicitly justified."""
        failed_match = [r for r in self.negative_results if r.get("config_fingerprint") == fingerprint]
        if not failed_match:
            return True, "novel_configuration"
        if justification is None:
            self.costs["repeated_failures_blocked"] += 1
            self._persist()
            return False, f"blocked_repeated_failed_experiment:{fingerprint[:12]}"
        self.costs["justified_replications"] += 1
        self._persist()
        return True, f"allowed_with_justification:{justification.justification_kind}"

    def record_experiment_outcome(
        self,
        *,
        config: Dict[str, Any],
        outcome: Dict[str, Any],
        justification: Optional[ReplicationJustification] = None,
    ) -> str:
        """Persist experiment configuration, costs, reproducibility, and positive/negative outcome."""
        fp = self.config_fingerprint(config)
        self.experiment_configs[fp] = copy.deepcopy(config)
        row = copy.deepcopy(outcome)
        row["config_fingerprint"] = fp
        if justification is not None:
            row["replication_justification"] = justification.to_dict()

        self.costs["total_wall_seconds"] = round(
            float(self.costs["total_wall_seconds"]) + float(row.get("wall_seconds", 0.0)), 5
        )
        self.costs["total_tokens_processed"] = int(self.costs["total_tokens_processed"]) + int(
            row.get("tokens_processed", 0)
        )
        self.costs["max_peak_rss_bytes"] = max(
            int(self.costs["max_peak_rss_bytes"]), int(row.get("peak_rss_bytes", 0))
        )
        self.costs["experiments_executed"] += 1

        if row.get("reproducibility_verified") is not None:
            self.reproducibility_evidence.append(
                {
                    "config_fingerprint": fp,
                    "candidate_id": row.get("candidate_id", row.get("invention_id")),
                    "reproducibility_verified": bool(row.get("reproducibility_verified")),
                    "seeds": list(row.get("seeds_evaluated", [])),
                }
            )

        if bool(row.get("qualified_for_review", False)):
            self.positive_results.append(row)
            if row.get("hypothesis_id") and row.get("candidate_id"):
                self.add_edge(str(row["candidate_id"]), str(row["hypothesis_id"]), "supports")
        else:
            # Permanent negative-result archival
            self.negative_results.append(row)
            self.rejected_approaches.append(
                {
                    "config_fingerprint": fp,
                    "candidate_id": row.get("candidate_id", row.get("invention_id", fp[:12])),
                    "candidate_name": row.get("candidate_name", row.get("invention_name", "unnamed")),
                    "mechanism_family": row.get("mechanism_family", "unknown"),
                    "domain": row.get("target_domain", "unknown"),
                    "rejection_reasons": list(row.get("rejection_reasons", ["failed_acceptance_gate"])),
                    "excess_over_strong_control": float(row.get("excess_over_strong_control", 0.0)),
                    "retention_delta": float(row.get("retention_delta", 0.0)),
                }
            )
            if row.get("hypothesis_id") and row.get("candidate_id"):
                self.add_edge(str(row["candidate_id"]), str(row["hypothesis_id"]), "falsifies")

        self._detect_and_index_contradictions(row)
        self._persist()
        return fp

    def _detect_and_index_contradictions(self, new_row: Dict[str, Any]) -> None:
        fam = str(new_row.get("mechanism_family", "unknown"))
        dom = str(new_row.get("target_domain", "unknown"))
        if fam == "unknown" or dom == "unknown":
            return
        pos = [r for r in self.positive_results if r.get("mechanism_family") == fam and r.get("target_domain") == dom]
        neg = [r for r in self.negative_results if r.get("mechanism_family") == fam and r.get("target_domain") == dom]
        if not pos or not neg:
            return
        all_gains = [float(r.get("accuracy_gain_vs_baseline", r.get("accuracy_gain", 0.0))) for r in pos + neg]
        spread = max(all_gains) - min(all_gains)
        if spread < 0.08:
            return
        cid = f"kcontra-{stable_digest([fam, dom])[:12]}"
        self.contradictions[cid] = {
            "contradiction_id": cid,
            "mechanism_family": fam,
            "domain": dom,
            "positive_count": len(pos),
            "negative_count": len(neg),
            "spread": round(spread, 5),
            "status": self.contradictions.get(cid, {}).get("status", "open"),
            "resolution": self.contradictions.get(cid, {}).get("resolution"),
            "positive_ids": [str(r.get("candidate_id", r.get("invention_id", ""))) for r in pos[-4:]],
            "negative_ids": [str(r.get("candidate_id", r.get("invention_id", ""))) for r in neg[-4:]],
        }

    def resolve_contradiction(
        self,
        contradiction_id: str,
        *,
        resolution_summary: str,
        supporting_experiment_fp: str,
    ) -> Dict[str, Any]:
        require(contradiction_id in self.contradictions, f"Unknown contradiction: {contradiction_id}")
        entry = self.contradictions[contradiction_id]
        entry["status"] = "resolved"
        entry["resolution"] = {
            "summary": resolution_summary,
            "supporting_experiment_fp": supporting_experiment_fp,
        }
        self.add_edge(supporting_experiment_fp, contradiction_id, "resolves")
        self._persist()
        return copy.deepcopy(entry)

    def add_unresolved_question(self, question: str, *, domain: str = "general", priority: float = 0.5) -> None:
        if any(q.get("question") == question for q in self.unresolved_questions):
            return
        qid = f"uq-{stable_digest([domain, question])[:10]}"
        self.unresolved_questions.append(
            {"question_id": qid, "domain": domain, "question": question, "priority": round(priority, 4), "resolved": False}
        )
        self._persist()

    def query_evidence(
        self,
        *,
        domain: Optional[str] = None,
        mechanism_family: Optional[str] = None,
        only_positive: bool = False,
        only_negative: bool = False,
    ) -> List[Dict[str, Any]]:
        """Structured retrieval across positive and negative evidence."""
        rows: List[Dict[str, Any]] = []
        if not only_negative:
            rows.extend(self.positive_results)
        if not only_positive:
            rows.extend(self.negative_results)
        if domain is not None:
            rows = [r for r in rows if r.get("target_domain") == domain]
        if mechanism_family is not None:
            rows = [r for r in rows if r.get("mechanism_family") == mechanism_family]
        return copy.deepcopy(rows)

    def find_unrelated_findings_to_combine(self) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
        """Identify pairs of distinct findings from different domains or families for cross-synthesis."""
        pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        pool = list(self.positive_results) + list(self.algorithms.values())
        for i in range(len(pool)):
            for j in range(i + 1, len(pool)):
                a, b = pool[i], pool[j]
                fam_a = a.get("mechanism_family", a.get("category", "algo"))
                fam_b = b.get("mechanism_family", b.get("category", "algo"))
                dom_a = a.get("target_domain", "compute")
                dom_b = b.get("target_domain", "compute")
                if fam_a != fam_b or dom_a != dom_b:
                    pairs.append((copy.deepcopy(a), copy.deepcopy(b)))
                if len(pairs) >= 6:
                    return pairs
        return pairs

    def synthesize_evidence_summary(self) -> Dict[str, Any]:
        """Aggregate structured knowledge graph metrics for reasoning & meta-research."""
        by_family: Dict[str, Dict[str, float]] = {}
        for row in self.positive_results + self.negative_results:
            fam = str(row.get("mechanism_family", "unknown"))
            st = by_family.setdefault(fam, {"trials": 0, "qualified": 0, "sum_excess": 0.0, "sum_ret_delta": 0.0})
            st["trials"] += 1
            st["qualified"] += 1 if row.get("qualified_for_review") else 0
            st["sum_excess"] += float(row.get("excess_over_strong_control", 0.0))
            st["sum_ret_delta"] += float(row.get("retention_delta", 0.0))
        family_rates = {
            fam: {
                "trials": int(st["trials"]),
                "qualification_rate": round(st["qualified"] / max(st["trials"], 1), 4),
                "mean_excess_over_strong_control": round(st["sum_excess"] / max(st["trials"], 1), 5),
                "mean_retention_delta": round(st["sum_ret_delta"] / max(st["trials"], 1), 5),
            }
            for fam, st in sorted(by_family.items())
        }
        return {
            "schema": SCIENTIST_SCHEMA_VERSION,
            "knowledge_digest": self.digest(),
            "counts": {
                "hypotheses": len(self.hypotheses),
                "math_discoveries": len(self.math_discoveries),
                "architectures": len(self.architectures),
                "algorithms": len(self.algorithms),
                "positive_results": len(self.positive_results),
                "negative_results_preserved": len(self.negative_results),
                "open_contradictions": sum(1 for c in self.contradictions.values() if c.get("status") == "open"),
                "resolved_contradictions": sum(1 for c in self.contradictions.values() if c.get("status") == "resolved"),
                "unresolved_questions": len(self.unresolved_questions),
                "lineage_edges": len(self.edges),
            },
            "family_statistics": family_rates,
            "costs": dict(self.costs),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": SCIENTIST_SCHEMA_VERSION,
            "hypotheses": self.hypotheses,
            "math_discoveries": self.math_discoveries,
            "architectures": self.architectures,
            "algorithms": self.algorithms,
            "experiment_configs": self.experiment_configs,
            "positive_results": self.positive_results,
            "negative_results": self.negative_results,
            "contradictions": self.contradictions,
            "rejected_approaches": self.rejected_approaches,
            "unresolved_questions": self.unresolved_questions,
            "reproducibility_evidence": self.reproducibility_evidence,
            "edges": self.edges,
            "costs": self.costs,
        }

    def digest(self) -> str:
        return stable_digest(self.to_dict())

    def load_from_dict(self, data: Dict[str, Any]) -> None:
        require(data.get("schema") == SCIENTIST_SCHEMA_VERSION, "ScientificKnowledgeBase schema mismatch")
        self.hypotheses = copy.deepcopy(data.get("hypotheses", {}))
        self.math_discoveries = copy.deepcopy(data.get("math_discoveries", {}))
        self.architectures = copy.deepcopy(data.get("architectures", {}))
        self.algorithms = copy.deepcopy(data.get("algorithms", {}))
        self.experiment_configs = copy.deepcopy(data.get("experiment_configs", {}))
        self.positive_results = copy.deepcopy(data.get("positive_results", []))
        self.negative_results = copy.deepcopy(data.get("negative_results", []))
        self.contradictions = copy.deepcopy(data.get("contradictions", {}))
        self.rejected_approaches = copy.deepcopy(data.get("rejected_approaches", []))
        self.unresolved_questions = copy.deepcopy(data.get("unresolved_questions", []))
        self.reproducibility_evidence = copy.deepcopy(data.get("reproducibility_evidence", []))
        self.edges = copy.deepcopy(data.get("edges", []))
        self.costs = copy.deepcopy(data.get("costs", self.costs))

    def save_snapshot(self, label: str) -> str:
        state = copy.deepcopy(self.to_dict())
        sha = stable_digest(state)
        self._snapshots[label] = {"digest": sha, "state": state}
        return sha

    def rollback_to_snapshot(self, label: str) -> str:
        require(label in self._snapshots, f"Unknown knowledge snapshot: {label}")
        snap = self._snapshots[label]
        self.load_from_dict(snap["state"])
        self._persist()
        require(self.digest() == snap["digest"], "Knowledge rollback digest mismatch")
        return snap["digest"]

    def _persist(self) -> None:
        if self.storage_dir is None:
            return
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        dest = self.storage_dir / "scientific_knowledge.json"
        raw = json.dumps(self.to_dict(), indent=2, sort_keys=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=self.storage_dir, prefix=".vri3-kb-", delete=False
        ) as tf:
            tf.write(raw)
            tf.flush()
            os.fsync(tf.fileno())
            tmp = Path(tf.name)
        os.replace(tmp, dest)

"""Bridge between the learning-core hypothesis cycle, the correction loop and the existing research queue.

Does not schedule anything and does not contact GitHub, Cloudflare or Databricks. It produces records that the
existing controller (15-minute GitHub cycles, 5-minute Cloudflare scheduler, single native lease) can consume
and that share one identity scheme: experiment_id = sha256 of (system, config hash, parent checkpoint lineage).
Duplicate prevention is therefore identical whichever system proposed the experiment, and a run id is recorded
only after a real workflow or job has produced one.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from vincent.learning_core.cycle import config_hash
from .provenance import canon, sha

SYSTEMS = ("A_infrastructure", "B_learning_core", "C_adaptive_repair", "U_unified")
SCHEMA = "vincent.research_receipt.v1"
EXECUTION = ("github_public_cpu", "databricks_private_cpu", "local_exception")


@dataclass
class Hypothesis:
    system: str
    name: str
    config: dict
    parent_checkpoint: str            # lineage head sha256 or "public-proxy"
    execution: str = "github_public_cpu"
    rationale: str = ""

    def __post_init__(self):
        if self.system not in SYSTEMS or self.execution not in EXECUTION:
            raise ValueError("unknown system or execution venue")

    @property
    def config_hash(self) -> str:
        return config_hash(self.config)

    @property
    def experiment_id(self) -> str:
        return sha({"s": self.system, "c": self.config_hash, "p": self.parent_checkpoint})[:20]


@dataclass
class Receipt:
    experiment_id: str
    system: str
    hypothesis: str
    config_hash: str
    parent_checkpoint: str
    execution: str
    evidence_class: str                # stand_in | public_proxy | actual_model
    decision: str                      # accepted | rejected | pending | blocked
    metrics: dict = field(default_factory=dict)
    reasons: List[str] = field(default_factory=list)
    run_id: Optional[str] = None       # real GitHub/Databricks run id only
    schema: str = SCHEMA

    def validate(self) -> None:
        if self.evidence_class not in ("stand_in", "public_proxy", "actual_model"):
            raise ValueError("evidence_class")
        if self.decision not in ("accepted", "rejected", "pending", "blocked"):
            raise ValueError("decision")
        if self.evidence_class == "actual_model" and self.decision == "accepted" and not self.run_id:
            raise ValueError("an actual-model acceptance needs a real run id")
        if self.run_id is not None and not str(self.run_id).isdecimal():
            raise ValueError("run ids are numeric identifiers issued by the provider")


class SharedResearchState:
    """Append-only receipts plus negative memory shared by all systems."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def receipts(self) -> List[dict]:
        return [json.loads(l) for l in self.path.read_text().splitlines()] if self.path.exists() else []

    def known_ids(self) -> set:
        return {r["experiment_id"] for r in self.receipts()}

    def rejected_ids(self) -> set:
        return {r["experiment_id"] for r in self.receipts() if r["decision"] == "rejected"}

    def record(self, r: Receipt) -> None:
        r.validate()
        with open(self.path, "a") as f:
            f.write(canon(asdict(r)) + "\n")

    def admit(self, h: Hypothesis) -> bool:
        """Duplicate prevention across systems: an experiment id seen with any terminal decision is not re-run."""
        done = {r["experiment_id"] for r in self.receipts() if r["decision"] in ("accepted", "rejected")}
        return h.experiment_id not in done


def propose_next(state: SharedResearchState, registry: List[dict], parent_checkpoint: str,
                 execution: str = "github_public_cpu") -> Optional[Hypothesis]:
    """First registry entry not yet decided against this lineage head. Registry = learning-core REGISTRY
    (list of {name, mutation, rationale}); stand-in and actual-model hypotheses flow through the same ids."""
    for entry in registry:
        h = Hypothesis("B_learning_core", entry["name"], dict(entry["mutation"], hypothesis=entry["name"]),
                       parent_checkpoint, execution, entry.get("rationale", ""))
        if state.admit(h):
            return h
    return None

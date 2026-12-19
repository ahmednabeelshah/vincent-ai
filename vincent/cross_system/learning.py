"""Verified learning, self-correction and experience curation.

Compatible with Claude's ``vincent/unified`` contracts:

* an experience is trainable only when verified, strict and not quarantined;
* proposer and verifier identities must differ;
* disagreement quarantines instead of training;
* curation gates only remove data (decontamination, dedupe, per-cell cap)
  and retention replay is mixed at an explicit share;
* correction is attempt -> independent verify -> resample -> gold fallback,
  and every outcome is recorded with provenance.

Gradient-conflict handling mirrors Codex ``project_retention_gradients``:
directional projection protects a verified retention gradient from a
conflicting acquisition gradient.  It is a diagnostic/intervention, not a
guarantee about AdamW or post-training retention.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set

from .tensors import Vector, cosine, dot, norm


def _digest(payload: dict) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class Experience:
    task_id: str
    family: str
    level: int
    prompt: str
    response: str
    origin: str            # "model" | "gold" | "corrected" | ...
    proposer: str
    verifier: str
    verified: bool
    strict: bool = True
    quarantined: bool = False
    lineage: str = "none"
    parent: Optional[str] = None
    note: str = ""

    @property
    def experience_id(self) -> str:
        return _digest(
            {
                "task_id": self.task_id,
                "response": self.response,
                "origin": self.origin,
                "lineage": self.lineage,
                "parent": self.parent,
            }
        )[:24]

    def trainable(self) -> bool:
        return (
            self.verified
            and self.strict
            and not self.quarantined
            and self.proposer != self.verifier
        )


class ExperienceStore:
    """Verified experiences and quarantine are kept strictly separate."""

    def __init__(self) -> None:
        self._verified: Dict[str, Experience] = {}
        self._quarantine: Dict[str, Experience] = {}

    def record(self, experience: Experience) -> str:
        target = self._verified if experience.trainable() else self._quarantine
        if not experience.trainable():
            experience.quarantined = True
        target[experience.experience_id] = experience
        return experience.experience_id

    def verified(self) -> List[Experience]:
        return list(self._verified.values())

    def quarantined(self) -> List[Experience]:
        return list(self._quarantine.values())

    def stats(self) -> Dict[str, int]:
        return {"verified": len(self._verified), "quarantined": len(self._quarantine)}


VerifyFn = Callable[[str, str], bool]          # (prompt, response) -> ok
GenerateFn = Callable[[str, int], str]         # (prompt, attempt) -> response


@dataclass
class CorrectionOutcome:
    task_id: str
    solved_by: str           # "model" | "resample" | "gold" | "quarantined"
    attempts: int
    recorded: List[str] = field(default_factory=list)


class SelfCorrector:
    """Closed-loop correction writing every outcome into the store."""

    def __init__(
        self,
        store: ExperienceStore,
        generate: GenerateFn,
        verify: VerifyFn,
        *,
        proposer: str = "model",
        verifier: str = "learning_core.audit",
        max_attempts: int = 3,
        allow_gold: bool = True,
        gold: Optional[Callable[[str], str]] = None,
        lineage: str = "none",
    ) -> None:
        if proposer == verifier:
            raise ValueError("proposer and verifier identities must differ")
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.store = store
        self.generate = generate
        self.verify = verify
        self.proposer = proposer
        self.verifier = verifier
        self.max_attempts = max_attempts
        self.allow_gold = allow_gold
        self.gold = gold
        self.lineage = lineage

    def run(
        self, *, task_id: str, family: str, level: int, prompt: str
    ) -> CorrectionOutcome:
        recorded: List[str] = []
        parent: Optional[str] = None
        for attempt in range(self.max_attempts):
            response = self.generate(prompt, attempt)
            ok = bool(self.verify(prompt, response))
            experience = Experience(
                task_id=task_id,
                family=family,
                level=level,
                prompt=prompt,
                response=response,
                origin="model" if attempt == 0 else "corrected",
                proposer=self.proposer,
                verifier=self.verifier,
                verified=ok,
                lineage=self.lineage,
                parent=parent,
                note=f"attempt={attempt}",
            )
            parent = self.store.record(experience)
            recorded.append(parent)
            if ok:
                return CorrectionOutcome(
                    task_id=task_id,
                    solved_by="model" if attempt == 0 else "resample",
                    attempts=attempt + 1,
                    recorded=recorded,
                )
        if self.allow_gold and self.gold is not None:
            response = self.gold(prompt)
            ok = bool(self.verify(prompt, response))
            experience = Experience(
                task_id=task_id,
                family=family,
                level=level,
                prompt=prompt,
                response=response,
                origin="gold",
                proposer="programmatic_gold",
                verifier=self.verifier,
                verified=ok,
                lineage=self.lineage,
                parent=parent,
            )
            recorded.append(self.store.record(experience))
            if ok:
                return CorrectionOutcome(task_id, "gold", self.max_attempts, recorded)
        return CorrectionOutcome(task_id, "quarantined", self.max_attempts, recorded)


@dataclass
class TrainExample:
    task_id: str
    family: str
    level: int
    prompt: str
    response: str
    experience_id: str
    origin: str


def curate(
    store: ExperienceStore,
    *,
    blocked_task_ids: Set[str] = frozenset(),
    cap_per_cell: int = 400,
    prefer_model_origin: bool = True,
) -> List[TrainExample]:
    """Gates only remove data: trainable, decontaminated, deduped, capped."""
    if cap_per_cell < 1:
        raise ValueError("cap_per_cell must be >= 1")
    by_task: Dict[str, Experience] = {}
    for experience in store.verified():
        if not experience.trainable() or experience.task_id in blocked_task_ids:
            continue
        existing = by_task.get(experience.task_id)
        if existing is None:
            by_task[experience.task_id] = experience
        elif prefer_model_origin and existing.origin == "gold" and experience.origin != "gold":
            by_task[experience.task_id] = experience

    cells: Dict[tuple, List[Experience]] = defaultdict(list)
    for experience in by_task.values():
        cells[(experience.family, experience.level)].append(experience)

    examples: List[TrainExample] = []
    for cell in sorted(cells):
        ranked = sorted(
            cells[cell],
            key=lambda e: (0 if e.origin != "gold" else 1, e.task_id),
        )[:cap_per_cell]
        for experience in ranked:
            examples.append(
                TrainExample(
                    task_id=experience.task_id,
                    family=experience.family,
                    level=experience.level,
                    prompt=experience.prompt,
                    response=experience.response,
                    experience_id=experience.experience_id,
                    origin=experience.origin,
                )
            )
    return examples


def mix_with_replay(
    new: Sequence[TrainExample],
    replay: Sequence[TrainExample],
    n: int,
    replay_share: float,
    rng: random.Random,
) -> List[TrainExample]:
    if n < 0 or not (0.0 <= replay_share <= 1.0):
        raise ValueError("n must be >= 0 and replay_share in [0, 1]")
    n_replay = min(len(replay), round(n * replay_share))
    n_new = min(len(new), n - n_replay)
    mixed = list(new[:n_new]) + list(replay[:n_replay])
    rng.shuffle(mixed)
    return mixed


# -- gradient interference / retention protection -------------------------

def gradient_interference(primary: Vector, retention: Vector) -> dict:
    """Diagnostics only: cosine, norms and the conflicting component size."""
    cos = cosine(primary, retention)
    retention_norm = norm(retention)
    conflict = 0.0
    if retention_norm > 0 and dot(primary, retention) < 0:
        conflict = abs(dot(primary, retention)) / retention_norm
    return {
        "cosine": cos,
        "primary_norm": norm(primary),
        "retention_norm": retention_norm,
        "conflicting_component": conflict,
        "conflicts": cos < 0.0,
    }


def project_retention_gradient(
    primary: Vector,
    retention: Vector,
    *,
    enabled: bool = False,
    min_cosine: float = 0.0,
) -> Vector:
    """Directional projection (Codex): remove only the component of the
    acquisition gradient that fights the verified retention gradient.
    Disabled means the primary gradient is returned unchanged, exactly."""
    if len(primary) != len(retention):
        raise ValueError("gradient dimension mismatch")
    if not enabled:
        return list(primary)
    denom = dot(retention, retention)
    if denom == 0.0 or cosine(primary, retention) >= min_cosine:
        return list(primary)
    coefficient = dot(primary, retention) / denom
    if coefficient >= 0:
        return list(primary)
    return [p - coefficient * r for p, r in zip(primary, retention)]

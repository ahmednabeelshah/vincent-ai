# Vendored actual implementation. Source: vincent/unified/curate.py @ research/vincent-unified-intelligence-20261219 (a9b35c24dec679c173beb16079258aed43ee855c).
# Original SHA-256: 8b498be9a47acc35890e2a8de7ac04e26f3da9a5daddc3d50fa39cae92b49576. Import rewrites: ['from vincent.learning_core import tasks as T -> from vincent.cross_system.vendor.learning_core import tasks as T'].
"""Turn verified experiences into independently audited training examples with retention replay.

Gates, each of which can only remove data:
  * trainable() only: verified + strict + not quarantined,
  * every answer task is rebuilt from its operands and re-audited (task_from_spec),
  * the stored candidate must still pass the 3-checker verification,
  * decontamination against dev/test/hidden semantic ids and against the split rule (train only),
  * duplicate semantic ids collapse to one example,
  * per-(family, level) cap so one easy cell cannot dominate,
  * a replay pool of earlier verified material is mixed in at a fixed share (retention).
"""
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Set, Tuple

from vincent.cross_system.vendor.learning_core import tasks as T
from .provenance import Experience, ExperienceStore
from .verification import task_from_spec, verify_answer


@dataclass(frozen=True)
class TrainExample:
    task: T.Task
    response: str
    experience_id: str
    origin: str


def curate(store: ExperienceStore, *, mode: str, blocked_sids: Set[str] = frozenset(), cap_per_cell: int = 400,
           prefer_model_origin: bool = True) -> Tuple[List[TrainExample], Dict[str, int]]:
    drops: Dict[str, int] = defaultdict(int)
    best: Dict[str, TrainExample] = {}
    for e in store.trainable(kind="answer"):
        try:
            task = task_from_spec(e.task)
        except Exception:
            drops["task_audit_failed"] += 1
            continue
        verdict, _ = verify_answer(task, e.candidate, mode, proposer="curation_recheck")
        if verdict != "verified":
            drops["recheck_failed"] += 1
            continue
        if task.split != "train":
            drops["not_train_split"] += 1
            continue
        if task.sid in blocked_sids:
            drops["decontaminated"] += 1
            continue
        ex = TrainExample(task, e.candidate, e.id, e.origin)
        cur = best.get(task.sid)
        if cur is None:
            best[task.sid] = ex
        else:
            drops["duplicate_sid"] += 1
            if prefer_model_origin and cur.origin == "programmatic_gold" and ex.origin != "programmatic_gold":
                best[task.sid] = ex
    cells: Dict[Tuple[str, int], int] = defaultdict(int)
    out: List[TrainExample] = []
    for ex in sorted(best.values(), key=lambda x: x.experience_id):
        c = (ex.task.family, ex.task.level)
        if cells[c] >= cap_per_cell:
            drops["cell_cap"] += 1
            continue
        cells[c] += 1
        out.append(ex)
    return out, dict(drops, kept=len(out))


def mix_with_replay(new: Sequence[TrainExample], replay: Sequence[TrainExample], n: int, replay_share: float,
                    rng: random.Random) -> List[TrainExample]:
    """Deterministic batch plan: replay_share of items from the replay pool, the rest from new data."""
    if not 0.0 <= replay_share < 1.0:
        raise ValueError("replay_share must be in [0, 1)")
    if not new:
        raise ValueError("no new curated examples")
    out = []
    for _ in range(n):
        use_replay = bool(replay) and rng.random() < replay_share
        pool = replay if use_replay else new
        out.append(pool[rng.randrange(len(pool))])
    return out

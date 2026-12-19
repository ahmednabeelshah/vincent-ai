"""One iteration of the unified closed loop. Every stage is an injected callable so the same orchestration runs
on the stand-in model, the scripted fixtures (public CI) and, behind the private broker, the actual backend.

 1 generate     -> AnswerCorrector (greedy attempt)
 2 verify       -> independent multi-checker verification (verification.py)
 3 correct      -> backtrack-and-resample, then programmatic gold (correction.py)
 4 isolate      -> code corrections only through selfmod.SelfModGuard, never applied here
 5 store        -> ExperienceStore (verified file vs quarantine)
 6 curate       -> audited, decontaminated, replay-mixed examples (curate.py)
 7 train        -> train_fn(examples) returns a candidate handle (private, never the incumbent)
 8 evaluate     -> eval_fn(handle) -> EvalReceipt for candidate, incumbent and compute-matched control
 9 promote      -> PromotionGate; research-incumbent only, production pointer untouched
10 schedule     -> a Receipt for the shared research state so the existing scheduler can continue
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

from vincent.learning_core import tasks as T
from .correction import AnswerCorrector, GenerateFn
from .curate import TrainExample, curate, mix_with_replay
from .promotion import EvalReceipt, PromotionGate
from .provenance import ExperienceStore
from .queue_bridge import Hypothesis, Receipt, SharedResearchState


@dataclass
class IterationReport:
    attempted: int
    solved_by: Dict[str, int]
    store_stats: Dict[str, int]
    curation: Dict[str, int]
    decision: dict
    receipt: Receipt


def run_iteration(*, store: ExperienceStore, state: SharedResearchState, hypothesis: Hypothesis,
                  tasks: Sequence[T.Task], generate: GenerateFn,
                  train_fn: Callable[[List[TrainExample]], object],
                  eval_fn: Callable[[object, str], EvalReceipt],
                  blocked_sids: set, replay: Sequence[TrainExample] = (), mode: str = "scratch2",
                  lineage: str = "none", n_train_items: int = 256, replay_share: float = 0.3, seed: int = 0,
                  evidence_class: str = "stand_in", gate: PromotionGate = PromotionGate(),
                  allow_gold: bool = True) -> IterationReport:
    if not state.admit(hypothesis):
        raise RuntimeError("duplicate experiment: this identity already has a terminal decision")
    corrector = AnswerCorrector(store, generate, mode=mode, lineage=lineage, allow_gold=allow_gold)
    solved: Dict[str, int] = {}
    for t in tasks:
        o = corrector.run(t)
        solved[o.solved_by] = solved.get(o.solved_by, 0) + 1
    examples, cur = curate(store, mode=mode, blocked_sids=blocked_sids)
    if not examples:
        r = Receipt(hypothesis.experiment_id, hypothesis.system, hypothesis.name, hypothesis.config_hash,
                    hypothesis.parent_checkpoint, hypothesis.execution, evidence_class, "blocked",
                    reasons=["no eligible verified experiences after curation"])
        state.record(r)
        return IterationReport(len(tasks), solved, store.stats(), cur, {"decision": "blocked"}, r)
    plan = mix_with_replay(examples, list(replay), n_train_items, replay_share, random.Random(seed))
    handle = train_fn(plan)
    cand, inc, ctl = eval_fn(handle, "candidate"), eval_fn(handle, "incumbent"), eval_fn(handle, "control")
    cand.train_sids = tuple(sorted({e.task.sid for e in plan}))
    decision = gate.decide(cand, inc, ctl)
    r = Receipt(hypothesis.experiment_id, hypothesis.system, hypothesis.name, hypothesis.config_hash,
                hypothesis.parent_checkpoint, hypothesis.execution, evidence_class,
                decision["decision"], metrics={"candidate": cand.primary, "incumbent": inc.primary, "control": ctl.primary},
                reasons=decision["reasons"], run_id=cand.run_id)
    state.record(r)
    return IterationReport(len(tasks), solved, store.stats(), cur, decision, r)

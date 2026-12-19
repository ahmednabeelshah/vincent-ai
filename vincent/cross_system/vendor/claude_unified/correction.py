# Vendored actual implementation. Source: vincent/unified/correction.py @ research/vincent-unified-intelligence-20261219 (a9b35c24dec679c173beb16079258aed43ee855c).
# Original SHA-256: ac9bac7896652457b729a9780af609549c8498061af1efea0739158b2ebe16fd. Import rewrites: ['from vincent.learning_core import tasks as T -> from vincent.cross_system.vendor.learning_core import tasks as T', 'from vincent.agents.adaptive_repair import -> from vincent.cross_system.vendor.agents.adaptive_repair import'].
"""Closed-loop correction for answers and code, writing every outcome into the experience store.

Answers: greedy attempt -> independent verification -> backtrack-and-resample from the last verified step ->
programmatic gold correction. Code: adaptive_repair under a protected-path allowlist, verified by an
independent callback, returned as a versioned patch proposal (never applied here).
Rejected or unfaithful attempts are quarantined; only verified experiences are trainable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

from vincent.cross_system.vendor.agents.adaptive_repair import Config, Verdict, digest, repair
from vincent.cross_system.vendor.learning_core import tasks as T
from .provenance import Experience, ExperienceStore, sha
from .selfmod import Patch, SelfModGuard
from .verification import answer_experience, first_divergence, gold_experience, process_ok

# generate(task, prefix, attempt_index) -> text ; the model-agnostic hook (stand-in model, 617M backend, or a script)
GenerateFn = Callable[[T.Task, str, int], str]


@dataclass
class AnswerOutcome:
    task_sid: str
    solved_by: str            # greedy | backtrack | gold | none
    attempts: int
    recorded: List[str] = field(default_factory=list)


class AnswerCorrector:
    def __init__(self, store: ExperienceStore, generate: GenerateFn, *, mode: str = "scratch2", lineage: str = "none",
                 max_attempts: int = 3, allow_gold: bool = True, proposer: str = "model"):
        self.store, self.generate, self.mode, self.lineage = store, generate, mode, lineage
        self.max_attempts, self.allow_gold, self.proposer = max_attempts, allow_gold, proposer

    def _record(self, task, text, origin, parent=None, note=""):
        exp = answer_experience(task, text, self.mode, origin=origin, proposer=self.proposer, lineage=self.lineage,
                                parent=parent, note=note)
        return exp, self.store.add(exp)

    def run(self, task: T.Task) -> AnswerOutcome:
        out = AnswerOutcome(task.sid, "none", 0)
        text = self.generate(task, "", 0)
        out.attempts = 1
        exp, eid = self._record(task, text, "model_greedy")
        out.recorded.append(eid)
        if exp.verdict == "verified":
            out.solved_by = "greedy"
            return out
        parent = eid
        for k in range(1, self.max_attempts):
            # Feedback is only "this prefix is verified"; the correct continuation is never revealed.
            cut = first_divergence(task, text, self.mode)
            prefix = text[:cut]
            cand = self.generate(task, prefix, k)
            out.attempts += 1
            if not cand.startswith(prefix):
                cand = prefix + cand
            exp, eid = self._record(task, cand, "model_backtrack", parent=parent)
            out.recorded.append(eid)
            if exp.verdict == "verified":
                out.solved_by = "backtrack"
                return out
            text = cand
        if self.allow_gold:
            g = gold_experience(task, self.mode, lineage=self.lineage, parent=parent)
            out.recorded.append(self.store.add(g))
            out.solved_by = "gold" if g.verdict == "verified" else "none"
        return out


@dataclass(frozen=True)
class CodeOutcome:
    status: str
    patch: Optional[Patch]
    experience_ids: tuple


def correct_code(store: ExperienceStore, backend, snapshot: Dict[str, str], path: str, task: str,
                 verify: Callable[[Dict[str, str]], Verdict], guard: SelfModGuard, *, lineage: str = "none",
                 config: Config = Config(), feedback: bool = True,
                 independent_verify: Optional[Callable[[Dict[str, str]], Verdict]] = None) -> CodeOutcome:
    """Repair with feedback. A candidate becomes a *verified* experience only if two independent verifiers
    (the repair verifier and a second one with different hidden cases) both pass it."""
    guard.check_path(path)
    res = repair(backend, snapshot, path, task, verify, allowed_paths=frozenset([path]), config=config, feedback=feedback)
    ids = []
    for a in res.attempts:
        if a.status != "verified_candidate":
            ids.append(store.add(Experience(
                kind="code", task={"path": path, "task_sha": sha(task)}, candidate=a.candidate_sha or "invalid",
                origin="model_repair", verdict="rejected", verifiers=(), strict=False, model_lineage=lineage,
                note=a.status)))
    if res.status != "verified_candidate":
        return CodeOutcome(res.status, None, tuple(ids))
    view = dict(snapshot)
    view[path] = res.candidate
    second = independent_verify(view) if independent_verify else None
    if second is None or not second.valid() or not second.passed:
        ids.append(store.add(Experience(
            kind="code", task={"path": path, "task_sha": sha(task)}, candidate=digest(res.candidate),
            origin="model_repair", verdict="uncertain", verifiers=(), strict=False, model_lineage=lineage,
            note="passed repair verifier but not the independent verifier")))
        return CodeOutcome("independent_verifier_rejected", None, tuple(ids))
    patch = guard.propose(snapshot, path, res.candidate, task)
    ids.append(store.add(Experience(
        kind="code", task={"path": path, "task_sha": sha(task)}, candidate=res.candidate, origin="model_repair",
        verdict="verified", verifiers=("repair_verifier", "independent_verifier"), strict=True, model_lineage=lineage,
        note=patch.patch_id)))
    return CodeOutcome("verified_patch", patch, tuple(ids))

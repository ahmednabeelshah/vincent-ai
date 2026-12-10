"""Verified response distillation: keep only teacher responses whose final answer an independent verifier accepts.

The verifier never trusts a teacher's own claims. Answer extraction is strict: the graded tail (reasoning markup
removed, see ``vincent.quant.tasks.core.final_segment``) must contain ``ANSWER:`` lines that all agree (distinct
values are a hedge; for training data even repeated equal values are refused by default), and a response that forges a chat turn (a line starting with a role name, or a chat-control
token) is rejected before grading, so injected "ANSWER" lines and spoofed grader turns cannot earn supervision.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from vincent.quant.tasks.core import answer_lines, final_segment

from .provenance import ProvenanceError, TeacherRecord, TeacherRegistry

ROLE_INJECTION = re.compile(r"(?im)^\s*(user|system|assistant|developer|tool)\s*:|<\|(im_start|im_end|start|end|channel|message|return|call)\|>")


@dataclass
class Verdict:
    correct: bool
    extracted: Optional[str]
    error_class: str                  # correct | format | hedge | role_injection | wrong_value | ...
    detail: str = ""


def extract_final_answer(response: str, allow_repeats: bool = False) -> Tuple[Optional[str], str]:
    """(answer, "") or (None, error_class). Training data is held to a stricter contract than grading: by default
    exactly one ANSWER line, because an early injected "ANSWER: <right value>" followed by contradictory working is
    a spoofing pattern that would otherwise teach the student inconsistent reasoning."""
    if not isinstance(response, str) or not response.strip():
        return None, "empty"
    if ROLE_INJECTION.search(response):
        return None, "role_injection"
    text, err = final_segment(response)
    if text is None:
        return None, "format"
    answers = answer_lines(text)
    if not answers:
        return None, "no_answer"
    if len(re.findall(r"ANSWER", text, re.I)) != len(answers):       # an ANSWER marker outside a well-formed line
        return None, "stray_answer_marker"
    if any(not a for a in answers):
        return None, "format"
    if len({_norm(a) for a in answers}) > 1:
        return None, "hedge"
    if len(answers) > 1 and not allow_repeats:
        return None, "multiple_answers"
    return answers[-1], ""


def _norm(a: str) -> str:
    try:
        return str(Fraction(a.replace(",", "").strip()))
    except (ValueError, ZeroDivisionError):
        return a.strip().upper()


def exact_answer_verifier(item: Any, response: str, allow_repeats: bool = False) -> Verdict:
    """Exact match of the strictly-extracted final answer against ``item.answer`` (numbers compared as rationals)."""
    ans, err = extract_final_answer(response, allow_repeats)
    if ans is None:
        return Verdict(False, None, err)
    ok = _norm(ans) == _norm(str(item.answer))
    return Verdict(ok, ans, "correct" if ok else "wrong_value")


def quant_task_verifier(item: Any, response: str) -> Verdict:
    """Grade with the trading-task checker (``vincent.quant.tasks.check``) behind the same injection guard."""
    from vincent.quant.tasks import check
    if ROLE_INJECTION.search(response or ""):
        return Verdict(False, None, "role_injection")
    v = check(item, response)
    return Verdict(bool(v.correct), v.extracted, v.error_class, v.detail)


def as_verdict(v: Any) -> Verdict:
    if isinstance(v, Verdict):
        return v
    if isinstance(v, bool):
        return Verdict(v, None, "correct" if v else "wrong_value")
    return Verdict(bool(getattr(v, "correct")), getattr(v, "extracted", None), getattr(v, "error_class", "unknown"))


@dataclass
class Accepted:
    record: TeacherRecord
    verdict: Verdict
    weight: float = 1.0


@dataclass
class VerifiedSet:
    accepted: List[Accepted]
    stats: Dict[str, Any]
    unsupervised_items: List[str] = field(default_factory=list)

    def by_item(self) -> Dict[str, List[Accepted]]:
        out: Dict[str, List[Accepted]] = defaultdict(list)
        for a in self.accepted:
            out[a.record.item_id].append(a)
        return dict(out)


def select_verified(records: Iterable[TeacherRecord], items: Dict[str, Any], verifier: Callable[[Any, str], Any],
                    registry: TeacherRegistry, *, rescore: bool = False, router: Any = None, route_mode: str = "fallback",
                    weight_fn: Optional[Callable[[TeacherRecord], float]] = None, max_per_item: Optional[int] = None) -> VerifiedSet:
    """Provenance check -> item binding check -> verifier. Emits supervision only for verified responses.

    ``router`` (a fitted :class:`~.analysis.CapabilityRouter`): ``route_mode="only"`` accepts only the routed
    teacher's responses for each family; ``"fallback"`` prefers them and uses other teachers' verified responses
    only for items where the routed teacher has none."""
    if route_mode not in ("only", "fallback"):
        raise ValueError("route_mode must be 'only' or 'fallback'")
    stats: Counter = Counter()
    prov_rej: Counter = Counter()
    ver_rej: Counter = Counter()
    per_teacher: Dict[str, Counter] = defaultdict(Counter)
    passed: Dict[str, List[Accepted]] = defaultdict(list)
    seen_items = set()
    for r in records:
        stats["records"] += 1
        try:
            registry.validate(r, rescore=rescore)
        except ProvenanceError as e:
            prov_rej[e.reason] += 1
            continue
        tid = r.provenance.teacher_id
        item = items.get(r.item_id)
        if item is None:
            prov_rej["unknown_item"] += 1
            continue
        if r.prompt != item.prompt or r.family != item.family:
            prov_rej["prompt_mismatch"] += 1
            continue
        seen_items.add(r.item_id)
        v = as_verdict(verifier(item, r.response))
        per_teacher[tid]["verified" if v.correct else "rejected"] += 1
        if not v.correct:
            ver_rej[v.error_class] += 1
            continue
        passed[r.item_id].append(Accepted(r, v, float(weight_fn(r)) if weight_fn else 1.0))
    accepted: List[Accepted] = []
    routed_used = Counter()
    for iid in sorted(passed):
        cands = passed[iid]
        fam = items[iid].family
        if router is not None:
            best = router.route(fam)
            routed = [a for a in cands if a.record.provenance.teacher_id == best]
            if route_mode == "only" or routed:
                stats["dropped_by_routing"] += len(cands) - len(routed)
                cands = routed
            routed_used["routed" if routed else "fallback"] += 1 if cands else 0
        uniq, seen_resp = [], set()
        for a in sorted(cands, key=lambda a: (-a.weight, -a.record.mean_logprob, a.record.provenance.teacher_id, a.record.sample_index)):
            if a.record.response in seen_resp:
                stats["duplicates_dropped"] += 1
                continue
            seen_resp.add(a.record.response)
            uniq.append(a)
        accepted.extend(uniq[:max_per_item] if max_per_item else uniq)
    supervised = {a.record.item_id for a in accepted}
    unsupervised = sorted(seen_items - supervised)
    out = {
        "records": stats["records"], "accepted": len(accepted),
        "provenance_rejected": dict(prov_rej), "verifier_rejected": dict(ver_rej),
        "duplicates_dropped": stats["duplicates_dropped"], "dropped_by_routing": stats["dropped_by_routing"],
        "items_with_valid_records": len(seen_items), "items_supervised": len(supervised),
        "items_unsupervised": len(unsupervised),
        "items_all_teachers_wrong": len(seen_items - set(passed)),
        "per_teacher": {t: {"verified": c["verified"], "rejected": c["rejected"],
                            "acceptance_rate": c["verified"] / max(1, c["verified"] + c["rejected"])}
                        for t, c in sorted(per_teacher.items())},
        "routing": dict(routed_used),
    }
    return VerifiedSet(accepted, out, unsupervised)

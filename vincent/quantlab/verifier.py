"""Verifier: reply grading with abstention handling, and independent re-verification of generated items.

Grading (:func:`verify_reply`) reuses the exact-rational checker of :mod:`vincent.quant.tasks.core` (``ANSWER:``
line parsing, ``<think>`` stripping, hedge detection, tolerance against the unrounded exact value) and adds:

* abstention items (``meta.kind == "abstain"``): correct iff the final answer is an abstention token
  (``INSUFFICIENT`` or a synonym); any number or other label is ``wrong_value``;
* computable items: an abstention token is graded ``abstain`` (never correct).

Re-verification (:func:`reverify`) never trusts the stored answer: it decodes ``meta.params``, recomputes the value
with the variant's *independent* solver (``alt``; float / alternative exact derivation), checks it agrees with the
primary solver within ``alt_tol``, that the stored answer is within tolerance of that value, that the stored
reference passes the checker, and kind-specific facts (counterfactual change of exactly one input, planted error
value reproduced by its wrong formula, adversarial answer unchanged, abstention reason re-executed).
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple

from ..quant.tasks.core import (ABSTAIN_WORDS, Verdict, agree, answer_lines, check, final_segment, norm_label)
from .abstain import decode_params, verify_abstention
from .base import ABSTAIN_LABEL, Item
from .families import variants
from .infra import ERROR_TYPES, answer_str, hard_negatives

ABSTAIN_TOKENS = frozenset(ABSTAIN_WORDS | {ABSTAIN_LABEL, "INSUFFICIENT_INPUTS", "CONTRADICTORY", "UNDEFINED",
                                            "NOT_DETERMINED", "INDETERMINATE"})


def parse_answer(reply: str) -> Tuple[Optional[str], str]:
    """(last ANSWER value, "") or (None, reason). Distinct values on several ANSWER lines are a hedge."""
    text, err = final_segment(reply)
    if text is None:
        return None, err
    ans = answer_lines(text)
    if not ans:
        return None, "no ANSWER line"
    if any(not a for a in ans):
        return None, "empty ANSWER line"
    if len({a.strip() for a in ans}) > 1:
        return ans[-1], "several ANSWER lines"
    return ans[-1], ""


def is_abstention(value: Optional[str]) -> bool:
    return value is not None and norm_label(value) in ABSTAIN_TOKENS


def verify_reply(item: Item, reply: str) -> Verdict:
    meta = item.meta or {}
    if meta.get("kind") == "abstain":
        val, err = parse_answer(reply)
        if val is None:
            return Verdict(False, None, "format", err)
        text, _ = final_segment(reply)
        vals = {norm_label(a) for a in answer_lines(text or "")}
        if len(vals) > 1 and not vals <= ABSTAIN_TOKENS:
            return Verdict(False, val, "format", "multiple distinct answers")
        if is_abstention(val):
            return Verdict(True, val, "correct", "abstained on an under-determined / contradictory prompt")
        return Verdict(False, val, "wrong_value", "answered a question that has no unique answer")
    val, err = parse_answer(reply)
    if val is not None and not err and is_abstention(val) and norm_label(val) not in \
            {norm_label(x) for x in meta.get("labels") or []}:
        return Verdict(False, val, "abstain", "abstained although the inputs determine the answer")
    return check(item, reply)


def item_from_row(row: Dict[str, Any]) -> Item:
    """Rebuild the gradable item from a chat row of the built dataset."""
    m = row["meta"]
    user = next(x["content"] for x in row["messages"] if x["role"] == "user")
    asst = next(x["content"] for x in row["messages"] if x["role"] == "assistant")
    return Item(id=m["id"], family=m["family"], split=m["split"], prompt=user, answer=m["answer"],
                answer_kind=m["answer_kind"], tolerance=m.get("tolerance"), meta=m, reference=asst)


# ------------------------------------------------------------------ independent re-verification
def _target(item: Item) -> Fraction:
    return Fraction(item.meta["exact"]) if item.meta.get("exact") is not None else Fraction(item.answer)


def _numeric_consistent(item: Item, alt: Any, alt_tol: Optional[str]) -> Tuple[bool, str]:
    """The independent value agrees with the stored exact value (within ``alt_tol`` when it is an approximation of
    an irrational / float-computed quantity) and the stored answer is within the item tolerance of that value."""
    a = Fraction(alt)
    t = _target(item)
    tol = Fraction(alt_tol) if alt_tol else Fraction(0)
    slack = tol * max(1, abs(t))
    if abs(a - t) > slack:
        return False, f"independent value {float(a)} disagrees with exact {float(t)}"
    if item.tolerance and abs(Fraction(item.answer) - a) > Fraction(item.tolerance["abs"]) + slack:
        return False, "stored answer outside tolerance of the independent value"
    if not item.tolerance and abs(Fraction(item.answer) - a) > slack:
        return False, "stored exact answer differs from the independent value"
    return True, ""


def reverify(item: Item) -> Tuple[bool, str]:
    meta = item.meta or {}
    kind = meta.get("kind", "base")
    if not check(item, item.reference).correct:
        return False, "reference fails the checker"
    if kind == "abstain":
        return verify_abstention(item)
    v = variants().get(meta.get("variant"))
    if v is None:
        return False, f"unknown variant {meta.get('variant')!r}"
    p = decode_params(meta.get("params") or {})
    try:
        if not v.valid(p):
            return False, "parameters violate the variant's constraints"
        sol = v.solve(p)
        alt = v.alt(p)
    except Exception as e:                                   # noqa: BLE001 - report, never crash the audit
        return False, f"recompute failed: {type(e).__name__}: {e}"
    if not agree(sol, alt):
        return False, "primary and independent solvers disagree"
    if kind == "error_detect":
        pe = meta.get("planted_error") or {}
        if item.answer not in ERROR_TYPES or pe.get("error_type") != item.answer:
            return False, "error label mismatch"
        if pe.get("correct_answer") != sol.answer:
            return False, "recorded correct answer differs from the recomputation"
        base = Item(id="x", family=item.family, split=item.split, prompt="", answer=sol.answer, answer_kind=sol.kind,
                    tolerance=sol.tolerance, meta={"exact": sol.exact, "unit": sol.unit} if sol.exact else {"unit": sol.unit})
        negs = {n["answer"]: n["error_type"] for n in hard_negatives(base, v, p, sol)}
        if negs.get(pe.get("draft_answer")) != item.answer:
            return False, "planted value is not reproduced by the labelled wrong formula"
        if check(base, f"ANSWER: {pe.get('draft_answer')}").correct:
            return False, "planted draft answer would be graded correct"
        return True, "planted error reproduced"
    if sol.answer != item.answer:
        if not (sol.kind != "label" and _numeric_consistent(item, alt, sol.alt_tol)[0]):
            return False, f"recomputed answer {sol.answer} != stored {item.answer}"
    if sol.kind == "label":
        if norm_label(str(alt)) != norm_label(item.answer):
            return False, "independent label differs"
    else:
        ok, why = _numeric_consistent(item, alt, sol.alt_tol)
        if not ok:
            return False, why
    if kind == "counterfactual":
        cf = meta.get("counterfactual") or {}
        bp = decode_params(cf.get("base_params") or {})
        diff = [k for k in set(bp) | set(p) if bp.get(k) != p.get(k)]
        if diff != [cf.get("changed")]:
            return False, f"counterfactual changes {diff}, recorded {cf.get('changed')}"
        if v.solve(bp).answer != cf.get("base_answer"):
            return False, "base scenario answer not reproduced"
    for n in meta.get("hard_negatives") or []:
        if verify_reply(item, f"ANSWER: {n['answer']}").correct:
            return False, f"hard negative {n['answer']} is graded correct"
    return True, "independent recomputation agrees"


__all__ = ["ABSTAIN_TOKENS", "is_abstention", "item_from_row", "parse_answer", "reverify", "verify_reply"]

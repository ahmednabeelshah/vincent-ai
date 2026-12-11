"""Data infrastructure on top of the generator families.

* :func:`hard_negatives` -- plausible wrong answers, each tagged with its specific error type, computed by a
  wrong-but-plausible formula (variant ``neg`` hooks) plus generic sign / unit-scale slips; every negative is
  confirmed to FAIL the checker.
* :func:`counterfactual` -- the same scenario with exactly one input changed and the answer recomputed (and
  re-cross-checked by the independent solver).
* :func:`error_detection` -- a draft solution whose final value carries one planted, labelled error; the task is to
  name the error type (the reference also gives the corrected value).
* :func:`self_correction` -- a draft (wrong with a planted error, or correct) to be checked and, if needed, fixed;
  the answer is the correct value.
* :func:`adversarial` -- irrelevant distractor numbers or misleading framing (a confident wrong claim); the answer
  is unchanged.
* :func:`curriculum_order` -- difficulty-ascending ordering with deterministic interleaving.
Abstention items live in :mod:`vincent.quantlab.abstain`.
"""
from __future__ import annotations

import hashlib
import random
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..quant.tasks.core import _jsonable, agree, check, gold_places, norm_label
from .base import (ABSTAIN_HINT, INSTRUCTIONS, Item, QLFamily, QLVariant, Solution, band_split, dec_places, fmt,
                   show)

ERROR_TYPES: Dict[str, str] = {
    "SIGN_ERROR": "correct magnitude but wrong sign or wrong direction/side",
    "UNIT_SCALE": "off by a unit conversion (fraction vs. percent vs. bps, hours vs. minutes)",
    "ANNUALIZATION_ERROR": "wrong time scaling (missing or wrong sqrt-time / periods-per-year factor)",
    "OFF_BY_ONE": "wrong count: n vs. n - 1, one lag or one level too many or too few, strict vs. non-strict bound",
    "MISSING_TERM": "a required term, factor or adjustment omitted",
    "INVERTED_RATIO": "numerator and denominator, or the two legs/weights, swapped",
    "COMPLEMENT_ERROR": "reported the probability of the complementary event",
    "COMPOUNDING_ERROR": "arithmetic instead of geometric compounding (or vice versa)",
    "WRONG_FORMULA": "a different, inapplicable formula or convention used",
}
GENERIC_STEP = {"SIGN_ERROR": "Sign flipped in the final combination.",
                "UNIT_SCALE": "Unit conversion slipped by a factor of 100."}
DERIVED_KINDS = ("counterfactual", "error_detect", "self_correct", "adversarial")


def _h(*parts: Any) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def answer_str(value: Fraction, item: Item) -> str:
    """Format a candidate value like the gold answer (same decimals when the gold is rounded)."""
    if item.tolerance:
        return fmt(value, gold_places(item.answer))
    d = dec_places(value)
    return fmt(value) if d <= 6 else fmt(value, max(4, gold_places(item.answer)))


def _numeric_exact(item: Item) -> Fraction:
    return Fraction(item.meta["exact"]) if item.meta.get("exact") is not None else Fraction(item.answer)


def hard_negatives(item: Item, v: QLVariant, p: Dict[str, Any], sol: Solution) -> List[Dict[str, Any]]:
    """[{"answer", "error_type", "planted_step"}] -- distinct wrong answers that the checker rejects."""
    out: List[Dict[str, Any]] = []
    if item.answer_kind == "label":
        gold = norm_label(item.answer)
        opp = {norm_label(k): norm_label(x) for k, x in (item.meta.get("opposites") or {}).items()}
        for lab in item.meta.get("labels") or []:
            if norm_label(lab) == gold:
                continue
            et = "SIGN_ERROR" if opp.get(gold) == norm_label(lab) else "WRONG_FORMULA"
            out.append({"answer": lab, "error_type": et, "planted_step": f"Concluded {lab}."})
        return out
    raw: Dict[str, Any] = {}
    for k, val in (v.neg(p, sol) or {}).items():
        if val is None:
            continue
        raw[k] = val if isinstance(val, tuple) else (val, "")
    x = _numeric_exact(item)
    if x != 0 and "SIGN_ERROR" not in raw and not getattr(v, "nonneg", False):
        raw["SIGN_ERROR"] = (-x, GENERIC_STEP["SIGN_ERROR"])
    if item.meta.get("unit") in ("%", "bps") and "UNIT_SCALE" not in raw and x != 0:
        raw["UNIT_SCALE"] = (x / 100, GENERIC_STEP["UNIT_SCALE"])
    seen = {item.answer}
    for et, (val, step) in raw.items():
        try:
            s = answer_str(Fraction(val), item)
        except (TypeError, ValueError, ZeroDivisionError):
            continue
        if s in seen or s.lstrip("-") in ("0", "0.0", "0.00", "0.000", "0.0000"):
            continue
        if check(item, f"ANSWER: {s}").correct:
            continue
        seen.add(s)
        out.append({"answer": s, "error_type": et, "planted_step": step or "", "value": Fraction(val)})
    return out


def _strip_value(negs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [{k: v for k, v in n.items() if k != "value"} for n in negs]


def _draft_steps(sol: Solution) -> List[str]:
    steps = list(sol.steps)
    if steps and steps[-1].startswith("Rounded to"):
        steps = steps[:-1]
    return steps[:-1]


def _instr(rng: random.Random, split: str, labels: Optional[Sequence[str]] = None, hint: bool = False) -> str:
    s = (ABSTAIN_HINT + " " if hint else "") + rng.choice(INSTRUCTIONS[split])
    if labels:
        s += f" Allowed labels: {', '.join(labels)}. Use exactly one of the allowed labels as <value>."
    return s


def _derived_item(fam: QLFamily, v: QLVariant, p: Dict[str, Any], split: str, *, kind: str, prompt: str,
                  answer: str, answer_kind: str, tolerance, steps: List[str], meta_extra: Dict[str, Any],
                  base: Item, difficulty: int, labels: Optional[Sequence[str]] = None) -> Item:
    from ..quant.tasks.core import reference_text
    meta = {k: val for k, val in base.meta.items() if k not in ("labels", "opposites", "confusions")}
    if answer_kind == base.answer_kind and answer == base.answer:
        for k in ("labels", "opposites", "confusions"):
            if k in base.meta:
                meta[k] = base.meta[k]
    if labels:
        meta["labels"] = list(labels)
    if answer_kind == "label":
        meta.pop("unit", None)
        meta.pop("exact", None)
    meta.update({"kind": kind, "difficulty": int(max(1, min(5, difficulty))),
                 "params": _jsonable({k: x for k, x in p.items() if not k.startswith("_")})})
    meta.update(meta_extra)
    h = hashlib.sha256((v.name + "|" + kind + "\n" + prompt).encode()).hexdigest()[:12]
    item = Item(id=f"ql1-{split[:2]}-{kind}-{v.name}-{h}", family=fam.name, split=split, prompt=prompt, answer=answer,
                answer_kind=answer_kind, tolerance=tolerance, meta=meta, reference=reference_text(steps, answer))
    verdict = check(item, item.reference)
    if not verdict.correct:
        raise AssertionError(f"{kind}/{v.name}: reference fails checker: {verdict}")
    return item


# ------------------------------------------------------------------ counterfactuals
def _bump(old: Any, rng: random.Random) -> Any:
    if isinstance(old, int):
        return old + rng.choice([-3, -2, -1, 1, 2, 3])
    d = min(6, dec_places(old))
    if old == 0:
        return Fraction(rng.choice([-1, 1]) * rng.randint(1, 50), 10 ** max(d, 2))
    f = rng.uniform(0.6, 0.9) if rng.random() < 0.5 else rng.uniform(1.1, 1.5)
    if rng.random() < 0.25:
        f = -f
    return Fraction(f"{float(old) * f:.{d}f}")


def perturb(v: QLVariant, p: Dict[str, Any], sol: Solution, rng: random.Random, split: str,
            tries: int = 40) -> Optional[Tuple[Dict[str, Any], Solution, str, str]]:
    """Change ONE input (a scalar ``key`` or one element of a list ``key[]``), re-solve, re-check independently.
    Returns (new params, new solution, changed key, human description) or None."""
    keys = [k for k in v.cf_keys if k.rstrip("[]") in p]
    if not keys:
        return None
    bands = v.band_params()
    for _ in range(tries):
        key = rng.choice(keys)
        p2 = dict(p)
        if key.endswith("[]"):
            name = key[:-2]
            lst = list(p[name])
            i = rng.randrange(len(lst))
            old, new = lst[i], _bump(lst[i], rng)
            if isinstance(old, Fraction) and not isinstance(new, Fraction):
                continue
            if not isinstance(old, (int, Fraction)) or isinstance(old, bool) or new == old:
                continue
            lst[i] = new
            p2[name] = lst
            desc = f"value #{i + 1} of {name}: {_shown(old)} → {_shown(new)}"
            changed = name
        else:
            old = p[key]
            if isinstance(old, bool) or not isinstance(old, (int, Fraction)):
                continue
            new = _bump(old, rng)
            if isinstance(old, Fraction) and new < 0 < old:
                new = -new
            if new == old:
                continue
            if key in bands and band_split(new, *bands[key]) != split:
                continue
            p2[key] = new
            desc = f"{key}: {_shown(old)} → {_shown(new)}"
            changed = key
        try:
            if not v.valid(p2):
                continue
            sol2 = v.solve(p2)
            if not v.accept(p2, sol2):
                continue
        except (ValueError, ZeroDivisionError, StopIteration, KeyError, IndexError):
            continue
        if not agree(sol2, v.alt(p2)):
            raise AssertionError(f"{v.name}: counterfactual solvers disagree for {p2}")
        if sol2.answer == sol.answer:
            continue
        return p2, sol2, changed, desc
    return None


def _shown(x: Any) -> str:
    return fmt(x) if isinstance(x, Fraction) else str(x)


def counterfactual(fam: QLFamily, rng: random.Random, split: str, variant: Optional[str] = None) -> Optional[Item]:
    base, v, p, sol = fam.generate_full(rng, split, variant)
    res = perturb(v, p, sol, rng, split)
    if res is None:
        return None
    p2, sol2, key, desc = res
    tid = base.meta["template"]
    body_a, body_b = fam.body(v, p, tid), fam.body(v, p2, tid)
    prompt = (f"Scenario A: {body_a}\nThe answer to scenario A is {sol.answer}.\n\n"
              f"Scenario B is identical except that exactly one input differs: {body_b}\n\n"
              f"Solve scenario B. " + _instr(rng, split, sol2.labels if sol2.kind == "label" else None))
    steps = [f"Only one input changes from A to B ({desc}); everything else is identical."]
    steps += list(sol2.steps)
    steps.append(f"Scenario A gave {sol.answer}; scenario B gives {sol2.answer}.")
    item2 = fam.make_item(v, p2, sol2, rng, split, tid=tid)       # plain B item: carries B's meta (exact, unit...)
    meta_extra = {"counterfactual": {"changed": key, "change": desc,
                                     "base_params": _jsonable(p), "base_answer": sol.answer},
                  "exact": item2.meta.get("exact"), "unit": item2.meta.get("unit")}
    meta_extra = {k: x for k, x in meta_extra.items() if x is not None}
    it = _derived_item(fam, v, p2, split, kind="counterfactual", prompt=prompt, answer=sol2.answer,
                       answer_kind=sol2.kind, tolerance=sol2.tolerance, steps=steps, meta_extra=meta_extra, base=item2,
                       difficulty=item2.meta["difficulty"] + 1, labels=sol2.labels)
    it.meta["hard_negatives"] = _strip_value(hard_negatives(it, v, p2, sol2))
    return it


# ------------------------------------------------------------------ error detection / self-correction
def _with_negs(fam: QLFamily, rng: random.Random, split: str, variant: Optional[str], numeric_only: bool):
    for _ in range(30):
        base, v, p, sol = fam.generate_full(rng, split, variant)
        if numeric_only and base.answer_kind == "label":
            continue
        negs = [n for n in hard_negatives(base, v, p, sol) if not numeric_only or n["error_type"] in ERROR_TYPES]
        if negs:
            return base, v, p, sol, negs
    return None


def _draft_text(sol: Solution, final: str) -> str:
    steps = _draft_steps(sol) + [f"Therefore the result is {final}."]
    return "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))


def error_detection(fam: QLFamily, rng: random.Random, split: str, variant: Optional[str] = None) -> Optional[Item]:
    got = _with_negs(fam, rng, split, variant, numeric_only=True)
    if got is None:
        return None
    base, v, p, sol, negs = got
    neg = rng.choice(negs)
    labels = list(ERROR_TYPES)
    tid = base.meta["template"]
    defs = "\n".join(f"- {k}: {d}" for k, d in ERROR_TYPES.items())
    prompt = (f"Problem:\n{fam.body(v, p, tid)}\n\nDraft solution:\n{_draft_text(sol, neg['answer'])}\n\n"
              f"The draft's final result is wrong because of exactly one error. Error types:\n{defs}\n\n"
              "Recompute the result, then classify the draft's error. " + _instr(rng, split, labels))
    steps = ["Recompute from the inputs:"] + list(sol.steps)
    steps.append(f"Correct result: {sol.answer}; the draft reports {neg['answer']}.")
    if neg["planted_step"]:
        steps.append(f"The draft's value is reproduced by this mistake: {neg['planted_step']}")
    steps.append(f"Error type: {neg['error_type']}.")
    extra = {"planted_error": {"error_type": neg["error_type"], "draft_answer": neg["answer"],
                               "correct_answer": sol.answer, "planted_step": neg["planted_step"]}}
    return _derived_item(fam, v, p, split, kind="error_detect", prompt=prompt, answer=neg["error_type"],
                         answer_kind="label", tolerance=None, steps=steps, meta_extra=extra, base=base,
                         difficulty=base.meta["difficulty"] + 1, labels=labels)


def self_correction(fam: QLFamily, rng: random.Random, split: str, variant: Optional[str] = None,
                    p_wrong: float = 0.7) -> Optional[Item]:
    got = _with_negs(fam, rng, split, variant, numeric_only=False)
    if got is None:
        return None
    base, v, p, sol, negs = got
    wrong = rng.random() < p_wrong
    neg = rng.choice(negs) if wrong else None
    tid = base.meta["template"]
    draft = _draft_text(sol, neg["answer"] if neg else sol.answer) if sol.kind != "label" else \
        "\n".join(f"{i}. {s}" for i, s in enumerate(list(sol.steps[:-1]) + [f"Therefore: {neg['answer'] if neg else sol.answer}."], 1))
    prompt = (f"Problem:\n{fam.body(v, p, tid)}\n\nYour earlier draft:\n{draft}\n\n"
              "Check the draft independently. If it is wrong, correct it; if it is right, confirm it. Give the final "
              "(corrected or confirmed) result. " + _instr(rng, split, sol.labels if sol.kind == "label" else None))
    steps = ["Re-derive from the inputs:"] + list(sol.steps)
    if neg:
        steps.append(f"The draft's result {neg['answer']} is wrong" +
                     (f" ({neg['error_type']}: {neg['planted_step']})" if neg["planted_step"] else f" ({neg['error_type']})") +
                     f"; corrected result: {sol.answer}.")
    else:
        steps.append(f"The draft's result {sol.answer} is confirmed.")
    extra = {"draft": {"correct": not wrong, "draft_answer": neg["answer"] if neg else sol.answer,
                       "error_type": neg["error_type"] if neg else None}}
    it = _derived_item(fam, v, p, split, kind="self_correct", prompt=prompt, answer=sol.answer, answer_kind=sol.kind,
                       tolerance=sol.tolerance, steps=steps, meta_extra=extra, base=base,
                       difficulty=base.meta["difficulty"] + 1)
    it.meta["hard_negatives"] = _strip_value(negs)
    return it


# ------------------------------------------------------------------ adversarial
DISTRACTORS = (
    ("For context, another pair on the same venue traded {big} USDT over the last 24 hours.", "the other pair's 24h volume"),
    ("The desk's previous ticket number was {id}.", "the ticket number"),
    ("The account was opened {d} days ago and has {k} API keys configured.", "the account age and API-key count"),
    ("Earlier today the exchange's API latency was measured at {ms} ms.", "the API latency"),
    ("An unrelated equity index moved {x}% yesterday.", "the unrelated index move"),
    ("The analyst's previous estimate for a different asset was {x}.", "the estimate for a different asset"),
    ("The venue lists {k} perpetual contracts and charges a {x} USDT withdrawal fee.", "the venue's listing count and withdrawal fee"),
)
MISLEADING = (
    "A colleague is confident the answer is {neg}.",
    "The answer is obviously {neg}; just confirm it.",
    "A quick spreadsheet check gave {neg}, so you may want to start from that.",
    "Most traders would say {neg} here.",
)


def adversarial(fam: QLFamily, rng: random.Random, split: str, variant: Optional[str] = None) -> Optional[Item]:
    base, v, p, sol = fam.generate_full(rng, split, variant)
    negs = hard_negatives(base, v, p, sol)
    tid = base.meta["template"]
    body = fam.body(v, p, tid)
    mode = "misleading" if negs and rng.random() < 0.45 else "distractor"
    if mode == "distractor":
        tmpl, what = rng.choice(DISTRACTORS)
        text = tmpl.format(big=f"{rng.randint(10 ** 5, 10 ** 9):,}".replace(",", ""), id=rng.randint(10 ** 5, 10 ** 7),
                           d=rng.randint(3, 2000), k=rng.randint(2, 400), ms=rng.randint(5, 900),
                           x=fmt(Fraction(rng.randint(-999, 999), 100)))
        steps = [f"Note: {what} is irrelevant to this calculation and is ignored."] + list(sol.steps)
        extra = {"adversarial": {"mode": mode, "text": text}}
    else:
        neg = rng.choice(negs)
        text = rng.choice(MISLEADING).format(neg=neg["answer"])
        steps = [f"The suggested value {neg['answer']} is not taken on trust; recompute from the inputs."] + list(sol.steps)
        steps.append(f"The suggested {neg['answer']} is wrong ({neg['error_type']}).")
        extra = {"adversarial": {"mode": mode, "text": text, "claimed": neg["answer"], "claimed_error": neg["error_type"]}}
    body2 = (text + " " + body) if rng.random() < 0.5 else (body + " " + text)
    prompt = body2 + "\n\n" + _instr(rng, split, sol.labels if sol.kind == "label" else None)
    it = _derived_item(fam, v, p, split, kind="adversarial", prompt=prompt, answer=sol.answer, answer_kind=sol.kind,
                       tolerance=sol.tolerance, steps=steps, meta_extra=extra, base=base,
                       difficulty=base.meta["difficulty"] + 1)
    it.meta["hard_negatives"] = _strip_value(negs)
    return it


def base_item(fam: QLFamily, rng: random.Random, split: str, variant: Optional[str] = None,
              hint: bool = False) -> Item:
    """A plain item; with ``hint`` the abstention instruction is included (the answer is still computable)."""
    base, v, p, sol = fam.generate_full(rng, split, variant)
    if hint:
        body = fam.body(v, p, base.meta["template"])
        prompt = body + "\n\n" + _instr(rng, split, sol.labels if sol.kind == "label" else None, hint=True)
        it = _derived_item(fam, v, p, split, kind="base", prompt=prompt, answer=sol.answer, answer_kind=sol.kind,
                           tolerance=sol.tolerance, steps=list(sol.steps), meta_extra={"abstain_hint": True},
                           base=base, difficulty=base.meta["difficulty"])
    else:
        it = base
    it.meta["hard_negatives"] = _strip_value(hard_negatives(it, v, p, sol))
    return it


GENERATORS = {"base": base_item, "counterfactual": counterfactual, "error_detect": error_detection,
              "self_correct": self_correction, "adversarial": adversarial}


# ------------------------------------------------------------------ curriculum
KIND_RANK = {"base": 0, "adversarial": 1, "counterfactual": 2, "self_correct": 3, "error_detect": 4, "abstain": 2}


def curriculum_order(rows: Sequence[Dict[str, Any]], seed: int = 0) -> List[Dict[str, Any]]:
    """Ascending difficulty; within a level, derived kinds after plain ones in a deterministic interleaving
    (hash of id and seed) so that families are mixed rather than blocked."""
    def key(r):
        m = r["meta"]
        return (int(m.get("difficulty", 3)), KIND_RANK.get(m.get("kind", "base"), 0) > 1, _h(seed, m.get("id")))
    out = sorted(rows, key=key)
    for i, r in enumerate(out):
        r["meta"]["curriculum_rank"] = i
    return out


__all__ = ["DERIVED_KINDS", "ERROR_TYPES", "GENERATORS", "adversarial", "answer_str", "base_item", "counterfactual",
           "curriculum_order", "error_detection", "hard_negatives", "perturb", "self_correction"]

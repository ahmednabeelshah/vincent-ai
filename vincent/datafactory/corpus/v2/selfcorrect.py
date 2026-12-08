"""Self-correction items: problem + a flawed attempt + verifier feedback -> corrected, verified answer.

The flawed attempt is built from a typed error (off-by-one, sign slip, doubled term, unit slip x1000, suboptimal or
truncated plan, one flipped assignment / rotated arrangement). The build requires that the flawed attempt FAILS the
item's verifier (``check_reply``) and that the corrected reference passes it; the feedback string is derived from the
error class only (it never reveals the gold answer). ``structure`` = base structure + error type.
"""
from __future__ import annotations

import json
import random
from fractions import Fraction
from typing import Any, Dict

from . import logic, math_adv, planning, science
from .common import fr, pick

BASES = (("math", math_adv.number_theory), ("math", math_adv.combinatorics), ("math", math_adv.linear_algebra),
         ("math", math_adv.probability), ("math", math_adv.calculus), ("sci", science.physics), ("sci", science.chemistry),
         ("logic", logic.sat), ("logic", logic.seating), ("plan", planning.sliding), ("plan", planning.lights), ("plan", planning.hanoi))

FEEDBACK = {
    "off_by_one": "REJECTED: the final answer does not match the verified result (the computation is close, check boundary cases).",
    "sign": "REJECTED: the final answer does not match the verified result (check signs).",
    "doubled": "REJECTED: the final answer does not match the verified result (a quantity appears to be counted twice).",
    "unit_x1000": "REJECTED: the number is off by a factor consistent with a unit-conversion error.",
    "suboptimal": "REJECTED: the plan reaches the goal but is not of minimum length.",
    "truncated": "REJECTED: the plan does not reach the goal.",
    "one_wrong": "REJECTED: the assignment violates at least one constraint.",
}


def _flaw(kind: str, v: Dict[str, Any], rng: random.Random):
    """(error type, flawed final-answer line) for the base item's verifier."""
    if kind == "math":
        g = Fraction(v["answer"])
        et = pick(rng, ["off_by_one", "sign", "doubled"] if g != 0 else ["off_by_one"])
        w = {"off_by_one": g + pick(rng, [1, -1]), "sign": -g, "doubled": 2 * g}[et]
        return et, f"Therefore the answer is \\boxed{{{fr(w)}}}."
    if kind == "sci":
        g = Fraction(v["answer"])
        et = pick(rng, ["unit_x1000", "doubled"])
        w = g * (1000 if et == "unit_x1000" else 2)
        return et, f"Final answer: {float(w):.8g} {v['unit']}"
    if kind == "logic":
        a = v["answer"]
        if a == "UNSAT":
            return "one_wrong", "Final answer: " + json.dumps({"p": True, "q": True})
        if isinstance(a, dict):
            k = sorted(a)[rng.randrange(len(a))]
            return "one_wrong", "Final answer: " + json.dumps({**a, k: not a[k]})
        return "one_wrong", "Final answer: " + json.dumps(a[1:] + a[:1])
    a, d = v["answer"], v["domain"]
    if a == "impossible":
        return "truncated", 'Final answer: "LR"'
    et = pick(rng, ["suboptimal", "truncated"])
    if et == "truncated":
        return et, "Final answer: " + json.dumps(a[:-1])
    if d == "slide":
        inv = {"U": "D", "D": "U", "L": "R", "R": "L"}
        from .oracles import slide_simulate
        p = next((m + inv[m] + a for m in "UDLR" if slide_simulate(v["start"], v["goal"], v["w"], m + inv[m] + a)), None)
        return ("truncated", "Final answer: " + json.dumps(a[:-1])) if p is None else (et, "Final answer: " + json.dumps(p))
    if d == "hanoi":
        return et, "Final answer: " + json.dumps([a[0], a[0][::-1]] + a)       # a legal detour: move there and back
    return "truncated", "Final answer: " + json.dumps(a[:-1])               # lights: drop one press


def selfcorrect(rng: random.Random, lvl: int, variant: str) -> Dict[str, Any]:
    kind, fn = pick(rng, BASES)
    base = fn(rng, lvl, "base")
    v = base["verifier"]
    et, bad_final = _flaw(kind, v, rng)
    ref = base["reference"]
    body = ref.rsplit("\n", 1)[0]
    attempt = body + "\n" + bad_final
    tid = rng.randrange(2)
    prompt = ([f"{base['prompt']}\n\nA previous attempt:\n---\n{attempt}\n---\nAutomatic verifier feedback: {FEEDBACK[et]}\n"
               f"Identify the mistake and give a corrected solution, following the original answer-format instruction.",
               f"Problem:\n{base['prompt']}\n\nDraft solution submitted earlier:\n<<<\n{attempt}\n>>>\nChecker says: {FEEDBACK[et]}\n"
               f"Repair the solution. Your final answer must follow the format requested in the problem."][tid])
    reference = (f"The earlier attempt was rejected ({et.replace('_', ' ')}). Redoing the work carefully:\n" + ref)
    return {"template": f"selfcorrect.t{tid}", "structure": f"{base['structure']}|{et}", "prompt": prompt, "reference": reference,
            "verifier": v, "flawed_attempt": attempt, "error_type": et,
            "cost": base["cost"], "cost_measure": base["cost_measure"], "oracle": base.get("oracle"),
            "base_template": base["template"]}

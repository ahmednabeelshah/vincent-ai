"""Fresh, contamination-screened V10 evaluation tasks.

Families cover the capabilities the acceptance objectives name: operation
identification, operand extraction, single-step and multistep arithmetic,
trading arithmetic, logic, programming (code tracing) and language. Every
task has an exact, programmatically verified answer. Prompts use templates
and vocabulary that do not appear in ``paired_checkpoint_eval``,
``v8_progressive.training_rows`` or ``v9_retention.traces``. Every prompt is
also screened against a caller-supplied forbidden set (training and earlier
evaluation prompts) by normalised exact key and by 8-gram word overlap of the task body (shared
answer-format instructions are excluded from the n-gram screen).

The generator is deterministic for a seed. Answers are integers or decimal
strings rounded to 4 places, in the same ``ANSWER:`` convention as earlier
panels, so the existing scoring stays valid.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from fractions import Fraction
from math import comb, sqrt
from typing import Dict, Iterable, List, Sequence, Tuple

FAMILIES = (
    "op_identify", "operand_extract", "multistep_math", "trading_multistep",
    "logic", "code_trace", "language",
)

# Separates a task body from a generic instruction. Only the body is n-gram screened,
# because shared instructions (answer format, reply options) are not contamination.
_INSTR = chr(31)
NL = chr(10)

_NAMES = ["Ilse", "Tomas", "Rania", "Kofi", "Mei", "Darius", "Noor", "Pavel", "Sade", "Joon"]
_ITEMS = ["crates", "permits", "lanterns", "tickets", "spools", "pallets", "vouchers", "batteries"]


def normalized(text: str) -> str:
    return " ".join(re.sub("[^a-z0-9 ]", " ", text.lower()).split())


def key(text: str) -> str:
    return hashlib.sha256(normalized(text).encode()).hexdigest()


def ngrams(text: str, n: int = 8) -> set:
    w = normalized(text).split()
    return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def fmt(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Fraction):
        value = float(value)
    if isinstance(value, float):
        if abs(value - round(value)) < 1e-12:
            return str(int(round(value)))
        return f"{value:.4f}"
    return str(value)


def _op_identify(rng):
    op, word = rng.choice([
        ("addition", "{n} received {a} {it} on Monday and another {b} on Tuesday. Which arithmetic operation gives the combined count?"),
        ("subtraction", "{n} had {a} {it} and handed {b} of them to a neighbour. Which arithmetic operation gives how many remain?"),
        ("multiplication", "{n} packs {a} boxes with {b} {it} in each box. Which arithmetic operation gives the total number of {it}?"),
        ("division", "{n} splits {a} {it} evenly across {b} vans. Which arithmetic operation gives the number per van?"),
    ])
    a, b = rng.randint(12, 90), rng.randint(2, 11)
    prompt = word.format(n=rng.choice(_NAMES), a=a, b=b, it=rng.choice(_ITEMS))
    return prompt + _INSTR + "Reply with one word: addition, subtraction, multiplication or division.", op


def _operand_extract(rng):
    a, b, c = rng.sample(range(13, 99), 3)
    n = rng.choice(_NAMES)
    it = rng.choice(_ITEMS)
    prompt = (f"Report: warehouse code {c}. {n} counted {a} {it} at dawn, then {b} more arrived. "
              f"The code is not a quantity. List the two quantities that must be added, smaller first, separated by a comma.")
    return prompt, f"{min(a, b)},{max(a, b)}"


def _multistep_math(rng):
    kind = rng.randrange(4)
    if kind == 0:
        a, b, c = rng.randint(14, 60), rng.randint(3, 9), rng.randint(5, 40)
        p = f"Start from {a}. Multiply by {b}, then subtract {c}. What is the result?"
        y = a * b - c
    elif kind == 1:
        a, b, c = rng.randint(20, 80), rng.randint(20, 80), rng.randint(2, 6)
        p = f"Add {a} and {b}, then divide the sum by {c}. What is the result?"
        y = Fraction(a + b, c)
    elif kind == 2:
        a, b, c, d = rng.randint(5, 30), rng.randint(5, 30), rng.randint(2, 7), rng.randint(1, 20)
        p = f"A tank holds {a} litres. {b} litres are poured in, the total is multiplied by {c}, and {d} litres leak out. How many litres are in the tank?"
        y = (a + b) * c - d
    else:
        a, b = rng.randint(3, 15), rng.randint(3, 15)
        p = f"A rectangle is {a} units by {b} units. What is its perimeter plus its area?"
        y = 2 * (a + b) + a * b
    return p, fmt(y)


def _trading_multistep(rng):
    kind = rng.randrange(4)
    if kind == 0:
        q, e, x, f = rng.randint(2, 9), rng.randint(40, 90), rng.randint(40, 95), rng.randint(1, 6)
        p = (f"A simulated long position buys {q} units at {e} USDT and sells them at {x} USDT. "
             f"Total fees are {f} USDT. What is the net result in USDT (negative for a loss)?")
        y = q * (x - e) - f
    elif kind == 1:
        bal, pct, stop = rng.choice([1000, 2000, 5000, 8000]), rng.choice([1, 2, 3]), rng.choice([4, 5, 8, 10, 20])
        p = (f"A paper account holds {bal} USDT and risks {pct} percent per trade. The stop distance is {stop} USDT per unit. "
             f"How many units may be bought so the loss at the stop equals the risk budget?")
        y = Fraction(bal * pct, 100 * stop)
    elif kind == 2:
        n, rate, periods = rng.randint(1000, 9000), rng.choice([1, 2, 5]), rng.randint(2, 9)
        p = (f"A simulated perpetual position has notional {n} USDT. Funding is {rate} basis points per period and is paid by longs. "
             f"How much does a long pay in USDT over {periods} periods?")
        y = Fraction(n * rate * periods, 10000)
    else:
        bid, ask = rng.randint(1000, 1990), None
        spread = rng.randint(1, 9)
        ask = bid + spread
        p = f"In a toy order book the best bid is {bid} and the best ask is {ask}. What is the mid price minus the bid?"
        y = Fraction(ask - bid, 2)
    return p, fmt(y)


def _logic(rng):
    kind = rng.randrange(3)
    if kind == 0:
        a, b, c = rng.sample(_NAMES, 3)
        p = f"{a} is taller than {b}. {b} is taller than {c}. Is {c} taller than {a}? Reply yes or no."
        y = "no"
    elif kind == 1:
        x = rng.randint(10, 99)
        t = rng.randint(10, 99)
        p = f"Rule: a signal fires only if the reading is strictly above {t} and the reading is even. The reading is {x}. Does the signal fire? Reply yes or no."
        y = "yes" if (x > t and x % 2 == 0) else "no"
    else:
        n = rng.randint(4, 9)
        k = rng.randint(2, n - 1)
        p = f"In how many ways can a committee of {k} be chosen from {n} people?"
        y = str(comb(n, k))
    return p, y


def _code_trace(rng):
    a, b, n = rng.randint(1, 9), rng.randint(1, 9), rng.randint(3, 7)
    kind = rng.randrange(3)
    if kind == 0:
        p = NL.join(["Trace this Python and give the printed value:", f"s = {a}", f"for i in range({n}):", f"    s = s + i * {b}", "print(s)"])
        y = a + b * sum(range(n))
    elif kind == 1:
        xs = [rng.randint(-9, 20) for _ in range(n)]
        p = NL.join(["Trace this Python and give the printed value:", f"xs = {xs}", "print(sum(x for x in xs if x % 2 == 1))"])
        y = sum(x for x in xs if x % 2 == 1)
    else:
        p = NL.join(["Trace this Python and give the printed value:", "def f(k):", "    return 1 if k <= 1 else k * f(k - 1)", f"print(f({n}) // {a})"])
        f = 1
        for i in range(2, n + 1):
            f *= i
        y = f // a
    return p, str(y)


def _language(rng):
    word = rng.choice(["ledger", "harbour", "kestrel", "quorum", "lantern", "meridian", "saffron", "tundra"])
    kind = rng.randrange(3)
    if kind == 0:
        p = f"How many letters are in the word '{word}'?"
        y = str(len(word))
    elif kind == 1:
        p = f"Write the word '{word}' backwards in lowercase."
        y = word[::-1]
    else:
        p = f"How many vowels (a, e, i, o, u) are in the word '{word}'?"
        y = str(sum(ch in "aeiou" for ch in word))
    return p, y


_GEN = {
    "op_identify": _op_identify, "operand_extract": _operand_extract, "multistep_math": _multistep_math,
    "trading_multistep": _trading_multistep, "logic": _logic, "code_trace": _code_trace, "language": _language,
}


def fresh_v10_tasks(
    forbidden: Iterable[str] = (),
    *,
    seed: int = 261230,
    per_family: int = 24,
    ngram: int = 8,
) -> Tuple[List[Dict[str, str]], Dict[str, object]]:
    """Generate ``per_family`` unique tasks per family, screened against ``forbidden``.

    Returns the tasks and a provenance record with the screening counts and a
    canonical hash of the task list.
    """
    if not 1 <= per_family <= 200:
        raise ValueError("per_family bound")
    forbidden = list(forbidden)
    fkeys = {key(t) for t in forbidden}
    fgrams = set()
    for t in forbidden:
        fgrams |= ngrams(t, ngram)
    rng = random.Random(seed)
    tasks: List[Dict[str, str]] = []
    seen = set()
    rejected = {"duplicate": 0, "exact_overlap": 0, "ngram_overlap": 0}
    for fam in FAMILIES:
        made, attempts = 0, 0
        while made < per_family:
            attempts += 1
            if attempts > per_family * 200:
                raise RuntimeError(f"Could not generate enough unique {fam} tasks")
            raw, expected = _GEN[fam](rng)
            body = raw.split(_INSTR)[0]
            prompt = raw.replace(_INSTR, " ") + " Give only the final ANSWER: line."
            k = key(prompt)
            if k in seen:
                rejected["duplicate"] += 1; continue
            if k in fkeys:
                rejected["exact_overlap"] += 1; continue
            if ngrams(body, ngram) & fgrams:
                rejected["ngram_overlap"] += 1; continue
            seen.add(k)
            tasks.append({"id": "v10-fresh:" + k, "panel": "v10_fresh", "family": fam, "prompt": prompt, "expected": expected})
            made += 1
    provenance = {
        "generator": "vincent.neural_fusion.v10_fresh_eval.fresh_v10_tasks",
        "seed": seed, "per_family": per_family, "families": list(FAMILIES),
        "forbidden_prompts_checked": len(forbidden), "ngram": ngram, "rejected": rejected,
        "task_sha256": hashlib.sha256(json.dumps(tasks, sort_keys=True).encode()).hexdigest(),
        "exact_prompt_overlap": 0, "ngram_overlap": 0,
    }
    return tasks, provenance


def score(tasks: Sequence[Dict[str, str]], outputs: Sequence[str]) -> Dict[str, object]:
    """Exact-match scoring of ``ANSWER:`` lines, per family with Wilson 95% CIs."""
    if len(tasks) != len(outputs):
        raise ValueError("tasks and outputs differ in length")
    per: Dict[str, List[int]] = {}
    details = []
    for t, o in zip(tasks, outputs):
        m = re.findall("ANSWER: *(.+)", o or "")
        got = m[-1].strip().rstrip(".").lower().replace(" ", "") if m else None
        ok = got is not None and got == t["expected"].lower().replace(" ", "")
        per.setdefault(t["family"], [0, 0])
        per[t["family"]][0] += int(ok); per[t["family"]][1] += 1
        details.append({"id": t["id"], "family": t["family"], "correct": ok, "parsed": got is not None})
    total = sum(v[0] for v in per.values()); n = sum(v[1] for v in per.values())
    return {"correct": total, "tested": n, "wilson95": wilson(total, n),
            "families": {f: {"correct": c, "tested": k, "wilson95": wilson(c, k)} for f, (c, k) in per.items()},
            "details": details}


def wilson(k: int, n: int, z: float = 1.959963984540054) -> List[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]

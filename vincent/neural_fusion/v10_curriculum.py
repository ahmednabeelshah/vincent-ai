"""V10 training curriculum: operation identification, operand extraction and multistep traces.

V9 and V9B trained on 256 reasoning traces from only two templates
(``v9_retention.traces``). This curriculum covers add, subtract, multiply,
divide, percentage, PnL with fees, position sizing, funding, margin and
two- and three-step compositions, with many phrasings per operation. Each
row carries:

* ``messages``: user prompt and an assistant answer containing a short
  worked trace and a final ``ANSWER:`` line;
* ``op``: the operation label (index into ``OPS``) for the auxiliary
  operation head;
* ``operand_spans``: character spans of the operands in the prompt, in
  order, which the notebook maps to token positions for the operand head.

Phrasings, names and units are disjoint from ``v10_fresh_eval`` and every
row is screened against a forbidden prompt set (evaluation panels) with the
same exact-key and 8-gram rules, so training never sees evaluation text.
"""
from __future__ import annotations

import random
from fractions import Fraction
from typing import Dict, Iterable, List, Tuple

from .v10_fresh_eval import fmt, key, ngrams

OPS = ("add", "subtract", "multiply", "divide", "percent", "pnl", "sizing", "funding", "margin", "compose2", "compose3")

_PHRASES = {
    "add": ["{a} plus {b}", "the sum of {a} and {b}", "{a} increased by {b}", "{b} added to {a}", "{a} together with {b}"],
    "subtract": ["{a} minus {b}", "{a} reduced by {b}", "the difference when {b} is taken from {a}", "{a} less {b}", "{a} after removing {b}"],
    "multiply": ["{a} times {b}", "the product of {a} and {b}", "{a} multiplied by {b}", "{b} groups of {a}", "{a} scaled by {b}"],
    "divide": ["{a} divided by {b}", "the quotient of {a} and {b}", "{a} shared equally among {b}", "{a} split into {b} equal parts"],
}
_ASK = ["Compute {e}.", "What is {e}?", "Evaluate {e}.", "Work out {e}.", "Calculate {e}."]
_TRADERS = ["Asha", "Bram", "Cleo", "Dev", "Esme", "Femi", "Gus", "Hana"]


def _spans(prompt: str, values: List[int]) -> List[Tuple[int, int]]:
    spans, start = [], 0
    for v in values:
        s = str(v)
        i = prompt.find(s, start)
        while i != -1 and ((i > 0 and prompt[i - 1].isdigit()) or (i + len(s) < len(prompt) and prompt[i + len(s)].isdigit())):
            i = prompt.find(s, i + 1)
        if i == -1:
            raise ValueError("operand not found in prompt")
        spans.append((i, i + len(s)))
        start = i + len(s)
    return spans


def _row(rng: random.Random):
    op = rng.choice(OPS)
    if op in _PHRASES:
        a, b = rng.randint(2, 999), rng.randint(2, 99)
        if op == "divide":
            a = b * rng.randint(2, 60) if rng.random() < 0.7 else a
        expr = rng.choice(_PHRASES[op]).format(a=a, b=b)
        prompt = rng.choice(_ASK).format(e=expr)
        y = {"add": a + b, "subtract": a - b, "multiply": a * b, "divide": Fraction(a, b)}[op]
        sym = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/"}[op]
        trace = f"Operation: {op}. Operands: {a}, {b}. {a} {sym} {b} = {fmt(y)}."
        ops = [a, b] if prompt.find(str(a)) <= prompt.find(str(b)) else [b, a]
    elif op == "percent":
        a, p = rng.randint(20, 900), rng.choice([5, 10, 12, 15, 20, 25, 40, 75])
        prompt = f"What is {p} percent of {a}?"
        y = Fraction(a * p, 100)
        trace = f"Operation: percent. Operands: {p}, {a}. {a} * {p} / 100 = {fmt(y)}."
        ops = [p, a]
    elif op == "pnl":
        q, e, x, f = rng.randint(2, 20), rng.randint(10, 300), rng.randint(10, 300), rng.randint(1, 15)
        n = rng.choice(_TRADERS)
        prompt = f"{n} opens a practice long of {q} units at {e} and closes at {x}, paying {f} in fees. What is the net profit?"
        y = q * (x - e) - f
        trace = f"Operation: pnl. Operands: {q}, {e}, {x}, {f}. {q} * ({x} - {e}) - {f} = {fmt(y)}."
        ops = [q, e, x, f]
    elif op == "sizing":
        bal, r, stop = rng.choice([500, 1500, 2500, 4000, 10000]), rng.choice([1, 2, 4, 5]), rng.choice([2, 5, 10, 25])
        prompt = f"With {bal} in a practice account, risking {r} percent with a stop {stop} away per unit, how many units fit the risk?"
        y = Fraction(bal * r, 100 * stop)
        trace = f"Operation: sizing. Operands: {bal}, {r}, {stop}. {bal} * {r} / 100 / {stop} = {fmt(y)}."
        ops = [bal, r, stop]
    elif op == "funding":
        n, rate, k = rng.randint(200, 5000), rng.randint(1, 9), rng.randint(2, 12)
        prompt = f"A practice perpetual of size {n} pays a funding rate of {rate} basis points per interval for {k} intervals. What is the total funding?"
        y = Fraction(n * rate * k, 10000)
        trace = f"Operation: funding. Operands: {n}, {rate}, {k}. {n} * {rate} / 10000 * {k} = {fmt(y)}."
        ops = [n, rate, k]
    elif op == "margin":
        n, lev = rng.randint(100, 9000), rng.choice([2, 3, 4, 5, 8, 10, 20])
        prompt = f"A practice position worth {n} uses {lev}x leverage. What initial margin does it need?"
        y = Fraction(n, lev)
        trace = f"Operation: margin. Operands: {n}, {lev}. {n} / {lev} = {fmt(y)}."
        ops = [n, lev]
    elif op == "compose2":
        a, b, c = rng.randint(2, 99), rng.randint(2, 30), rng.randint(2, 99)
        prompt = f"Take {a}, multiply it by {b}, then add {c}. What do you get?"
        y = a * b + c
        trace = f"Operation: compose2. Operands: {a}, {b}, {c}. Step 1: {a} * {b} = {a * b}. Step 2: {a * b} + {c} = {fmt(y)}."
        ops = [a, b, c]
    else:
        a, b, c, d = rng.randint(2, 60), rng.randint(2, 60), rng.randint(2, 9), rng.randint(1, 50)
        prompt = f"Add {a} to {b}, multiply the result by {c}, and subtract {d}. What is the answer?"
        s1 = a + b; s2 = s1 * c; y = s2 - d
        trace = f"Operation: compose3. Operands: {a}, {b}, {c}, {d}. Step 1: {a} + {b} = {s1}. Step 2: {s1} * {c} = {s2}. Step 3: {s2} - {d} = {fmt(y)}."
        ops = [a, b, c, d]
    return op, prompt, trace + chr(10) + f"ANSWER: {fmt(y)}", ops


def training_curriculum(forbidden: Iterable[str] = (), *, n: int = 4096, seed: int = 261231, ngram: int = 8) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """``n`` unique, screened curriculum rows and a provenance record."""
    if not 1 <= n <= 200000:
        raise ValueError("n bound")
    forbidden = list(forbidden)
    fkeys = {key(t) for t in forbidden}
    fgrams = set()
    for t in forbidden:
        fgrams |= ngrams(t, ngram)
    rng = random.Random(seed)
    rows, seen, rejected, attempts = [], set(), {"duplicate": 0, "exact_overlap": 0, "ngram_overlap": 0, "span": 0}, 0
    while len(rows) < n:
        attempts += 1
        if attempts > n * 50:
            raise RuntimeError("curriculum generation stalled")
        op, prompt, answer, operands = _row(rng)
        k = key(prompt)
        if k in seen:
            rejected["duplicate"] += 1; continue
        if k in fkeys:
            rejected["exact_overlap"] += 1; continue
        if ngrams(prompt, ngram) & fgrams:
            rejected["ngram_overlap"] += 1; continue
        try:
            spans = _spans(prompt, operands)
        except ValueError:
            rejected["span"] += 1; continue
        seen.add(k)
        rows.append({"id": "v10-curriculum:" + k, "op": OPS.index(op), "op_name": op, "operand_spans": spans,
                     "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]})
    counts: Dict[str, int] = {}
    for r in rows:
        counts[r["op_name"]] = counts.get(r["op_name"], 0) + 1
    return rows, {"generator": "vincent.neural_fusion.v10_curriculum.training_curriculum", "seed": seed, "rows": len(rows),
                  "ops": list(OPS), "per_op": counts, "forbidden_prompts_checked": len(forbidden), "rejected": rejected,
                  "phrasings": {k: len(v) for k, v in _PHRASES.items()}}

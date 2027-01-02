"""Programmatic synthetic data with solutions that are correct BY CONSTRUCTION and re-checked by the
verifiers before acceptance. No LLM, no network, no license exposure: ideal for CPU-side validation and as
a verified seed set. Covers math, logic, code, instruction following, multilingual and decomposition.

Multilingual: only the instruction wrapper is translated (templates for es/fr/de/pt/it/ur/ar/zh/hi);
the problems/answers are language-agnostic. This tests language-following, not deep multilingual knowledge.
"""
from __future__ import annotations

import random
from typing import Any, Dict, Iterator, List

from ..evalab.tasks import TRAIN_SEEDS

LANG_WRAP = {
    "en": "{q}", "es": "Responde en español. {q}", "fr": "Réponds en français. {q}", "de": "Antworte auf Deutsch. {q}",
    "pt": "Responda em português. {q}", "it": "Rispondi in italiano. {q}", "ur": "اردو میں جواب دیں۔ {q}",
    "ar": "أجب بالعربية. {q}", "zh": "请用中文回答。{q}", "hi": "हिंदी में उत्तर दें। {q}",
}
FINAL = {"en": "Final answer", "es": "Respuesta final", "fr": "Réponse finale", "de": "Endgültige Antwort",
         "pt": "Resposta final", "it": "Risposta finale", "ur": "حتمی جواب", "ar": "الإجابة النهائية", "zh": "最终答案", "hi": "अंतिम उत्तर"}


def _math(rng: random.Random, lvl: int) -> Dict[str, Any]:
    k = rng.choice(["arith", "linear", "mod", "word", "gcd"])
    if k == "arith":
        a, b, c = rng.randint(2, 20 * lvl), rng.randint(2, 20 * lvl), rng.randint(2, 50)
        q = f"Compute {a} * {b} + {c}."
        sol = f"Step 1: {a} * {b} = {a*b}.\nStep 2: {a*b} + {c} = {a*b+c}.\n"
        g = a * b + c
    elif k == "linear":
        x, a, b = rng.randint(-30, 30), rng.randint(2, 15), rng.randint(-40, 40)
        r = a * x + b
        q = f"Solve for x: {a}x + {b} = {r}."
        sol = f"Subtract {b}: {a}x = {r - b}.\nDivide by {a}: x = {x}.\n"
        g = x
    elif k == "mod":
        a, n = rng.randint(100, 10 ** (2 + lvl)), rng.randint(3, 17)
        q = f"What is the remainder when {a} is divided by {n}?"
        sol = f"{a} = {n} * {a//n} + {a % n}.\n"
        g = a % n
    elif k == "gcd":
        a, b = rng.randint(10, 300), rng.randint(10, 300)
        import math
        q = f"Find the greatest common divisor of {a} and {b}."
        steps, x, y = [], a, b
        while y:
            steps.append(f"{x} mod {y} = {x % y}")
            x, y = y, x % y
        sol = "Euclid: " + "; ".join(steps) + ".\n"
        g = math.gcd(a, b)
    else:
        p, q_, d = rng.randint(3, 9), rng.randint(8, 40), rng.randint(2, 6)
        q = f"A shop sells {p} boxes per hour for {d} hours, each box holds {q_} items, and 3 items break. How many unbroken items were sold?"
        sol = f"Boxes: {p} * {d} = {p*d}.\nItems: {p*d} * {q_} = {p*d*q_}.\nUnbroken: {p*d*q_} - 3 = {p*d*q_-3}.\n"
        g = p * d * q_ - 3
    return {"domain": "math", "verifier": "math", "prompt": q, "solution": sol, "gold": str(g), "difficulty": lvl, "kind": k}


def _logic(rng: random.Random, lvl: int) -> Dict[str, Any]:
    n = ["wugs", "plims", "dorks", "snarfs", "yeps", "tavs", "orbs"]
    rng.shuffle(n)
    a, b, c = n[:3]
    if rng.random() < .5:
        q = f"All {a} are {b}. All {b} are {c}. Are all {a} {c}? Answer yes, no, or cannot be determined."
        sol = f"{a} ⊆ {b} and {b} ⊆ {c}, so {a} ⊆ {c} by transitivity.\n"
        g = "yes"
    else:
        q = f"All {a} are {b}. All {c} are {b}. Are all {a} {c}? Answer yes, no, or cannot be determined."
        sol = f"Both {a} and {c} are inside {b}, but nothing relates {a} to {c}: a counter-model exists.\n"
        g = "cannot be determined"
    return {"domain": "logic", "verifier": "yesno", "prompt": q, "solution": sol, "gold": g, "difficulty": lvl}


_CODE = [
    ("add_k", lambda r: (lambda k: (f"Write a Python function `add_k(x)` that returns x plus {k}.", f"def add_k(x):\n    return x + {k}\n",
                                    "\n".join(f"assert add_k({x})=={x+k}" for x in (0, 5, -3))))(r.randint(2, 99))),
    ("count_char", lambda r: (lambda ch: (f"Write a Python function `count_char(s)` counting occurrences of '{ch}' in s.",
                                          f"def count_char(s):\n    return s.count('{ch}')\n",
                                          "\n".join(f"assert count_char({s!r})=={s.count(ch)}" for s in ("banana", "xyz", ch * 4))))(r.choice("abcxyz"))),
    ("nth_multiple", lambda r: (lambda m: (f"Write `nth_multiple(n)` returning the n-th positive multiple of {m} (n>=1).",
                                           f"def nth_multiple(n):\n    return n * {m}\n", "\n".join(f"assert nth_multiple({n})=={n*m}" for n in (1, 4, 10))))(r.randint(3, 19))),
    ("is_even_sum", lambda r: ("Write `even_sum(xs)` returning the sum of the even numbers in a list of ints.",
                               "def even_sum(xs):\n    return sum(x for x in xs if x % 2 == 0)\n", "\n".join(f"assert even_sum({l})=={sum(x for x in l if x%2==0)}" for l in ([1, 2, 3, 4], [], [7])))),
    ("palindrome", lambda r: ("Write `is_pal(s)` returning True iff s reads the same reversed (case-sensitive).",
                              "def is_pal(s):\n    return s == s[::-1]\n", "assert is_pal('abba')==True\nassert is_pal('abc')==False\nassert is_pal('')==True")),
    ("max_gap", lambda r: ("Write `max_gap(xs)` returning the largest difference between adjacent sorted values (0 if fewer than 2).",
                           "def max_gap(xs):\n    s = sorted(xs)\n    return max((b - a for a, b in zip(s, s[1:])), default=0)\n",
                           "assert max_gap([1,10,4])==6\nassert max_gap([5])==0\nassert max_gap([])==0")),
]


def _code(rng: random.Random, lvl: int) -> Dict[str, Any]:
    name, f = rng.choice(_CODE)
    q, sol, tests = f(rng)
    return {"domain": "code", "verifier": "code", "prompt": q + " Return only code.", "solution": f"```python\n{sol}```", "tests": tests,
            "difficulty": 2, "kind": name}


def _instruction(rng: random.Random, lvl: int) -> Dict[str, Any]:
    topic = rng.choice(["rivers", "a market", "quiet libraries", "space travel", "bread baking", "a thunderstorm"])
    lower = rng.random() < .5
    opts: List[Any] = [({"type": "contains", "words": ["river"]}, "mention the word 'river'"),
                       ({"type": "no_commas"}, "use no commas"), ({"type": "min_words", "n": 25}, "use at least 25 words")]
    if not lower:
        opts.append(({"type": "ends_with", "s": "Thank you."}, "end with the exact phrase 'Thank you.'"))
    cs = rng.sample(opts, 2)
    if lower:
        cs.append(({"type": "lowercase"}, "write entirely in lowercase"))
    cons = [c for c, _ in cs]
    body = "the river flows past " + topic + " and every quiet bend teaches patience to anyone who walks beside the water at dawn today while the light moves slowly over the stones and the day begins"
    text = body if lower else body.capitalize()
    if any(c["type"] == "ends_with" for c in cons):
        text += ". Thank you."
    return {"domain": "instruction", "verifier": "instructions",
            "prompt": f"Write about {topic}; " + ", ".join(t for _, t in cs) + ".", "solution": text, "constraints": cons, "difficulty": len(cons)}


def _decomp(rng: random.Random, lvl: int) -> Dict[str, Any]:
    a, b, c = rng.randint(3, 40), rng.randint(3, 40), rng.randint(2, 9)
    q = f"First add {a} and {b}, then multiply the result by {c}, then subtract {a}. Plan the steps, then give the final answer."
    s1, s2 = a + b, (a + b) * c
    sol = f"Plan: (1) add, (2) multiply, (3) subtract.\n(1) {a}+{b}={s1}\n(2) {s1}*{c}={s2}\n(3) {s2}-{a}={s2-a}\n"
    return {"domain": "decomposition", "verifier": "math", "prompt": q, "solution": sol, "gold": str(s2 - a), "difficulty": 3}


_GEN = {"math": _math, "logic": _logic, "code": _code, "instruction": _instruction, "decomposition": _decomp}


def generate(n: int, domains: List[str] = None, langs: List[str] = None, seed_offset: int = 0) -> Iterator[Dict[str, Any]]:
    """Yield n raw records (streaming). Seeds come from TRAIN_SEEDS namespace, disjoint from EVAL_SEED."""
    domains, langs = domains or list(_GEN), langs or ["en"]
    for i in range(n):
        rng = random.Random(f"train-{seed_offset + i % len(TRAIN_SEEDS)}-{i}")
        d = domains[i % len(domains)]
        r = _GEN[d](rng, 1 + i % 3)
        lang = langs[i % len(langs)] if r["domain"] in ("math", "logic", "decomposition") else "en"
        r["lang"] = lang
        r["prompt"] = LANG_WRAP[lang].format(q=r["prompt"])
        if r.get("gold") is not None:
            r["response"] = r["solution"] + f"{FINAL[lang]}: \\boxed{{{r['gold']}}}" if r["verifier"] == "math" else r["solution"] + f"{FINAL[lang]}: {r['gold']}"
        else:
            r["response"] = r["solution"]
        r["id"] = f"syn-{d}-{i}"
        yield r

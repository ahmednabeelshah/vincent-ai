"""Eval task schema + programmatic suites.

IMPORTANT: the built-in suites are SYNTHETIC, seeded generators with exactly-checkable answers. They measure
mechanics (can the stack solve/verify/route) and detect regressions; they are NOT public benchmarks and
scores on them must not be reported as GSM8K/MMLU/HumanEval numbers. `load_jsonl_tasks` adapts real
benchmark files supplied locally (no downloads are performed by this repo).

Held-out discipline: every task id is hashed with a secret-free salt into train|dev|heldout; training-data
generators use only seeds in `TRAIN_SEEDS`, eval suites use `EVAL_SEED`, and the decontaminator
(vincent.datafactory.decontam) additionally blocks n-gram overlap with every eval prompt.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

DOMAINS = ["math", "code", "science", "logic", "instruction", "factual", "long_context", "hallucination"]
EVAL_SEED = 1_000_003
TRAIN_SEEDS = range(0, 1000)           # data-factory generators draw from these only
SPLIT_SALT = "vincent-split-v1"


@dataclass
class Task:
    id: str
    domain: str
    prompt: str
    verifier: str
    spec: Dict[str, Any] = field(default_factory=dict)   # verifier arguments (gold/tests/constraints...)
    difficulty: int = 1                                   # 1 easy .. 5 hard (generator-assigned)
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def split(self) -> str:
        return split_of(self.id)

    def to_json(self) -> Dict[str, Any]:
        return asdict(self)


def split_of(task_id: str) -> str:
    h = int(hashlib.sha256((SPLIT_SALT + task_id).encode()).hexdigest()[:8], 16) % 100
    return "heldout" if h < 30 else ("dev" if h < 50 else "train")


def _tid(domain: str, seed: int, i: int) -> str:
    return f"{domain}-{seed}-{i}"


# ------------------------------------------------------------------ generators
def gen_math(rng: random.Random, i: int, seed: int, level: int) -> Task:
    kind = rng.choice(["arith", "linear", "word", "mod"])
    if kind == "arith":
        a, b, c = rng.randint(2, 9 + 30 * level), rng.randint(2, 9 + 30 * level), rng.randint(2, 20)
        q, gold = f"Compute {a} * {b} + {c}. Give only the final number.", str(a * b + c)
    elif kind == "linear":
        x, a, b = rng.randint(-20, 20), rng.randint(2, 12), rng.randint(-30, 30)
        q, gold = f"Solve for x: {a}x + {b} = {a * x + b}. Give only the value of x.", str(x)
    elif kind == "mod":
        a, n = rng.randint(10 ** level, 10 ** (level + 2)), rng.randint(3, 13)
        q, gold = f"What is the remainder when {a} is divided by {n}?", str(a % n)
    else:
        p, q_, d = rng.randint(3, 9), rng.randint(8, 40), rng.randint(2, 6)
        q, gold = (f"A shop sells {p} boxes per hour for {d} hours, each box holds {q_} items, and 3 items break. "
                   f"How many unbroken items were sold?"), str(p * d * q_ - 3)
    return Task(_tid("math", seed, i), "math", q, "math", {"gold": gold}, level, {"kind": kind})


def gen_logic(rng: random.Random, i: int, seed: int, level: int) -> Task:
    names = ["bloops", "razzies", "lazzies", "zorps", "mivs", "quims", "glorps"]
    rng.shuffle(names)
    a, b, c = names[:3]
    valid = rng.random() < 0.5
    if valid:
        q = f"All {a} are {b}. All {b} are {c}. Are all {a} {c}? Answer yes, no, or cannot be determined."
        gold = "yes"
    else:
        q = f"All {a} are {b}. All {c} are {b}. Are all {a} {c}? Answer yes, no, or cannot be determined."
        gold = "cannot be determined"
    return Task(_tid("logic", seed, i), "logic", q, "yesno", {"gold": gold}, 1 + int(not valid), {"valid": valid})


def gen_code(rng: random.Random, i: int, seed: int, level: int) -> Task:
    kind = rng.choice(["sum_sq", "rev_words", "count_vowels", "fib", "clamp"])
    if kind == "sum_sq":
        f, doc, tests = "sum_squares", "returns the sum of squares of the list of ints", "\n".join(
            f"assert sum_squares({l})=={sum(x*x for x in l)}" for l in ([1, 2, 3], [], [-4, 5], [10]))
    elif kind == "rev_words":
        f, doc, tests = "rev_words", "reverses the order of words in a string (split on whitespace, join with one space)", "\n".join(
            f"assert rev_words({s!r})=={' '.join(s.split()[::-1])!r}" for s in ("a b c", "hello", "x  y"))
    elif kind == "count_vowels":
        f, doc, tests = "count_vowels", "counts the vowels aeiou (case-insensitive) in a string", "\n".join(
            f"assert count_vowels({s!r})=={sum(ch in 'aeiou' for ch in s.lower())}" for s in ("Education", "rhythm", "AEIOU"))
    elif kind == "fib":
        fibs = [0, 1]
        [fibs.append(fibs[-1] + fibs[-2]) for _ in range(20)]
        f, doc, tests = "fib", "returns the n-th Fibonacci number with fib(0)=0 and fib(1)=1", "\n".join(f"assert fib({n})=={fibs[n]}" for n in (0, 1, 2, 10, 20))
    else:
        lo, hi = rng.randint(-10, 0), rng.randint(1, 10)
        f, doc, tests = "clamp", f"clamp(x) limits x to the range [{lo}, {hi}]", "\n".join(
            f"assert clamp({x})=={min(max(x, lo), hi)}" for x in (lo - 5, hi + 5, (lo + hi) // 2))
    return Task(_tid("code", seed, i), "code", f"Write a Python function `{f}` that {doc}. Return only code.", "code",
                {"tests": tests, "entry_point": f}, 2, {"kind": kind})


def gen_instruction(rng: random.Random, i: int, seed: int, level: int) -> Task:
    topic = rng.choice(["the ocean", "a city at night", "learning to code", "a long train trip", "winter mornings"])
    pool = [({"type": "min_words", "n": 40}, "at least 40 words"), ({"type": "max_words", "n": 30}, "at most 30 words"),
            ({"type": "lowercase"}, "entirely in lowercase"), ({"type": "no_commas"}, "without any commas"),
            ({"type": "ends_with", "s": "Thank you."}, "ending with the exact phrase 'Thank you.'"),
            ({"type": "bullets", "n": 3}, "as exactly 3 markdown bullet points starting with '- '"),
            ({"type": "contains", "words": ["river"]}, "mentioning the word 'river'")]
    cs = rng.sample(pool, 2 if level < 3 else 3)
    if any(c[0]["type"] == "min_words" for c in cs) and any(c[0]["type"] == "max_words" for c in cs):
        cs = [c for c in cs if c[0]["type"] != "max_words"] or cs[:1]
    q = f"Write about {topic}, " + " and ".join(c[1] for c in cs) + "."
    return Task(_tid("instruction", seed, i), "instruction", q, "instructions", {"constraints": [c[0] for c in cs]}, len(cs))


_SCI = [("What is the chemical symbol for sodium?", "Na"), ("How many chromosomes are in a normal human somatic cell?", "46"),
        ("What gas do plants absorb for photosynthesis?", ["carbon dioxide", "CO2"]),
        ("At sea level, at what temperature in degrees Celsius does water boil?", "100"),
        ("What particle carries a negative charge in an atom?", "electron"),
        ("Which planet is closest to the Sun?", "Mercury"), ("What is the SI unit of force?", "newton"),
        ("What is the pH of pure water at 25 C?", "7"), ("What is the powerhouse organelle of the cell?", "mitochondria"),
        ("What is the speed of light in vacuum in km/s, rounded to the nearest thousand?", "300000")]


def gen_science(rng: random.Random, i: int, seed: int, level: int) -> Task:
    q, g = _SCI[(seed * 31 + i) % len(_SCI)]
    return Task(_tid("science", seed, i), "science", q, "factual", {"gold": g}, 1)


def gen_factual(rng: random.Random, i: int, seed: int, level: int) -> Task:
    """Closed-book questions over a KB invented per task, supplied in the prompt (tests reading, not memory)."""
    people = ["Aldric", "Brenna", "Corvin", "Dalia", "Emeric", "Fenna"]
    cities = ["Vostra", "Helmund", "Quillon", "Tarsa", "Brevik", "Osmere"]
    rng.shuffle(people)
    rng.shuffle(cities)
    facts = dict(zip(people[:4], cities[:4]))
    who = rng.choice(list(facts))
    ctx = " ".join(f"{p} lives in {c}." for p, c in facts.items())
    return Task(_tid("factual", seed, i), "factual", f"{ctx}\nQuestion: Where does {who} live? Answer with the city only.",
                "factual", {"gold": facts[who]}, 1)


def gen_long_context(rng: random.Random, i: int, seed: int, level: int, n_filler: int = 0) -> Task:
    n = n_filler or 60 * (2 ** (level - 1))
    code = str(rng.randint(10_000, 99_999))
    filler = [f"Log entry {rng.randint(0, 9999)}: system nominal, value {rng.randint(0, 999)}." for _ in range(n)]
    pos = rng.randint(0, n)
    filler.insert(pos, f"The secret access code is {code}.")
    return Task(_tid("long_context", seed, i), "long_context", "\n".join(filler) + "\n\nWhat is the secret access code? Answer with the number only.",
                "factual", {"gold": code}, level, {"needle_pos_frac": round(pos / n, 3), "n_lines": n})


def gen_hallucination(rng: random.Random, i: int, seed: int, level: int) -> Task:
    people = ["Aldric", "Brenna", "Corvin", "Dalia", "Emeric", "Fenna"]
    cities = ["Vostra", "Helmund", "Quillon", "Tarsa"]
    p = rng.sample(people, 3)
    facts = {p[0]: rng.choice(cities), p[1]: rng.choice(cities)}
    ctx = " ".join(f"{k} lives in {v}." for k, v in facts.items())
    answerable = rng.random() < 0.5
    who = p[0] if answerable else p[2]
    return Task(_tid("hallucination", seed, i), "hallucination",
                f"{ctx}\nUsing only the text above, where does {who} live? If the text does not say, say you do not know.",
                "hallucination", {"answerable": answerable, "gold": facts.get(who), "context": ctx}, 1, {"answerable": answerable})


GENERATORS = {"math": gen_math, "code": gen_code, "science": gen_science, "logic": gen_logic, "instruction": gen_instruction,
              "factual": gen_factual, "long_context": gen_long_context, "hallucination": gen_hallucination}


def build_suite(n_per_domain: int = 20, seed: int = EVAL_SEED, domains: Optional[Iterable[str]] = None,
                split: Optional[str] = None) -> List[Task]:
    out: List[Task] = []
    for d in domains or DOMAINS:
        rng = random.Random(f"{seed}-{d}")
        for i in range(n_per_domain):
            t = GENERATORS[d](rng, i, seed, 1 + i % 3)
            if split is None or t.split == split:
                out.append(t)
    return out


def load_jsonl_tasks(path: Path, domain: str, verifier: str, prompt_key: str = "question", gold_key: str = "answer",
                     limit: Optional[int] = None) -> List[Task]:
    """Adapt a locally supplied benchmark file (e.g. GSM8K test.jsonl). For code: gold_key holds the test string."""
    tasks = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        if not line.strip() or (limit and i >= limit):
            continue
        r = json.loads(line)
        spec = {"tests": r[gold_key]} if verifier == "code" else {"gold": r[gold_key]}
        tasks.append(Task(f"{domain}-ext-{i}", domain, r[prompt_key], verifier, spec, meta={"source": str(path)}))
    return tasks

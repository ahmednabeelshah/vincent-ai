"""Neuro-symbolic integration: templated NL -> formal representation -> symbolic solve -> verify an LLM's answer.

Pipeline (word problems):  text --(cue-based semantic parser)--> Formal(equations, unknown) --sympy--> gold value
                            text --(Generator: LLM / TinyLM / noisy mock)--> answer text --extract--> number
                            verdict = math_equal(number, gold)  (abstain if the parse fails)
Program-of-thought: the same Formal parse is compiled to a straight-line python program (sympy-free) and executed in
the `vincent.verifiers.run_python` sandbox; agreement between the sympy solve and the executed program is a second,
independent check of the parse->solve path.
Syllogisms: sentences are mapped to `Cat`/`Member` statements and decided by the monadic SAT checker.

IMPORTANT LIMITATION: parsing is cue/regex based.  It generalises across surface templates only as far as its cue
lexicon does; held-out paraphrase templates (`split="heldout"`) are used to MEASURE that gap, and the verifier
abstains (returns None) rather than guessing when it cannot parse.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

import sympy as sp

from ..verifiers import extract_strict_answer, math_equal, run_python
from .syllogism import Cat, Member, check

NAMES = ["Alice", "Bob", "Carol", "Dan", "Eve", "Frank", "Grace", "Heidi", "Ivan", "Judy"]
ITEMS = ["apple", "pencil", "book", "ticket", "card", "marble"]


# ------------------------------------------------------------------ problem families & templates
# Each family has dev templates (used while writing the parser) and held-out paraphrases (never looked at by the
# parser author's tests; used only for the robustness measurement).
TEMPLATES: Dict[str, Dict[str, List[str]]] = {
    "age": {
        "dev": ["{a} is {k} years older than {b}. The sum of their ages is {s}. How old is {b}?",
                "{a} is {k} years older than {b}. Together their ages add up to {s}. What is {b}'s age?"],
        "heldout": ["The combined age of {a} and {b} is {s}, and {a} is older by {k} years. Find {b}'s age.",
                    "{b} is {k} years younger than {a}. Their ages total {s}. How old is {b}?"]},
    "change": {
        "dev": ["{a} buys {n} {item}s at {p} dollars each and pays with {m} dollars. How much change does {a} get?",
                "{a} purchases {n} {item}s costing {p} dollars each, paying with a {m} dollar bill. What is the change?"],
        "heldout": ["Each {item} costs {p} dollars. {a} hands over {m} dollars for {n} of them. How much money comes back?",
                    "With {m} dollars, {a} gets {n} {item}s priced at {p} dollars apiece. How much is left?"]},
    "speed": {
        "dev": ["A train travels {d} km in {t} hours. What is its average speed in km/h?",
                "A car covers {d} km in {t} hours. Find its speed in km/h."],
        "heldout": ["It takes a cyclist {t} hours to ride {d} km. How fast, in km/h, does the cyclist go?",
                    "In {t} hours a bus goes {d} km. What is the bus's speed in km/h?"]},
    "sumdiff": {
        "dev": ["The sum of two numbers is {s} and their difference is {d}. What is the larger number?",
                "Two numbers add up to {s} and differ by {d}. Find the larger number."],
        "heldout": ["Two numbers have a total of {s}; one exceeds the other by {d}. What is the bigger one?",
                    "If two numbers sum to {s} and the larger is {d} more than the smaller, what is the larger?"]},
    "share": {
        "dev": ["{a} has {n} {item}s and gives {g} to each of {f} friends. How many {item}s are left?",
                "{a} starts with {n} {item}s and gives {g} {item}s to each of {f} friends. How many remain?"],
        "heldout": ["After handing {g} {item}s apiece to {f} friends, how many of {a}'s {n} {item}s are left?",
                    "{f} friends each receive {g} {item}s from {a}, who had {n}. How many does {a} keep?"]},
}


@dataclass
class WordProblem:
    text: str
    family: str
    answer: sp.Rational
    split: str
    params: Dict[str, Any] = field(default_factory=dict)


def make_word_problems(n: int, seed: int, split: str = "dev") -> List[WordProblem]:
    rng = random.Random(seed)
    out = []
    fams = sorted(TEMPLATES)
    for i in range(n):
        fam = fams[i % len(fams)]
        tpl = rng.choice(TEMPLATES[fam][split])
        a, b = rng.sample(NAMES, 2)
        item = rng.choice(ITEMS)
        if fam == "age":
            y, k = rng.randint(3, 40), rng.randint(1, 30)
            p = dict(a=a, b=b, k=k, s=2 * y + k)
            ans = sp.Integer(y)
        elif fam == "change":
            nn, pr = rng.randint(2, 9), rng.randint(1, 12)
            m = nn * pr + rng.randint(0, 30)
            m = max(m, nn * pr)
            p = dict(a=a, n=nn, p=pr, m=m, item=item)
            ans = sp.Integer(m - nn * pr)
        elif fam == "speed":
            t, v = rng.randint(2, 8), rng.randint(20, 120)
            p = dict(d=t * v, t=t)
            ans = sp.Integer(v)
        elif fam == "sumdiff":
            x, y = sorted(rng.sample(range(1, 80), 2))
            p = dict(s=x + y, d=y - x)
            ans = sp.Integer(y)
        else:
            f, g = rng.randint(2, 6), rng.randint(1, 5)
            nn = f * g + rng.randint(0, 20)
            p = dict(a=a, n=nn, g=g, f=f, item=item)
            ans = sp.Integer(nn - f * g)
        out.append(WordProblem(tpl.format(**p), fam, ans, split, p))
    return out


# ------------------------------------------------------------------ semantic parser
@dataclass
class Formal:
    family: str
    equations: List[str]          # sympy-parsable "lhs = rhs", unknown is x (and y)
    unknown: str = "x"
    program: str = ""             # program-of-thought (pure python, prints the answer)


_NUM = r"(\d+(?:\.\d+)?)"


def _nums(t: str) -> List[int]:
    return [int(x) for x in re.findall(r"\b\d+\b", t)]


def parse_word_problem(text: str) -> Optional[Formal]:
    """Cue-lexicon parser, written against the DEV templates only (no held-out cue was added), so the held-out
    split measures paraphrase robustness honestly. Returns None (abstain) when no family's cues match."""
    t = text.lower()
    ns = _nums(t)
    try:
        if re.search(r"\d+ years? older than", t):
            k = int(re.search(rf"{_NUM} years? older than", t).group(1))
            s_m = re.search(rf"(?:sum of their ages is|add up to) {_NUM}", t)
            if not s_m:
                return None
            s = int(s_m.group(1))
            return Formal("age", [f"x + (x + {k}) = {s}"], program=f"k={k}\ns={s}\nprint((s-k)//2 if (s-k)%2==0 else (s-k)/2)")
        if "change" in t or "pays with" in t or "paying with" in t:
            n = int(re.search(rf"(?:buys|purchases) {_NUM}", t).group(1))
            p = int(re.search(rf"(?:at|costing) {_NUM} dollars? each", t).group(1))
            m = int(re.search(rf"(?:pays with|paying with a?) ?{_NUM} dollar", t).group(1))
            return Formal("change", [f"x = {m} - {n}*{p}"], program=f"print({m} - {n}*{p})")
        if re.search(r"(travels|covers) \d+ km in \d+ hours", t) and "km/h" in t:
            d = int(re.search(rf"{_NUM} km", t).group(1))
            h = int(re.search(rf"{_NUM} hours", t).group(1))
            return Formal("speed", [f"x * {h} = {d}"], program=f"print({d}/{h} if {d}%{h} else {d}//{h})")
        if re.search(r"sum of two numbers|two numbers (add up|sum)", t) and re.search(r"differ|difference", t):
            s = int(re.search(rf"(?:is|to|up to) {_NUM}", t).group(1))
            d = int(re.search(rf"(?:difference is|differ by) {_NUM}", t).group(1))
            return Formal("sumdiff", [f"x + y = {s}", f"x - y = {d}"], program=f"print(({s}+{d})//2 if ({s}+{d})%2==0 else ({s}+{d})/2)")
        if re.search(r"gives? \d+ (?:\w+ )?to each of \d+ friends", t):
            n = int(re.search(rf"(?:has|starts with) {_NUM}", t).group(1))
            g = int(re.search(rf"gives? {_NUM}", t).group(1))
            f = int(re.search(rf"each of {_NUM} friends", t).group(1))
            return Formal("share", [f"x = {n} - {g}*{f}"], program=f"print({n} - {g}*{f})")
    except (AttributeError, ValueError):
        return None
    return None


def solve_formal(f: Formal) -> Optional[sp.Expr]:
    from .mathsolve import parse_eq
    eqs = [parse_eq(e) for e in f.equations]
    syms = sorted(set().union(*[e.free_symbols for e in eqs]), key=str)
    sol = sp.solve([e.lhs - e.rhs for e in eqs], syms, dict=True)
    if len(sol) != 1:
        return None
    return sol[0].get(sp.Symbol(f.unknown))


def run_program(f: Formal) -> Optional[str]:
    r = run_python(f.program, timeout=5.0)
    return r.meta.get("stdout", "").strip() if r.ok else None


# ------------------------------------------------------------------ generators (pluggable "neural" side)
class Generator(Protocol):
    def generate(self, prompt: str) -> str:
        ...


class NoisyMockGenerator:
    """Answers correctly with prob p_correct, else returns a plausible error (off-by-k, operand slip, or a number
    copied from the prompt). Uses the hidden gold only to simulate a model with a KNOWN error rate."""

    def __init__(self, gold: Callable[[str], Optional[sp.Expr]], p_correct: float = 0.6, seed: int = 0):
        self.gold, self.p, self.rng = gold, p_correct, random.Random(seed)

    def generate(self, prompt: str) -> str:
        g = self.gold(prompt)
        if g is None:
            return "I am not sure."
        if self.rng.random() < self.p:
            return f"Let me think step by step. Final answer: {g}"
        kind = self.rng.random()
        if kind < 0.4:
            wrong = g + self.rng.choice([-10, -2, -1, 1, 2, 10])
        elif kind < 0.7:
            wrong = g * 2
        else:
            nums = _nums(prompt)
            wrong = sp.Integer(self.rng.choice(nums)) if nums else g + 1
        if wrong == g:
            wrong = g + 1
        return f"Let me think step by step. Final answer: {wrong}"


class TinyLMGenerator:
    """Adapter around vincent.training.tinylm: `formatter` maps the problem to the TinyLM's prompt format
    (e.g. 'a+b=') and the completion is the answer. This is the hook through which a real LLM backend plugs in."""

    def __init__(self, model: Any, formatter: Callable[[str], Optional[str]], max_new: int = 6):
        self.model, self.fmt, self.max_new = model, formatter, max_new

    def generate(self, prompt: str) -> str:
        from ..training.tinylm import generate
        p = self.fmt(prompt)
        if p is None:
            return "I am not sure."
        out = generate(self.model, [p], max_new=self.max_new, temperature=0.0)[0][0]
        return f"Final answer: {out.strip()}"


@dataclass
class Verdict:
    correct: Optional[bool]          # None = abstain (could not parse/solve)
    gold: Optional[str]
    predicted: Optional[str]
    pot_agrees: Optional[bool] = None


def verify_answer(problem_text: str, answer_text: str, use_pot: bool = False) -> Verdict:
    """Verify an LLM's final answer against the symbolic solution of the parsed problem."""
    pred = extract_strict_answer(answer_text)     # RLVR reward: one explicitly marked, unhedged answer only
    f = parse_word_problem(problem_text)
    if f is None:
        return Verdict(None, None, pred)
    gold = solve_formal(f)
    if gold is None:
        return Verdict(None, None, pred)
    pot = None
    if use_pot:
        out = run_program(f)
        pot = out is not None and math_equal(out, str(gold)).ok
    ok = pred is not None and math_equal(pred, str(gold)).ok
    return Verdict(ok, str(gold), pred, pot)


def symbolic_gold(text: str) -> Optional[sp.Expr]:
    f = parse_word_problem(text)
    return solve_formal(f) if f else None


def verified_answer(problem_text: str, gen: Generator, k: int = 3) -> Tuple[Optional[str], str]:
    """Generate-then-verify with symbolic fallback: return the first sampled answer that verifies; if none does but
    the problem parsed, return the symbolic solution; if the problem did not parse, return the first sample.
    Returns (answer, source) with source in {llm_verified, symbolic, llm_unverified}."""
    first = None
    for _ in range(k):
        out = gen.generate(problem_text)
        v = verify_answer(problem_text, out)
        first = first if first is not None else v.predicted
        if v.correct:
            return v.predicted, "llm_verified"
        if v.correct is None:
            return v.predicted, "llm_unverified"
    g = symbolic_gold(problem_text)
    return (str(g), "symbolic") if g is not None else (first, "llm_unverified")


# ------------------------------------------------------------------ syllogisms in (templated) natural language
_SING = [(r"ies$", "y"), (r"(ss|sh|ch|x)es$", r"\1"), (r"s$", "")]


def singular(w: str) -> str:
    w = w.lower().strip()
    if w.endswith("ss"):
        return w
    for pat, rep in _SING:
        if re.search(pat, w):
            return re.sub(pat, rep, w)
    return w


def _np(s: str) -> str:
    s = re.sub(r"^(a|an|the)\s+", "", s.strip().lower())
    return singular(s.split()[-1]) if s else s


# (pattern, builder, lexicon): "dev" cues were written against the dev templates; "ext" cues are the paraphrase
# extension (added after the held-out measurement) and are only active with lexicon="extended".
_SENT = [
    (r"^(?:all|every|each) (.+?) (?:are|is) (?:a |an )?(.+)$", lambda m: Cat("A", _np(m[1]), _np(m[2])), "dev"),
    (r"^no (.+?) (?:are|is) (?:a |an )?(.+)$", lambda m: Cat("E", _np(m[1]), _np(m[2])), "dev"),
    (r"^there (?:is|are) no (.+?) that (?:are|is) (?:a |an )?(.+)$", lambda m: Cat("E", _np(m[1]), _np(m[2])), "ext"),
    (r"^not (?:all|every) (.+?) (?:are|is) (?:a |an )?(.+)$", lambda m: Cat("O", _np(m[1]), _np(m[2])), "ext"),
    (r"^(?:some) (.+?) (?:are|is) not (?:a |an )?(.+)$", lambda m: Cat("O", _np(m[1]), _np(m[2])), "dev"),
    (r"^at least one (.+?) (?:is|are) (?:a |an )?(.+)$", lambda m: Cat("I", _np(m[1]), _np(m[2])), "ext"),
    (r"^some (.+?) (?:are|is) (?:a |an )?(.+)$", lambda m: Cat("I", _np(m[1]), _np(m[2])), "dev"),
    (r"^([a-z]\w*) is not (?:a |an )?(.+)$", lambda m: Member(m[1], _np(m[2]), False), "dev"),
    (r"^([a-z]\w*) is (?:a |an )?(.+)$", lambda m: Member(m[1], _np(m[2]), True), "dev"),
]


def parse_sentence(s: str, lexicon: str = "dev"):
    s = re.sub(r"^(therefore|thus|hence|so),?\s+", "", s.strip().rstrip(".").lower())
    for pat, fn, lex in _SENT:
        if lex == "ext" and lexicon != "extended":
            continue
        m = re.match(pat, s)
        if m:
            return fn(m)
    return None


def parse_argument(text: str, lexicon: str = "dev") -> Optional[Tuple[List[Any], Any]]:
    sents = [x for x in re.split(r"(?<=[.?!])\s+", text.strip()) if x.strip()]
    st = [parse_sentence(x, lexicon) for x in sents]
    if len(st) < 2 or any(x is None for x in st):
        return None
    return st[:-1], st[-1]


def judge_argument(text: str, existential_import: bool = False, lexicon: str = "dev") -> Optional[str]:
    """'valid' | 'contradicted' | 'unknown' | None (unparsed)."""
    p = parse_argument(text, lexicon)
    if p is None:
        return None
    return check(p[0], p[1], existential_import).label


TERMS = ["cat", "dog", "mammal", "animal", "pet", "bird", "reptile", "plant", "student", "artist", "doctor", "athlete"]
_PL = {"A": {"dev": "All {s}s are {p}s.", "heldout": "Any {s} is a {p}."},
       "E": {"dev": "No {s}s are {p}s.", "heldout": "There are no {s}s that are {p}s."},
       "I": {"dev": "Some {s}s are {p}s.", "heldout": "At least one {s} is a {p}."},
       "O": {"dev": "Some {s}s are not {p}s.", "heldout": "Not every {s} is a {p}."}}


def render_cat(c: Cat, split: str) -> str:
    return _PL[c.form][split].format(s=c.s, p=c.p)


def make_syllogisms(n: int, seed: int, split: str = "dev") -> List[Tuple[str, bool]]:
    """Balanced valid/invalid standard-form syllogisms rendered in NL (labels from the SAT checker on the formal
    form, i.e. independent of the NL parser)."""
    from .syllogism import FORMS, syllogism
    rng = random.Random(seed)
    out: List[Tuple[str, bool]] = []
    want_valid = True
    while len(out) < n:
        mood = "".join(rng.choice(FORMS) for _ in range(3))
        fig = rng.randint(1, 4)
        S, M, P = rng.sample(TERMS, 3)
        prem, concl = syllogism(mood, fig, S, M, P)
        valid = check(prem, concl).valid
        if valid != want_valid:
            continue
        want_valid = not want_valid
        text = " ".join(render_cat(c, split) for c in prem) + " Therefore, " + render_cat(concl, split)[0].lower() + render_cat(concl, split)[1:]
        out.append((text, valid))
    return out

"""Fine-grained arithmetic skill taxonomy, exact programmatic data generation, held-out partitioning, independent
verification and per-skill error analysis.

Why a *skill* taxonomy: aggregate accuracy hides where a model fails. Splitting the input space into skills defined by
operation, operand size and carry/borrow structure turns "accuracy 61%" into "addition with a units carry: 4%", which
is something a data generator can target.

Held-out guarantee (exact, not probabilistic): every prompt string is mapped to a bucket
``b(p) = int(sha1(p)) mod 10``. Buckets 0-1 form the *gate* split (used for promotion decisions), buckets 2-3 the
*final* split (never touched by any decision; only for the final report), bucket 4 the *dev* split (weakness
diagnosis) and buckets 5-9 the *train* split. Because
the split is a function of the prompt itself, no prompt can appear in two splits no matter which seeds are used. Skills with tiny input spaces (1-digit facts: 100 prompts) were
deliberately excluded: a held-out 1-digit fact cannot be inferred from the others, so the tiny model memorised the
train facts and scored ~35% on held-out ones -- measuring memorisation, not skill.

Independent verification: the generator computes the answer with Python integer arithmetic; a candidate example is
accepted only if (i) ``vincent.training.tasks.correct`` (which re-parses the prompt string) and (ii)
``vincent.verifiers.math_equal`` against an answer recomputed from an AST parse of the prompt both agree. Two
separately-implemented parsers must agree with the generator, so a bug or label corruption in any one path is caught.
"""
from __future__ import annotations

import ast
import hashlib
import operator
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from vincent import verifiers
from vincent.training import tasks

Pair = Tuple[str, str]
_OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul}


@dataclass(frozen=True)
class Skill:
    """A region of the input space. ``sample(rng)`` returns operands (a, b) satisfying the skill's constraint."""

    name: str
    op: str
    sample: Callable[[random.Random], Tuple[int, int]]
    description: str


def _rejection(draw: Callable[[random.Random], Tuple[int, int]], ok: Callable[[int, int], bool]) -> Callable[[random.Random], Tuple[int, int]]:
    def f(rng: random.Random) -> Tuple[int, int]:
        for _ in range(10_000):
            a, b = draw(rng)
            if ok(a, b):
                return a, b
        raise RuntimeError("rejection sampler exhausted")  # pragma: no cover - constraints are all satisfiable
    return f


def _two(lo: int, hi: int, lo2: Optional[int] = None, hi2: Optional[int] = None) -> Callable[[random.Random], Tuple[int, int]]:
    return lambda r: (r.randint(lo, hi), r.randint(lo if lo2 is None else lo2, hi if hi2 is None else hi2))


SKILLS: Dict[str, Skill] = {s.name: s for s in [
    Skill("add_2d_nocarry", "+", _rejection(_two(10, 99), lambda a, b: a % 10 + b % 10 < 10 and a // 10 + b // 10 < 10),
          "2-digit + 2-digit, no carry in any column"),
    Skill("add_2d_carry", "+", _rejection(_two(10, 99), lambda a, b: a % 10 + b % 10 >= 10), "2-digit + 2-digit with a units carry"),
    Skill("add_3d", "+", _two(100, 999), "3-digit + 3-digit (operand-size generalisation, any carries)"),
    Skill("sub_2d_noborrow", "-", _rejection(_two(10, 99), lambda a, b: a >= b and a % 10 >= b % 10), "2-digit - 2-digit, a>=b, no borrow"),
    Skill("sub_2d_borrow", "-", _rejection(_two(10, 99), lambda a, b: a > b and a % 10 < b % 10), "2-digit - 2-digit, a>b, units borrow"),
    Skill("sub_neg", "-", _rejection(_two(0, 99), lambda a, b: a < b), "a - b with a < b (negative result)"),
    Skill("mul_2x1", "*", _two(10, 99, 2, 9), "2-digit * 1-digit (2..9)"),
]}
SKILL_NAMES: List[str] = list(SKILLS)
EASY_SKILLS: List[str] = ["add_2d_nocarry", "add_2d_carry", "sub_2d_noborrow"]
SPLITS = ("train", "dev", "gate", "final")


def bucket(prompt: str) -> int:
    return int(hashlib.sha1(prompt.encode()).hexdigest(), 16) % 10


def split_of(prompt: str) -> str:
    b = bucket(prompt)
    return "gate" if b < 2 else "final" if b < 4 else "dev" if b == 4 else "train"


def render(a: int, op: str, b: int) -> Pair:
    return f"{a}{op}{b}=", str(_OPS[op](a, b))


def make(skill: str, n: int, seed: int | str, split: str = "train", unique: Optional[bool] = None) -> List[Pair]:
    """Draw ``n`` examples of ``skill`` whose prompts lie in ``split``. Held-out splits default to unique prompts; if the
    skill's input space is too small the result is shorter than ``n`` (all available prompts)."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split}")
    sk = SKILLS[skill]
    unique = split != "train" if unique is None else unique
    rng = random.Random(f"{skill}|{split}|{seed}")
    out: List[Pair] = []
    seen = set()
    misses = 0
    while len(out) < n and misses < 20_000:
        p, ans = render(*_ab(sk, rng))
        if split_of(p) != split or (unique and p in seen):
            misses += 1
            continue
        seen.add(p)
        out.append((p, ans))
    return out


def _ab(sk: Skill, rng: random.Random) -> Tuple[int, str, int]:
    a, b = sk.sample(rng)
    return a, sk.op, b


def make_mix(skills: Sequence[str], n: int, seed: int | str, split: str = "train", weights: Optional[Sequence[float]] = None) -> List[Pair]:
    """Mixture over skills (uniform unless ``weights``); deterministic in ``seed``."""
    rng = random.Random(f"mix|{split}|{seed}")
    w = list(weights) if weights else [1.0] * len(skills)
    counts = Counter(rng.choices(list(skills), weights=w, k=n))
    out: List[Pair] = []
    for s in skills:
        out += make(s, counts.get(s, 0), f"{seed}|mix", split)
    rng.shuffle(out)
    return out


def skill_of(prompt: str) -> Optional[str]:
    """Inverse map prompt -> skill (the taxonomy is a partition of the operand space it covers)."""
    a, op, b = parse(prompt)
    for s in SKILLS.values():
        if s.op != op:
            continue
        if _member(s.name, a, b):
            return s.name
    return None


def _member(name: str, a: int, b: int) -> bool:
    d2 = lambda x: 10 <= x <= 99  # noqa: E731
    return {
        "add_2d_nocarry": d2(a) and d2(b) and a % 10 + b % 10 < 10 and a // 10 + b // 10 < 10,
        "add_2d_carry": d2(a) and d2(b) and a % 10 + b % 10 >= 10,
        "add_3d": 100 <= a <= 999 and 100 <= b <= 999,
        "sub_2d_noborrow": d2(a) and d2(b) and a >= b and a % 10 >= b % 10,
        "sub_2d_borrow": d2(a) and d2(b) and a > b and a % 10 < b % 10,
        "sub_neg": 0 <= a < b <= 99,
        "mul_2x1": d2(a) and 2 <= b <= 9,
    }[name]


# ------------------------------------------------------------------ verification
def parse(prompt: str) -> Tuple[int, str, int]:
    """AST-based parse of "a<op>b=" (independent of tasks.correct's string scanning)."""
    node = ast.parse(prompt.rstrip("=").strip(), mode="eval").body
    if not isinstance(node, ast.BinOp) or not isinstance(node.left, ast.Constant) or not isinstance(node.right, ast.Constant):
        raise ValueError(f"not a binary arithmetic prompt: {prompt!r}")
    op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}.get(type(node.op))
    if op is None:
        raise ValueError(f"unsupported op in {prompt!r}")
    return int(node.left.value), op, int(node.right.value)


def verify_example(prompt: str, answer: str) -> bool:
    """Accept iff two independent checkers agree with the label (see module docstring)."""
    try:
        a, op, b = parse(prompt)
    except (ValueError, SyntaxError):
        return False
    return bool(tasks.correct(prompt, answer)) and verifiers.math_equal(answer, str(_OPS[op](a, b))).ok


def verify_batch(pairs: Iterable[Pair]) -> Tuple[List[Pair], int]:
    kept, rejected = [], 0
    for p, a in pairs:
        if verify_example(p, a):
            kept.append((p, a))
        else:
            rejected += 1
    return kept, rejected


def corrupt(pairs: Sequence[Pair], seed: int, frac: float = 1.0) -> List[Pair]:
    """Deliberately wrong labels for sabotage experiments: a *systematic* error (gold + 1). Symmetric random offsets
    would be denoised by the per-digit argmax (the mode of each digit stays correct), so they are not a reliable
    sabotage; a consistent bias is learned."""
    rng = random.Random(f"corrupt|{seed}")
    return [(p, str(int(a) + 1) if rng.random() < frac else a) for p, a in pairs]


# ------------------------------------------------------------------ error analysis
def features(prompt: str) -> Dict[str, object]:
    """Fine-grained structural features used for error slicing."""
    a, op, b = parse(prompt)
    res = _OPS[op](a, b)
    carries = 0
    if op == "+":
        c, x, y = 0, a, b
        while x or y:
            c = 1 if (x % 10 + y % 10 + c) >= 10 else 0
            carries += c
            x, y = x // 10, y // 10
    borrow = op == "-" and a >= b and a % 10 < b % 10
    return {"op": op, "len_a": len(str(a)), "len_b": len(str(b)), "carries": carries, "borrow": borrow,
            "negative": res < 0, "len_result": len(str(abs(res)))}


def _no_carry_sum(a: int, b: int) -> int:
    out, place = 0, 1
    while a or b:
        out += ((a % 10 + b % 10) % 10) * place
        a, b, place = a // 10, b // 10, place * 10
    return out


def _no_borrow_diff(a: int, b: int) -> int:
    out, place = 0, 1
    while a or b:
        out += abs(a % 10 - b % 10) * place
        a, b, place = a // 10, b // 10, place * 10
    return out


def error_type(prompt: str, pred: str) -> str:
    """Classify a model answer: correct | non_numeric | sign_error | dropped_carry | borrow_error | off_by_power10 |
    near_miss | length_error | other."""
    a, op, b = parse(prompt)
    gold = _OPS[op](a, b)
    s = pred.strip()
    try:
        v = int(s)
    except ValueError:
        return "non_numeric"
    if v == gold:
        return "correct"
    if gold != 0 and v == -gold:
        return "sign_error"
    if op == "+" and v == _no_carry_sum(a, b):
        return "dropped_carry"
    if op == "-" and a >= b and v == _no_borrow_diff(a, b):
        return "borrow_error"
    if abs(v - gold) in (10, 100, 1000):
        return "off_by_power10"
    if abs(v - gold) <= 2:
        return "near_miss"
    if len(str(abs(v))) != len(str(abs(gold))):
        return "length_error"
    return "other"


def error_analysis(prompts: Sequence[str], preds: Sequence[str]) -> Dict[str, object]:
    """Per-skill accuracy, error-type histogram per skill, and error rate sliced by each structural feature value."""
    by_skill: Dict[str, List[bool]] = defaultdict(list)
    types: Dict[str, Counter] = defaultdict(Counter)
    feat: Dict[str, Dict[str, List[bool]]] = defaultdict(lambda: defaultdict(list))
    for p, o in zip(prompts, preds):
        s = skill_of(p) or "unknown"
        t = error_type(p, o)
        ok = t == "correct"
        by_skill[s].append(ok)
        if not ok:
            types[s][t] += 1
        for k, v in features(p).items():
            feat[k][str(v)].append(ok)
    return {
        "skills": {s: {"n": len(v), "acc": sum(v) / len(v)} for s, v in by_skill.items()},
        "error_types": {s: dict(c) for s, c in types.items()},
        "feature_error_rate": {k: {val: {"n": len(v), "err": 1 - sum(v) / len(v)} for val, v in sorted(d.items())}
                               for k, d in feat.items()},
    }

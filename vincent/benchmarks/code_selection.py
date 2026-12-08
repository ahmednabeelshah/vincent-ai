"""Rank candidate programs with independently generated inputs (no hidden cases, no reference).

Why: on ``reasoning_bench`` almost every known wrong program passes the visible example, so
"first sample that passes the visible example" cannot tell samples apart. Here each candidate is run
in the real sandbox (``code_checks.run_outputs``) on inputs generated from the task's *input schema*
as written in the problem statement (types, ranges, the size bound the statement states), and judged by

1. the visible example from the question (the only expected value used),
2. reference-free properties that follow from the statement (types/ranges, an exact-mean identity,
   interval-merge invariants, boundary rules the statement spells out, no crash, finishes within the
   time limit at the size the statement allows), and
3. cross-sample differential agreement: valid candidates are clustered by their outputs on the
   generated inputs, and the cluster holding the most *samples* wins (CodeT/AlphaCode-style).

The hidden contract cases (index >= 1) are never read here. Input schemas are written per entry point
from the question text only; they are listed in ``SCHEMAS`` for audit.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import time
from dataclasses import dataclass, field

from ..code_checks import run_outputs
from ..engine.reasoning import beta_gt_half
from .reasoning_bench import extract_single_code

MOD = 10 ** 9 + 7


def _nested(r: random.Random, depth: int = 0) -> str:
    out = ""
    for _ in range(r.randint(0, 3 if depth < 3 else 0)):
        o, c = r.choice(("()", "[]", "{}"))
        out += r.choice(("", "x")) + o + _nested(r, depth + 1) + c
    return out


def _balanced(r: random.Random) -> list:
    """Brackets plus other characters: random strings, well-nested strings, and single edits of them."""
    out = [''.join(r.choice("()[]{}ab") for _ in range(r.randint(0, 10))) for _ in range(6)]
    for _ in range(10):
        s = list(_nested(r))
        if s and r.random() < 0.7:
            i, j = r.randrange(len(s)), r.randrange(len(s))
            edit = r.choice(("swap", "drop", "dup"))
            if edit == "swap":
                s[i], s[j] = s[j], s[i]
            elif edit == "drop":
                del s[i]
            else:
                s.insert(i, s[j])
        out.append(''.join(s))
    return [[x] for x in out]


def _binom(r: random.Random) -> list:
    out = []
    for _ in range(12):
        n = r.randint(0, 25)
        out.append([n, r.randint(-3, n + 3)])
    return out + [[200000, 100000], [200000, -1]]          # statement: 0 <= n <= 200000, any integer k


def _inversions(r: random.Random) -> list:
    out = [[[r.randint(0, 5) for _ in range(r.randint(0, 9))]] for _ in range(12)]
    return out + [[[r.randint(0, 10 ** 6) for _ in range(20000)]]]  # statement: len(a) can be 20000


def _subsets(r: random.Random) -> list:
    out = [[[r.randint(1, 5) for _ in range(r.randint(0, 8))], r.randint(0, 14)] for _ in range(12)]
    return out + [[[r.randint(1, 9) for _ in range(60)], 120]]       # statement: len(nums) can be 60


def _graph(r: random.Random) -> list:
    out = []
    for _ in range(14):
        n = r.randint(1, 7)
        edges = [[r.randrange(n), r.randrange(n), r.randint(0, 9)] for _ in range(r.randint(0, 2 * n))]
        out.append([n, edges, r.randrange(n), r.randrange(n)])
    return out


def _intervals(r: random.Random) -> list:
    out = []
    for _ in range(14):
        iv = []
        for _ in range(r.randint(0, 6)):
            a = r.randint(0, 12)
            iv.append([a, a + r.randint(0, 4)])
        out.append([iv])
    return out


def _coins(r: random.Random) -> list:
    return [[sorted(r.sample(range(1, 11), r.randint(1, 4))), r.randint(0, 30)] for _ in range(14)]


def _mean(r: random.Random) -> list:
    out = [[[r.randint(-10 ** 6, 10 ** 6) for _ in range(r.randint(1, 7))]] for _ in range(10)]
    return out + [[[r.randint(-10 ** 18, 10 ** 18) for _ in range(r.randint(2, 7))]] for _ in range(4)]  # "integers": unbounded


# ---------------------------------------------------------------- reference-free properties
def _p_bool(args, y):
    return isinstance(y, bool) and (y or any(c in args[0] for c in "()[]{}"))   # no brackets -> balanced


def _p_binom(args, y):
    n, k = args
    return isinstance(y, int) and 0 <= y < MOD and (y == 0 if (k < 0 or k > n) else True) and (y == 1 if k in (0, n) and 0 <= k <= n else True)


def _p_inv(args, y):
    n = len(args[0])
    return isinstance(y, int) and 0 <= y <= n * (n - 1) // 2


def _p_subsets(args, y):
    return isinstance(y, int) and y >= 0 and (y >= 1 if args[1] == 0 else True)


def _p_path(args, y):
    n, edges, s, t = args
    return isinstance(y, int) and y >= -1 and (y == 0 if s == t else True)


def _p_merge(args, y):
    iv = args[0]
    if not isinstance(y, list) or any(not (isinstance(p, list) and len(p) == 2 and p[0] <= p[1]) for p in y):
        return False
    if any(y[i][1] >= y[i + 1][0] for i in range(len(y) - 1)):      # sorted, disjoint and not touching
        return False
    if any(not any(p[0] <= a and b <= p[1] for p in y) for a, b in iv):  # covers every input interval
        return False
    ends = {a for a, _ in iv} | {b for _, b in iv}
    return all(p[0] in ends and p[1] in ends for p in y)


def _p_mean(args, y):
    nums = args[0]
    return (isinstance(y, list) and len(y) == 2 and all(isinstance(v, int) for v in y) and y[1] > 0
            and math.gcd(y[0], y[1]) == 1 and y[0] * len(nums) == sum(nums) * y[1])


def _p_coins(args, y):
    return isinstance(y, int) and -1 <= y <= args[1] and (y == 0 if args[1] == 0 else True)


SCHEMAS = {
    # entry point: (input generator from the statement, reference-free property)
    "is_balanced": (_balanced, _p_bool),
    "binom_mod": (_binom, _p_binom),
    "count_inversions": (_inversions, _p_inv),
    "count_subsets": (_subsets, _p_subsets),
    "shortest_path": (_graph, _p_path),
    "merge_intervals": (_intervals, _p_merge),
    "min_coins": (_coins, _p_coins),
    "exact_mean": (_mean, _p_mean),
}


def generated_inputs(task: dict, seed: int = 0) -> list:
    entry = task["contract"]["entry_point"]
    gen = SCHEMAS[entry][0]
    r = random.Random(int(hashlib.sha256(f"{task['id']}:{seed}".encode()).hexdigest()[:12], 16))
    return gen(r)


@dataclass
class Profile:
    """Behaviour of one distinct program on the visible example + generated inputs."""
    visible_ok: bool
    valid: bool
    signature: str | None
    reasons: list = field(default_factory=list)


class Prober:
    """Caches sandbox behaviour per (task, program). Counts real sandbox executions and wall time."""

    def __init__(self, seconds: float = 2.0, seed: int = 0):
        self.seconds, self.seed = seconds, seed
        self.cache: dict = {}
        self.executions = 0
        self.wall = 0.0

    def profile(self, code: str | None, task: dict) -> Profile:
        if code is None:
            return Profile(False, False, None, ["no single code block"])
        key = (task["id"], hashlib.sha256(code.encode()).hexdigest())
        if key in self.cache:
            return self.cache[key]
        visible = task["contract"]["cases"][0]       # stated in the question itself
        inputs = generated_inputs(task, self.seed)
        entry = task["contract"]["entry_point"]
        prop = SCHEMAS[entry][1]
        t0 = time.perf_counter()
        outs = run_outputs(code, entry, [visible["args"]] + inputs, self.seconds)
        self.wall += time.perf_counter() - t0
        self.executions += len(outs)
        reasons = []
        visible_ok = outs[0] == json.dumps(visible["expected"], sort_keys=True, separators=(",", ":"))
        if not visible_ok:
            reasons.append("visible example")
        for args, o in zip(inputs, outs[1:]):
            if o.startswith("!"):
                reasons.append(o[1:])
            elif not prop(args, json.loads(o)):
                reasons.append("property")
        sig = hashlib.sha256("\x1f".join(outs[1:]).encode()).hexdigest()[:16]
        p = Profile(visible_ok, visible_ok and not reasons, sig, sorted(set(reasons)))
        self.cache[key] = p
        return p


def select(replies: list, task: dict, prober: Prober) -> dict:
    """Pick one reply: largest cluster (by sample count) of valid candidates with identical outputs on
    the generated inputs; else the first visible-passing reply; else the first reply."""
    profiles = [prober.profile(extract_single_code(r), task) for r in replies]
    clusters: dict = {}
    for i, p in enumerate(profiles):
        if p.valid:
            clusters.setdefault(p.signature, []).append(i)
    if clusters:
        best = max(clusters.values(), key=lambda idx: (len(idx), -idx[0]))
        return {"index": best[0], "rule": "cluster", "agree": len(best), "valid": sum(map(len, clusters.values()))}
    vis = [i for i, p in enumerate(profiles) if p.visible_ok]
    if vis:
        return {"index": vis[0], "rule": "visible", "agree": 0, "valid": 0}
    return {"index": 0, "rule": "first", "agree": 0, "valid": 0}


def sample_until_agreement(draw, task: dict, prober: Prober, max_samples: int, tau: float | None = None,
                           min_samples: int = 2) -> dict:
    """Early stopping for code, mirroring ``adaptive_consistency``: stop once the leading valid
    cluster's Beta posterior of holding the majority reaches tau. Invalid samples count in n."""
    tau = tau if tau is not None else (0.85 if max_samples <= 3 else 0.95)
    replies = []
    for n in range(1, max_samples + 1):
        replies.append(draw())
        if n >= min_samples:
            s = select(replies, task, prober)
            if s["rule"] == "cluster" and beta_gt_half(s["agree"], n) >= tau:
                break
    s = select(replies, task, prober)
    return {"text": replies[s["index"]], "samples": len(replies), **s}

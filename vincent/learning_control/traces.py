"""Python-trace tasks for the matched learning control.

Same eight families, prompt format and option machinery as the native diagnostic v2 (experiments/native_diagnostic_v2),
but with a wider parameter space for training. Every answer is the output of really executing the snippet; every scratch
trace is verified to end at that same value. Training programs never share source text with the evaluation sets.
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Set

from experiments.native_diagnostic_v2 import tasks as V2
from experiments.native_diagnostic_v2.tasks import LETTERS, NL, run_snippet

FAMILIES = V2.FAMILIES
MAX_TRACE_CHARS = 100      # keeps prompt + trace inside a 256-token CPU context


def _sample(name: str, rng: random.Random, wide: bool) -> Dict:
    """One program of the family: source, true value, plausible wrong values and a step-by-step trace."""
    if name == "list_index":
        n = rng.randint(3, 7 if wide else 5)
        xs = [rng.randint(1, 20 if wide else 9) for _ in range(n)]
        i = rng.randint(1, n)
        src = f"x={xs}{NL}print(x[-{i}]+len(x))"
        v = xs[-i]
        trace, tv = f"x[-{i}]={v} len={n} sum={v + n}", v + n
        wrong = [xs[i - 1 if i < n else 0] + n, v + n - 1, v]
    elif name == "dict_get":
        a, d = rng.randint(1, 30 if wide else 9), rng.randint(2, 30 if wide else 9)
        src = f"d={{'a':{a}}}{NL}print(d.get('b',{d})-d['a'])"
        trace, tv = f"get={d} a={a} diff={d - a}", d - a
        wrong = [d + a, a - d, d]
    elif name == "loop_even":
        n = rng.randint(3, 7 if wide else 5)
        xs = [rng.randint(1, 25 if wide else 12) for _ in range(n)]
        src = f"s=0{NL}for n in {xs}:{NL} if n%2==0: s+=n{NL}print(s)"
        s, parts = 0, []
        for v in xs:
            if v % 2 == 0:
                s += v
                parts.append(f"{v} even s={s}")
            else:
                parts.append(f"{v} odd s={s}")
        trace, tv = "; ".join(parts), s
        wrong = [sum(xs), sum(v for v in xs if v % 2), sum(xs) - s + 1]
    elif name == "while_count":
        k, m = rng.randint(2, 9 if wide else 5), rng.randint(8 if wide else 10, 80 if wide else 30)
        src = f"i=0{NL}while i*{k}<{m}:{NL} i+=1{NL}print(i)"
        i, parts = 0, []
        while i * k < m:
            parts.append(f"{i}*{k}={i * k}<{m}")
            i += 1
        parts.append(f"{i}*{k}={i * k}>={m}")
        trace, tv = "; ".join(parts), i
        wrong = [m // k, m // k + 1, m // k - 1]
    elif name == "slice_sum":
        n = rng.randint(5, 7 if wide else 5)
        xs = [rng.randint(1, 15 if wide else 9) for _ in range(n)]
        a = rng.randint(0, 2 if not wide else 3)
        b = min(n, a + rng.randint(2, 3 if not wide else 4))
        src = f"x={xs}{NL}print(sum(x[{a}:{b}]))"
        sl = xs[a:b]
        trace, tv = f"x[{a}:{b}]={sl} sum={sum(sl)}", sum(sl)
        wrong = [sum(xs[a:b + 1]), sum(xs[a + 1:b]), sum(xs[a:b - 1])]
    elif name == "string_count":
        alpha = "abcd" if wide else "abc"
        s = "".join(rng.choice(alpha) for _ in range(rng.randint(5, 12 if wide else 9)))
        c = rng.choice(alpha)
        src = f"s='{s}'{NL}print(len(s)+s.count('{c}'))"
        trace, tv = f"len={len(s)} count={s.count(c)} sum={len(s) + s.count(c)}", len(s) + s.count(c)
        wrong = [len(s), s.count(c), len(s) + s.count(c) - 1]
    elif name == "factorial_mod":
        n, m = rng.randint(3, 8 if wide else 6), rng.randint(5, 30 if wide else 11)
        src = f"def f(n):{NL} r=1{NL} for i in range(1,n+1):{NL}  r*=i{NL} return r{NL}print(f({n})%{m})"
        r, parts = 1, []
        for i in range(1, n + 1):
            r *= i
            parts.append(f"{i}!={r}")
        trace, tv = "; ".join(parts) + f"; {r}%{m}={r % m}", r % m
        wrong = [r, (r // n) % m, (r + 1) % m]
    elif name == "cond_chain":
        a, b = rng.randint(1, 30 if wide else 20), rng.randint(1, 30 if wide else 20)
        src = f"a={a}{NL}b={b}{NL}if a>b:{NL} r=a-b{NL}elif a<b:{NL} r=b-a{NL}else:{NL} r=0{NL}print(r)"
        rel = ">" if a > b else "<" if a < b else "="
        trace, tv = f"a{rel}b r={abs(a - b)}", abs(a - b)
        wrong = [a + b, abs(a - b) + 1, max(a, b)]
    else:
        raise ValueError(name)
    ans = int(run_snippet(src))
    if tv != ans:
        raise AssertionError(f"trace for {name} derives {tv} but the snippet prints {ans}: {trace!r}")
    return {"family": name, "source": src, "answer": ans, "wrong": wrong, "trace": f"{trace} ans={ans}"}


def _finish(raw: Dict, rng: random.Random, idx: int) -> Optional[Dict]:
    ans = raw["answer"]
    pool: List[int] = []
    for w in raw["wrong"] + [ans + 1, ans - 1, ans + 2, ans - 2, ans * 2, ans + 3]:
        if w != ans and w >= 0 and w not in pool:
            pool.append(w)
    if len(pool) < 3 or len(raw["trace"]) > MAX_TRACE_CHARS:
        return None
    opts = [ans] + pool[:3]
    rng.shuffle(opts)
    return {"id": f"{raw['family']}-{idx:05d}", "family": raw["family"], "source": raw["source"],
            "options": [str(o) for o in opts], "answer_index": opts.index(ans), "trace": raw["trace"], "value": ans}


def generate(n: int, seed: int, *, wide: bool = True, exclude_sources: Optional[Set[str]] = None,
             families: Sequence[str] = FAMILIES) -> List[Dict]:
    """n tasks, round-robin over families (a family whose program space is used up drops out), never reusing a source."""
    if n <= 0:
        raise ValueError("n must be positive")
    rng = random.Random(seed)
    seen: Set[str] = set(exclude_sources or ())
    out: List[Dict] = []
    fams = list(families)
    misses = {f: 0 for f in fams}
    turn = 0
    while len(out) < n:
        if not fams:
            raise RuntimeError("program space exhausted for the requested size")
        fam = fams[turn % len(fams)]
        turn += 1
        raw = _sample(fam, rng, wide)
        task = None if raw["source"] in seen else _finish(raw, rng, len(out))
        if task is None:
            misses[fam] += 1
            if misses[fam] > 3000:           # this family has no unused programs left: drop it from the rotation
                fams.remove(fam)
            continue
        misses[fam] = 0
        seen.add(raw["source"])
        out.append(task)
    return out


def sources(tasks: Sequence[Dict]) -> Set[str]:
    return {t["source"] for t in tasks}


def response_text(task: Dict, mode: str, answer_index: Optional[int] = None) -> str:
    """Target text for the assistant turn. 'letter' = one option letter; 'trace' = steps, then the value, then the letter."""
    idx = task["answer_index"] if answer_index is None else answer_index
    if mode == "letter":
        return LETTERS[idx]
    if mode == "trace":
        return f"{task['trace']}|{LETTERS[idx]}"
    raise ValueError(mode)

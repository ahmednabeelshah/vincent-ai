"""Step-level search algorithms over the `core` interfaces. Every function takes a `Ctx` (budget in step
generations, value function, verifier hook) and a problem, and returns a `SearchResult` via `ctx.result`.

Algorithms
----------
* best_of_n            -- N independent rollouts; pick by verifier, else by value (ORM/PRM).
* self_consistency     -- N rollouts, plurality vote over answers; `tau` enables uncertainty-aware early stop
                          (stop when P(p_top > 1/2 | votes) >= tau under a Beta(k+1, n-k+1) posterior).
* beam_search          -- step-level beam: expand each beam with `expand` samples, keep top `width` by value.
* tot_bfs              -- Tree of Thoughts BFS: like beam but dedupes states (transpositions) and prunes v < threshold.
* tot_dfs              -- Tree of Thoughts DFS: expand best-first-child depth-first, prune v < threshold, backtrack
                          on dead ends; restarts from the root while budget remains.
* backtracking_search  -- *dynamic backtracking*: lazy single-sample path; revert when the verifier rejects a step,
                          the value falls below `threshold`, or drops by more than `drop` versus the parent.
* mcts                 -- Monte Carlo Tree Search with UCT or PUCT selection, value (PRM) or rollout leaf
                          evaluation, mean value backup, dead-subtree propagation, optional visit-share early stop.
* uncertainty_stepwise -- per-step adaptive sampling: sample k_min next steps; if they disagree (vote share < agree)
                          sample up to k_max and pick by value; i.e. spend compute only where the policy is uncertain.
* adaptive_depth       -- escalation ladder (cheap -> expensive searches sharing one budget), stopping as soon as
                          the confidence (verified / vote share / value) exceeds tau: adaptive reasoning depth.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .core import Ctx, SearchResult, Steps


def beta_gt_half(k: int, n: int, grid: int = 400) -> float:
    """P(theta > 1/2) for theta ~ Beta(k+1, n-k+1) (posterior of the top answer's frequency, uniform prior)."""
    num = den = 0.0
    for i in range(1, grid):
        x = i / grid
        p = math.exp(k * math.log(x) + (n - k) * math.log1p(-x))
        den += p
        if x > 0.5:
            num += p
    return num / den if den else 0.0


def _children(ctx: Ctx, problem: Any, steps: Steps, k: int) -> List[Tuple[Steps, float]]:
    """Sample k next steps, merge duplicates (prior = empirical frequency), drop verifier-rejected steps."""
    props = ctx.propose(problem, steps, k)
    cnt = Counter(p.text for p in props)
    out = []
    for t, c in cnt.items():
        s = steps + (t,)
        if ctx.step_ok(problem, s):
            out.append((s, c / max(1, len(props))))
    return out


def rollout(ctx: Ctx, problem: Any, prefix: Steps = (), check: bool = False, max_len: int = 64) -> Steps:
    """Sample one step at a time until terminal (or budget). With check=True a rejected step is resampled."""
    s = prefix
    tries = 0
    while not ctx.domain.is_terminal(problem, s) and len(s) < max_len:
        p = ctx.propose(problem, s, 1)
        if not p:
            break
        nxt = s + (p[0].text,)
        if check and not ctx.step_ok(problem, nxt) and tries < 3:
            tries += 1
            continue
        s, tries = nxt, 0
    return s


def best_of_n(ctx: Ctx, problem: Any, n: int, select: str = "value") -> SearchResult:
    for _ in range(n):
        s = rollout(ctx, problem)
        if ctx.domain.is_terminal(problem, s):
            ctx.register(problem, s)
        if ctx.done():
            break
    return ctx.result(problem, select, {"method": "best_of_n"})


def self_consistency(ctx: Ctx, problem: Any, n: int, tau: Optional[float] = None, min_n: int = 2) -> SearchResult:
    votes: Counter = Counter()
    m = 0
    for _ in range(n):
        s = rollout(ctx, problem)
        if not ctx.domain.is_terminal(problem, s):
            break
        ctx.register(problem, s)
        votes[ctx.domain.answer(problem, s)] += 1
        m += 1
        if ctx.solved:
            break
        if tau is not None and m >= min_n and beta_gt_half(votes.most_common(1)[0][1], m) >= tau:
            break
    return ctx.result(problem, "vote", {"method": "self_consistency", "samples": m})


def _level_search(ctx: Ctx, problem: Any, width: int, expand: int, dedupe: bool, threshold: float) -> None:
    beams: List[Steps] = [()]
    seen = set()
    while beams and not ctx.done():
        cands: List[Steps] = []
        for b in beams:
            for s, _ in _children(ctx, problem, b, expand):
                if ctx.domain.is_terminal(problem, s):
                    ctx.register(problem, s)
                    continue
                if dedupe:
                    key = ctx.domain.key(problem, s)
                    if key in seen:
                        continue
                    seen.add(key)
                cands.append(s)
            if ctx.done():
                break
        if ctx.solved:
            return
        vals = ctx.values(problem, cands)
        ranked = sorted((x for x in zip(vals, cands) if x[0] >= threshold), key=lambda x: -x[0])
        beams = [s for _, s in ranked[:width]]


def beam_search(ctx: Ctx, problem: Any, width: int = 4, expand: int = 4) -> SearchResult:
    _level_search(ctx, problem, width, expand, dedupe=False, threshold=-1.0)
    return ctx.result(problem, "value", {"method": "beam"})


def tot_bfs(ctx: Ctx, problem: Any, breadth: int = 4, k: int = 4, threshold: float = 0.05) -> SearchResult:
    _level_search(ctx, problem, breadth, k, dedupe=True, threshold=threshold)
    return ctx.result(problem, "value", {"method": "tot_bfs"})


def tot_dfs(ctx: Ctx, problem: Any, k: int = 3, threshold: float = 0.05) -> SearchResult:
    seen = set()
    stack: List[Steps] = []
    expansions = 0
    while not ctx.done():
        if not stack:
            stack = [()]
        node = stack.pop()
        expansions += 1
        kids = []
        for s, _ in _children(ctx, problem, node, k):
            if ctx.domain.is_terminal(problem, s):
                ctx.register(problem, s)
            else:
                key = ctx.domain.key(problem, s)
                if key not in seen:
                    seen.add(key)
                    kids.append(s)
        if ctx.solved:
            break
        vals = ctx.values(problem, kids)
        stack.extend(s for v, s in sorted(zip(vals, kids)) if v >= threshold)   # best child popped first
    return ctx.result(problem, "value", {"method": "tot_dfs", "expansions": expansions})


def backtracking_search(ctx: Ctx, problem: Any, threshold: float = 0.1, drop: float = 0.5,
                        retries: int = 2) -> SearchResult:
    path: List[Tuple[Steps, float]] = [((), 1.0)]
    fails: Counter = Counter()
    dead = set()
    reverts = 0
    while not ctx.done():
        cur, cur_v = path[-1]
        p = ctx.propose(problem, cur, 1)
        if not p:
            break
        s = cur + (p[0].text,)
        if ctx.domain.is_terminal(problem, s):
            ctx.register(problem, s)
            bad = not ctx.solved
        else:
            ok = ctx.step_ok(problem, s) and ctx.domain.key(problem, s) not in dead
            v = ctx.values(problem, [s])[0] if ok else 0.0
            bad = (not ok) or v < threshold or v < cur_v - drop
            if not bad:
                path.append((s, v))
                continue
        if ctx.solved:
            break
        fails[cur] += 1
        if fails[cur] > retries:                       # this node is exhausted: revert one level
            reverts += 1
            if cur:
                dead.add(ctx.domain.key(problem, cur))
                path.pop()
            else:
                fails.clear()
    return ctx.result(problem, "value", {"method": "backtracking", "reverts": reverts})


@dataclass
class _Node:
    steps: Steps
    prior: float = 1.0
    n: int = 0
    w: float = 0.0
    children: Optional[List["_Node"]] = None
    dead: bool = False
    terminal: bool = False

    def q(self, fpu: float) -> float:
        return self.w / self.n if self.n else fpu


def mcts(ctx: Ctx, problem: Any, k: int = 4, c: float = 1.0, variant: str = "puct", leaf: str = "value",
         early_stop: Optional[float] = None, min_sims: int = 8) -> SearchResult:
    """UCT:  a* = argmax_a Q(s,a) + c sqrt(ln N(s) / N(s,a))  (unvisited first)
    PUCT: a* = argmax_a Q(s,a) + c P(s,a) sqrt(N(s)) / (1 + N(s,a)),  P = empirical proposal frequency.
    Leaf value: value fn (PRM) of the leaf, or score of one rollout. Backup: N += 1, W += v on the path."""
    root = _Node(())
    sims, max_sims = 0, 4 * ctx.budget.max_gens + 16      # cap guards against re-selecting scored terminals
    while not ctx.done() and not root.dead and sims < max_sims:
        node, path = root, [root]
        while node.children is not None and not node.terminal:
            live = [ch for ch in node.children if not ch.dead]
            if not live:
                node.dead = True
                break
            fpu = node.q(0.5)
            if variant == "uct":
                unv = [ch for ch in live if ch.n == 0]
                node = unv[0] if unv else max(live, key=lambda ch: ch.q(fpu) + c * math.sqrt(math.log(node.n + 1) / ch.n))
            else:
                node = max(live, key=lambda ch: ch.q(fpu) + c * ch.prior * math.sqrt(node.n + 1) / (1 + ch.n))
            path.append(node)
        if node.dead:
            for x in reversed(path[:-1]):
                if x.children is not None and all(ch.dead for ch in x.children):
                    x.dead = True
            continue
        if node.terminal:
            v = ctx.register(problem, node.steps)
            if ctx.verifier is not None and ctx.final_check and v == 0.0:
                node.dead = True
        else:
            kids = _children(ctx, problem, node.steps, k)
            if not kids:
                if ctx.budget.remaining() <= 0:
                    break
                node.dead, v = True, 0.0
            else:
                node.children = []
                for s, pr in kids:
                    term = ctx.domain.is_terminal(problem, s)
                    ch = _Node(s, pr, terminal=term)
                    if term and ctx.register(problem, s) == 0.0 and ctx.verifier is not None and ctx.final_check:
                        ch.dead = True
                    node.children.append(ch)
                if ctx.solved:
                    break
                if leaf == "rollout":
                    r = rollout(ctx, problem, node.steps)
                    v = ctx.register(problem, r) if ctx.domain.is_terminal(problem, r) else 0.0
                else:
                    v = ctx.values(problem, [node.steps])[0] if node.steps else 0.5
        for x in path:
            x.n += 1
            x.w += v
        sims += 1
        if early_stop is not None and sims >= min_sims and root.children:
            top = max(ch.n for ch in root.children)
            if top / max(1, sum(ch.n for ch in root.children)) >= early_stop:
                break
    return ctx.result(problem, "value", {"method": f"mcts_{variant}", "sims": sims})


def uncertainty_stepwise(ctx: Ctx, problem: Any, k_min: int = 2, k_max: int = 6, agree: float = 0.99,
                         select: str = "vote") -> SearchResult:
    """Uncertainty-aware decoding: per step, if the k_min samples agree commit to it, else widen to k_max and take
    the most frequent (or highest-value) step. Repeats whole passes while budget remains; final vote."""
    widened = passes = 0
    while not ctx.done():
        s: Steps = ()
        while not ctx.domain.is_terminal(problem, s):
            props = ctx.propose(problem, s, k_min)
            if not props:
                break
            cnt = Counter(p.text for p in props)
            if cnt.most_common(1)[0][1] / len(props) < agree:
                widened += 1
                props += ctx.propose(problem, s, k_max - k_min)
                cnt = Counter(p.text for p in props)
            opts = [s + (t,) for t, _ in cnt.most_common() if ctx.step_ok(problem, s + (t,))] or [s + (cnt.most_common(1)[0][0],)]
            if ctx.value is not None and len(opts) > 1 and select == "value":
                vals = ctx.values(problem, opts)
                s = opts[max(range(len(opts)), key=lambda i: vals[i])]
            else:
                s = opts[0]
        if not ctx.domain.is_terminal(problem, s):
            break
        ctx.register(problem, s)
        passes += 1
    return ctx.result(problem, "vote", {"method": "uncertainty_stepwise", "widened": widened, "passes": passes})


def adaptive_depth(ctx: Ctx, problem: Any, stages: Sequence[Tuple[str, Callable[[Ctx, Any], SearchResult]]],
                   tau: float = 0.8) -> SearchResult:
    """Run stages in order of cost on one shared budget; stop at the first whose confidence >= tau."""
    res = SearchResult((), None, 0.0, None, 0, 0)
    used = []
    for name, fn in stages:
        if ctx.done() and not ctx.solved:
            break
        res = fn(ctx, problem)
        used.append(name)
        conf = 1.0 if ctx.solved else res.score
        if conf >= tau:
            break
    res.info.update({"stages": used})
    return res


def graph_of_thoughts(ctx: Ctx, problem: Any, width: int = 4, k: int = 4, refine_below: float = 0.3,
                      rounds: int = 12) -> SearchResult:
    """Graph of Thoughts (Besta et al. 2024) with three operations on a DAG of thoughts keyed by state:
    * Generate  -- sample k successor steps from each frontier thought;
    * Aggregate -- thoughts reaching the same state (different parents) are merged into one node: evidence
                   (sample frequency) is pooled (transposition-graph merge);
    * Refine    -- a thought scored below `refine_below` is re-generated from its parent (one extra sample)
                   instead of being dropped, spending a little budget to repair low-value thoughts.
    Frontier = top-`width` aggregated thoughts by value * (1 + pooled frequency)."""
    frontier: List[Steps] = [()]
    seen = set()
    refined = merged = 0
    for _ in range(rounds):
        if not frontier or ctx.done():
            break
        pool: Dict[Any, Tuple[Steps, float]] = {}
        for b in frontier:
            for s, pr in _children(ctx, problem, b, k):
                if ctx.domain.is_terminal(problem, s):
                    ctx.register(problem, s)
                    continue
                key = ctx.domain.key(problem, s)
                if key in pool:
                    merged += 1
                    pool[key] = (pool[key][0], pool[key][1] + pr)
                elif key not in seen:
                    pool[key] = (s, pr)
            if ctx.done():
                break
        if ctx.solved:
            break
        keys, items = list(pool), list(pool.values())
        vals = ctx.values(problem, [s for s, _ in items])
        nxt = []
        for key, (s, ev), v in zip(keys, items, vals):
            if v < refine_below and not ctx.done():
                alt = _children(ctx, problem, s[:-1], 1)
                if alt and not ctx.domain.is_terminal(problem, alt[0][0]):
                    v2 = ctx.values(problem, [alt[0][0]])[0]
                    refined += 1
                    if v2 > v:
                        s, v = alt[0][0], v2
            nxt.append((v * (1 + ev), s, key))
        nxt.sort(key=lambda x: -x[0])
        frontier = [s for _, s, _ in nxt[:width]]
        seen.update(key for _, _, key in nxt)
    return ctx.result(problem, "value", {"method": "got", "merged": merged, "refined": refined})

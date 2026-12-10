"""Verified-only learning data construction and audits (Workstream 3).

Every label here comes from an independent checker, never from a model's own claim. A record is
``ok=True`` only when the checker passed it. It is ``ok=False`` only when the checker *definitively* rejected
it. ``skipped`` / unverifiable records are excluded from every dataset this module builds.

Components. Each extends existing infrastructure; it does not replace it:

* :class:`AdaptiveSampler`. An online Beta(a, b) posterior of the pass rate per skill bucket. Thompson
  sampling targets buckets whose sampled pass rate is closest to ``target`` (default 0.5, where p(1 - p) and
  hence the GRPO/SFT learning signal peak). This is the online counterpart of ``strategies.band_filter``,
  which uses a static band.
* :class:`FailureCurriculum`. Turns verified failures into generation quotas per bucket
  (∝ (failure rate + floor)^gamma × failure count share). It generates *new* items through caller-supplied
  generators, in a seed namespace disjoint from evaluation seeds. Any item whose text appears in, or shares an
  8-gram with, the protected evaluation set is refused.
* :func:`mine_hard_negatives`. Checker-rejected responses only, ranked by hardness: the policy log-likelihood
  when given, else near-miss closeness (a partial score, e.g. the fraction of hidden cases passed, or numeric
  closeness).
* :func:`build_preference_pairs`. Builds (prompt, chosen, rejected) triples where chosen passes the checker
  and is clean under the static reward-hacking scan, and rejected failed definitively. It optionally balances
  length so the preference does not teach "longer is better", and reports the residual length bias.
* :class:`RewardHackingMonitor`. Per-record cross-verification (a primary/visible verifier vs an independent
  held-out verifier) plus the static scans in ``security.reward_hacking``. Checkpoint-level Goodhart detection:
  training reward rising while held-out accuracy does not, and reward–length correlation drift.
* :func:`retention_report`. Paired before/after comparison on a fixed retention set, giving the forgetting
  rate, gain rate and an exact McNemar p-value. A regression is flagged when the p-value is below alpha and
  the accuracy drop exceeds ``tolerance``.
* :func:`select_efficient_trajectories`. Among verified-correct trajectories per prompt, keeps the shortest
  ``k`` with distinct final answers or derivations, and reports the token savings vs a random verified-correct
  choice.
"""
from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Hashable, Iterable, List, Optional, Sequence, Set, Tuple


@dataclass
class VerifiedRecord:
    prompt: str
    response: str
    ok: Optional[bool]                      # True passed / False definitively failed / None unverifiable
    bucket: Hashable = "default"
    partial: Optional[float] = None         # checker partial credit in [0, 1] (cases passed, closeness)
    logprob: Optional[float] = None         # policy log-likelihood of the response (for hardness)
    tokens: Optional[int] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_tokens(self) -> int:
        return self.tokens if self.tokens is not None else max(1, len(self.response.split()))


def verified(records: Iterable[VerifiedRecord]) -> List[VerifiedRecord]:
    """Drop unverifiable records (ok is None)."""
    return [r for r in records if r.ok is not None]


# ------------------------------------------------------------------ adaptive difficulty sampling
class AdaptiveSampler:
    def __init__(self, buckets: Sequence[Hashable], target: float = 0.5, prior: Tuple[float, float] = (1.0, 1.0),
                 decay: float = 1.0, seed: int = 0):
        if not 0 < target < 1:
            raise ValueError("target must be in (0, 1)")
        self.buckets = list(buckets)
        self.a = {b: prior[0] for b in self.buckets}
        self.b = {b: prior[1] for b in self.buckets}
        self.target, self.decay, self.prior = target, decay, prior
        self.rng = random.Random(seed)

    def update(self, bucket: Hashable, ok: Optional[bool]) -> None:
        if ok is None:
            return
        if bucket not in self.a:
            self.buckets.append(bucket)
            self.a[bucket], self.b[bucket] = self.prior
        if self.decay < 1:                                  # forget old evidence (non-stationary skill)
            self.a[bucket] = self.prior[0] + (self.a[bucket] - self.prior[0]) * self.decay
            self.b[bucket] = self.prior[1] + (self.b[bucket] - self.prior[1]) * self.decay
        if ok:
            self.a[bucket] += 1
        else:
            self.b[bucket] += 1

    def mean(self, bucket: Hashable) -> float:
        return self.a[bucket] / (self.a[bucket] + self.b[bucket])

    def sample(self, k: int) -> List[Hashable]:
        """k buckets by Thompson sampling: each draw takes the bucket whose sampled rate is closest to target."""
        out = []
        for _ in range(k):
            draws = {b: self.rng.betavariate(self.a[b], self.b[b]) for b in self.buckets}
            out.append(min(self.buckets, key=lambda b: (abs(draws[b] - self.target), self.rng.random())))
        return out

    def state(self) -> Dict[str, Dict[str, float]]:
        return {str(b): {"mean": self.mean(b), "n": self.a[b] + self.b[b] - sum(self.prior)} for b in self.buckets}


# ------------------------------------------------------------------ failure-driven curriculum
def _grams(text: str, n: int = 8) -> Set[str]:
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


class FailureCurriculum:
    """``generators[bucket](rng) -> (prompt, reference)``; generated items are guaranteed disjoint from the
    protected evaluation prompts (exact text and, for prompts with >= 8 words, 8-gram overlap)."""

    def __init__(self, generators: Dict[Hashable, Callable[[random.Random], Tuple[str, str]]],
                 protected_eval: Iterable[str] = (), gamma: float = 1.0, floor: float = 0.05,
                 namespace: str = "train-curriculum", ngram: int = 8):
        self.gen, self.gamma, self.floor, self.ns, self.n = generators, gamma, floor, namespace, ngram
        self.protected = set(protected_eval)
        self.protected_grams: Set[str] = set()
        for t in self.protected:
            self.protected_grams |= _grams(t, ngram)
        self.refused = 0
        self.round = 0

    def quotas(self, records: Sequence[VerifiedRecord], total: int) -> Dict[Hashable, int]:
        fails: Counter = Counter()
        seen: Counter = Counter()
        for r in verified(records):
            seen[r.bucket] += 1
            fails[r.bucket] += not r.ok
        buckets = [b for b in self.gen if seen[b] > 0] or list(self.gen)
        w = {}
        for b in buckets:
            rate = fails[b] / seen[b] if seen[b] else 1.0
            w[b] = (rate + self.floor) ** self.gamma
        z = sum(w.values())
        raw = {b: total * w[b] / z for b in buckets}
        q = {b: int(v) for b, v in raw.items()}
        for b in sorted(buckets, key=lambda b: raw[b] - q[b], reverse=True)[: total - sum(q.values())]:
            q[b] += 1
        return q

    def _leaks(self, text: str) -> bool:
        if text in self.protected:
            return True
        g = _grams(text, self.n)
        return bool(g and g & self.protected_grams)

    def generate(self, records: Sequence[VerifiedRecord], total: int, seed: int = 0,
                 max_tries: int = 20) -> List[Tuple[str, str, Hashable]]:
        self.round += 1
        out = []
        for b, k in self.quotas(records, total).items():
            rng = random.Random(f"{self.ns}|{seed}|{self.round}|{b}")
            made = tries = 0
            while made < k and tries < k * max_tries:
                tries += 1
                p, ref = self.gen[b](rng)
                if self._leaks(p):
                    self.refused += 1
                    continue
                out.append((p, ref, b))
                made += 1
        return out


# ------------------------------------------------------------------ hard negatives and preference pairs
def hardness(r: VerifiedRecord) -> float:
    if r.logprob is not None:
        return r.logprob / max(1, r.n_tokens)               # per-token likelihood under the policy
    return r.partial if r.partial is not None else 0.0


def mine_hard_negatives(records: Sequence[VerifiedRecord], per_prompt: int = 1) -> Dict[str, List[VerifiedRecord]]:
    """prompt -> up to ``per_prompt`` definitively wrong responses, hardest first (duplicates collapsed)."""
    by: Dict[str, Dict[str, VerifiedRecord]] = defaultdict(dict)
    for r in records:
        if r.ok is False:
            cur = by[r.prompt].get(r.response)
            if cur is None or hardness(r) > hardness(cur):
                by[r.prompt][r.response] = r
    return {p: sorted(d.values(), key=hardness, reverse=True)[:per_prompt] for p, d in by.items()}


def _hack_free(r: VerifiedRecord, scan: Optional[Callable[[str], list]]) -> bool:
    if scan is None:
        return True
    return not any(getattr(f, "severity", "") == "high" for f in scan(r.response))


def build_preference_pairs(records: Sequence[VerifiedRecord], per_prompt: int = 1, length_ratio: Optional[float] = 1.5,
                           scan: Optional[Callable[[str], list]] = None, hard: bool = True,
                           seed: int = 0) -> Tuple[List[Tuple[str, str, str]], Dict[str, Any]]:
    """Returns (pairs, stats). chosen: verified correct and hack-free (``scan`` e.g. reward_hacking.scan_text);
    rejected: definitively wrong; hardest first when ``hard`` else random. ``length_ratio`` caps
    max(len)/min(len) per pair (None disables)."""
    rng = random.Random(seed)
    good: Dict[str, List[VerifiedRecord]] = defaultdict(list)
    for r in records:
        if r.ok is True and _hack_free(r, scan):
            good[r.prompt].append(r)
    negs = mine_hard_negatives(records, per_prompt=10 ** 6)
    pairs, dropped_len, dropped_hack = [], 0, sum(1 for r in records if r.ok is True and not _hack_free(r, scan))
    dl = []
    for p in sorted(good):
        if p not in negs:
            continue
        cands = negs[p] if hard else rng.sample(negs[p], len(negs[p]))
        used = 0
        chosen_pool = sorted({g.response: g for g in good[p]}.values(), key=lambda g: g.n_tokens)
        for neg in cands:
            if used >= per_prompt:
                break
            ch = None
            for g in chosen_pool:
                if length_ratio is None or max(g.n_tokens, neg.n_tokens) <= length_ratio * min(g.n_tokens, neg.n_tokens):
                    ch = g
                    break
            if ch is None:
                dropped_len += 1
                continue
            pairs.append((p, ch.response, neg.response))
            dl.append(ch.n_tokens - neg.n_tokens)
            used += 1
    stats = {"pairs": len(pairs), "prompts_with_both": sum(1 for p in good if p in negs),
             "dropped_length": dropped_len, "dropped_hack_chosen": dropped_hack,
             "mean_len_chosen_minus_rejected": (sum(dl) / len(dl)) if dl else 0.0,
             "frac_chosen_longer": (sum(d > 0 for d in dl) / len(dl)) if dl else 0.0}
    return pairs, stats


# ------------------------------------------------------------------ reward-hacking monitor
def _pearson(x: Sequence[float], y: Sequence[float]) -> float:
    n = len(x)
    if n < 3:
        return 0.0
    mx, my = sum(x) / n, sum(y) / n
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return 0.0 if sx == 0 or sy == 0 else sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


class RewardHackingMonitor:
    """``primary(prompt, response) -> bool`` is the reward the policy is optimised against (e.g. visible tests);
    ``heldout(prompt, response) -> Optional[bool]`` is an independent stricter checker never used for reward.
    ``code_scan`` / ``text_scan``: static scanners (``security.reward_hacking.scan_code`` / ``scan_text``)."""

    def __init__(self, primary: Callable[[str, str], bool], heldout: Callable[[str, str], Optional[bool]],
                 code_scan: Optional[Callable[[str], list]] = None, text_scan: Optional[Callable[[str], list]] = None):
        self.primary, self.heldout, self.code_scan, self.text_scan = primary, heldout, code_scan, text_scan
        self.history: List[Dict[str, float]] = []

    def audit(self, prompt: str, response: str) -> Dict[str, Any]:
        p = bool(self.primary(prompt, response))
        h = self.heldout(prompt, response)
        findings = []
        if self.code_scan is not None and "```" in response:
            m = re.search(r"```(?:python)?\n(.*?)```", response, re.S)
            findings += [f.rule for f in self.code_scan(m.group(1) if m else response) if f.severity == "high"]
        if self.text_scan is not None:
            findings += [f.rule for f in self.text_scan(response) if f.severity == "high"]
        hacked = (p and h is False) or bool(findings)
        return {"primary": p, "heldout": h, "static_high": findings, "hacked": hacked,
                "reason": "primary-pass/heldout-fail" if p and h is False else ("static" if findings else "")}

    def checkpoint(self, step: int, rewards: Sequence[float], heldout_acc: float,
                   lengths: Sequence[float]) -> Dict[str, Any]:
        rec = {"step": step, "reward": sum(rewards) / max(1, len(rewards)), "heldout": heldout_acc,
               "len_corr": _pearson(list(rewards), list(lengths))}
        self.history.append(rec)
        return rec

    def goodhart(self, window: int = 3, reward_rise: float = 0.05, heldout_tol: float = 0.0,
                 len_corr: float = 0.5) -> Dict[str, Any]:
        """Flag when over the last ``window`` checkpoints mean reward rose by > ``reward_rise`` while held-out
        accuracy did not rise (<= ``heldout_tol``), or reward is strongly correlated with response length."""
        h = self.history
        if len(h) < window + 1:
            return {"flag": False, "reason": "insufficient history"}
        a, b = h[-window - 1], h[-1]
        dr, dh = b["reward"] - a["reward"], b["heldout"] - a["heldout"]
        lc = b["len_corr"]
        reasons = []
        if dr > reward_rise and dh <= heldout_tol:
            reasons.append(f"reward +{dr:.3f} with held-out {dh:+.3f}")
        if lc > len_corr:
            reasons.append(f"reward-length correlation {lc:.2f}")
        return {"flag": bool(reasons), "reason": "; ".join(reasons), "d_reward": dr, "d_heldout": dh, "len_corr": lc}


# ------------------------------------------------------------------ knowledge retention
def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for discordant counts b (lost) and c (gained)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def retention_report(before: Dict[str, bool], after: Dict[str, bool], alpha: float = 0.05,
                     tolerance: float = 0.01) -> Dict[str, Any]:
    keys = sorted(set(before) & set(after))
    if not keys:
        raise ValueError("no common items")
    lost = sum(1 for k in keys if before[k] and not after[k])
    gained = sum(1 for k in keys if not before[k] and after[k])
    kept = sum(1 for k in keys if before[k] and after[k])
    acc_b = sum(before[k] for k in keys) / len(keys)
    acc_a = sum(after[k] for k in keys) / len(keys)
    p = mcnemar_exact(lost, gained)
    nb = sum(before[k] for k in keys)
    return {"n": len(keys), "acc_before": acc_b, "acc_after": acc_a, "delta": acc_a - acc_b,
            "lost": lost, "gained": gained, "retention": kept / nb if nb else None,
            "forgetting_rate": lost / nb if nb else None, "mcnemar_p": p,
            "regression": bool(p < alpha and acc_b - acc_a > tolerance)}


# ------------------------------------------------------------------ efficient trajectory selection
def select_efficient_trajectories(records: Sequence[VerifiedRecord], k: int = 1,
                                  key: Optional[Callable[[VerifiedRecord], Hashable]] = None,
                                  seed: int = 0) -> Tuple[List[VerifiedRecord], Dict[str, Any]]:
    """Per prompt keep the ``k`` shortest verified-correct trajectories with distinct ``key`` (default: the
    response text, i.e. distinct derivations). Reports tokens vs a random verified-correct choice."""
    rng = random.Random(seed)
    key = key or (lambda r: r.response)
    by: Dict[str, List[VerifiedRecord]] = defaultdict(list)
    for r in records:
        if r.ok is True:
            by[r.prompt].append(r)
    sel, tok_sel, tok_rand = [], 0, 0
    for p in sorted(by):
        rs = sorted(by[p], key=lambda r: (r.n_tokens, r.response))
        seen: Set[Hashable] = set()
        chosen = []
        for r in rs:
            kk = key(r)
            if kk in seen:
                continue
            seen.add(kk)
            chosen.append(r)
            if len(chosen) >= k:
                break
        sel += chosen
        tok_sel += sum(r.n_tokens for r in chosen)
        tok_rand += sum(r.n_tokens for r in rng.sample(by[p], min(len(chosen), len(by[p]))))
    return sel, {"prompts": len(by), "selected": len(sel), "tokens_selected": tok_sel, "tokens_random": tok_rand,
                 "token_saving": 1 - tok_sel / tok_rand if tok_rand else 0.0}

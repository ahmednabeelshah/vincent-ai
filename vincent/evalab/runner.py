"""Evaluation runner: accuracy (+Wilson CI), latency, token & GPU ledger, paired bootstrap comparison,
regression gate, ablation runner, routing-accuracy and expert-utilisation metrics.

Statistics: accuracy p_hat = k/n with Wilson 95% interval; model A vs B on the same tasks uses a paired
bootstrap over per-task score differences (10k resamples by default) -> mean delta and 95% CI; a regression
is flagged only when the CI of (candidate - baseline) lies entirely below -tolerance.
"""
from __future__ import annotations

import json
import math
import random
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence

from ..verifiers import verify
from .tasks import Task


@dataclass
class Generation:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    meta: Dict[str, Any] = field(default_factory=dict)   # e.g. {"route": "reasoning", "expert": 3, "calls": 4}


class ModelUnderTest(Protocol):
    name: str

    def generate(self, task: Task) -> Generation: ...


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _gpu_peak_gb() -> float:
    try:
        import torch
        return torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
    except Exception:  # noqa: BLE001
        return 0.0


def run_eval(model: ModelUnderTest, tasks: Sequence[Task], out_path: Optional[Path] = None,
             resume: bool = True) -> Dict[str, Any]:
    """Run + verify. Resumable: per-task records are appended to `out_path` (JSONL) and skipped on re-run."""
    done: Dict[str, Dict[str, Any]] = {}
    if out_path and resume and Path(out_path).exists():
        for line in Path(out_path).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["id"]] = r
    rows = []
    for t in tasks:
        if t.id in done:
            rows.append(done[t.id])
            continue
        t0 = time.perf_counter()
        try:
            g = model.generate(t)
            err = None
        except Exception as e:  # noqa: BLE001 - a crashing model scores 0 but never aborts the run
            g, err = Generation(""), f"{type(e).__name__}: {e}"
        wall = time.perf_counter() - t0
        v = verify(t.verifier, g.text, t.spec) if not err else None
        rows.append({"id": t.id, "domain": t.domain, "difficulty": t.difficulty, "ok": bool(v and v.ok),
                     "score": v.score if v else 0.0, "detail": v.detail if v else err,
                     "latency_s": g.latency_s or wall, "prompt_tokens": g.prompt_tokens,
                     "completion_tokens": g.completion_tokens, "meta": g.meta, "split": t.split})
        if out_path:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rows[-1]) + "\n")
    return summarize(model.name, rows)


def summarize(name: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by[r["domain"]].append(r)
    dom = {}
    for d, rs in by.items():
        k = sum(r["ok"] for r in rs)
        lo, hi = wilson(k, len(rs))
        dom[d] = {"n": len(rs), "acc": k / len(rs), "ci95": [round(lo, 4), round(hi, 4)],
                  "mean_score": statistics.fmean(r["score"] for r in rs)}
    lat = sorted(r["latency_s"] for r in rows) or [0.0]
    k = sum(r["ok"] for r in rows)
    pt, ct = sum(r["prompt_tokens"] for r in rows), sum(r["completion_tokens"] for r in rows)
    return {"model": name, "n": len(rows), "overall_acc": k / max(1, len(rows)),
            "macro_acc": statistics.fmean(v["acc"] for v in dom.values()) if dom else 0.0,
            "domains": dom, "latency_p50_s": lat[len(lat) // 2], "latency_p95_s": lat[min(len(lat) - 1, int(len(lat) * .95))],
            "prompt_tokens": pt, "completion_tokens": ct, "tokens_per_correct": (pt + ct) / max(1, k),
            "gpu_peak_gb": round(_gpu_peak_gb(), 3), "rows": rows}


def paired_bootstrap(a: Sequence[float], b: Sequence[float], iters: int = 10000, seed: int = 0,
                     upper_tail: float = 0.025) -> Dict[str, float]:
    diffs = [x - y for x, y in zip(a, b)]
    rng, n = random.Random(seed), len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return {"delta": sum(diffs) / n, "lo": means[int(.025 * iters)], "hi": means[math.ceil((1 - upper_tail) * iters) - 1],
            "p_better": sum(m > 0 for m in means) / iters}


def compare(cand: Dict[str, Any], base: Dict[str, Any], iters: int = 5000, *,
            familywise: bool = False) -> Dict[str, Any]:
    cb = {r["id"]: r["score"] for r in cand["rows"]}
    bb = {r["id"]: r["score"] for r in base["rows"]}
    ids = sorted(set(cb) & set(bb))
    if not ids:
        raise ValueError("comparison requires paired evaluation results")
    out = {"overall": paired_bootstrap([cb[i] for i in ids], [bb[i] for i in ids], iters), "n_paired": len(ids), "domains": {}}
    dom_of = {r["id"]: r["domain"] for r in cand["rows"]}
    domains = {dom_of[i] for i in ids}
    upper_tail = 0.025 / len(domains) if familywise else 0.025
    for d in domains:
        di = [i for i in ids if dom_of[i] == d]
        out["domains"][d] = paired_bootstrap([cb[i] for i in di], [bb[i] for i in di], iters, upper_tail=upper_tail)
    return out


def regression_gate(cand: Dict[str, Any], base: Dict[str, Any], tolerance: float = 0.02) -> Dict[str, Any]:
    """Fail when a Bonferroni-adjusted upper bound falls below the tolerated drop."""
    cmp = compare(cand, base, 2000, familywise=True)
    bad = {d: v for d, v in cmp["domains"].items() if v["hi"] < -tolerance}
    return {"passed": not bad, "regressions": bad, "overall_delta": cmp["overall"]["delta"]}


def ablate(variants: Dict[str, ModelUnderTest], tasks: Sequence[Task], reference: Optional[str] = None) -> Dict[str, Any]:
    """Run every variant on the same tasks; report each vs `reference` (default first)."""
    res = {n: run_eval(m, tasks) for n, m in variants.items()}
    ref = reference or next(iter(variants))
    table = {n: {"macro_acc": r["macro_acc"], "overall_acc": r["overall_acc"], "tokens_per_correct": r["tokens_per_correct"],
                 "latency_p50_s": r["latency_p50_s"],
                 "vs_ref": None if n == ref else compare(r, res[ref], 2000)["overall"]} for n, r in res.items()}
    return {"reference": ref, "table": table, "results": res}


# ------------------------------------------------------------------ routing / expert metrics
def routing_accuracy(pred: Sequence[str], gold: Sequence[str]) -> Dict[str, Any]:
    n = len(gold)
    ok = sum(p == g for p, g in zip(pred, gold))
    cm = Counter(zip(gold, pred))
    return {"acc": ok / max(1, n), "n": n, "ci95": wilson(ok, n), "confusion": {f"{g}->{p}": c for (g, p), c in cm.items() if g != p}}


def expert_utilization(assignments: Sequence[int], n_experts: int) -> Dict[str, float]:
    """Load-balance metrics: normalized entropy (1 = uniform), max/mean load, Gini, fraction of dead experts."""
    cnt = [0] * n_experts
    for a in assignments:
        cnt[a] += 1
    tot = max(1, sum(cnt))
    p = [c / tot for c in cnt]
    ent = -sum(x * math.log(x) for x in p if x > 0) / math.log(n_experts) if n_experts > 1 else 1.0
    s = sorted(p)
    gini = sum((2 * (i + 1) - n_experts - 1) * x for i, x in enumerate(s)) / n_experts if n_experts else 0.0
    return {"norm_entropy": ent, "max_over_mean": max(p) * n_experts, "gini": gini, "dead_frac": sum(c == 0 for c in cnt) / n_experts}


def save_report(summary: Dict[str, Any], path: Path) -> None:
    slim = {k: v for k, v in summary.items() if k != "rows"} | {"rows": summary.get("rows", [])}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(slim, indent=1))

"""Model-agnostic, resumable benchmark runner + evalab integration + mock models for pipeline tests.

Any object with ``generate(prompt) -> str`` (or ``-> vincent.evalab.Generation``) can be evaluated. If it also has
``generate_request(Request) -> str | Generation`` the runner calls that instead, so a real backend can honour the
request's system prompt, stop sequences and max_new_tokens. Log-likelihood benchmarks additionally need
``loglikelihood(context, continuation) -> float``.

Per-item records are appended to a JSONL file and skipped on re-run (resume), keyed by item id + run config. Rows use
the same keys as ``vincent.evalab.runner`` (id, domain, ok, score, latency_s, prompt_tokens, completion_tokens), so
``vincent.evalab.compare`` / ``regression_gate`` (paired bootstrap) work directly on two benchmark results.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from ..evalab.runner import Generation
from ..evalab.tasks import Task
from .base import BenchmarkAdapter, BenchmarkItem, CapabilityError, Request, apply_stop, letters


def whitespace_tokens(text: str) -> int:
    """Fallback token counter when the model reports none (approximation, labelled as such in results)."""
    return len(text.split())


def _call(model: Any, req: Request) -> Generation:
    fn = getattr(model, "generate_request", None)
    out = fn(req) if fn is not None else model.generate(((req.system + "\n\n") if req.system else "") + req.prompt)
    return out if isinstance(out, Generation) else Generation(str(out))


def _mean_or_none(xs: List[Optional[float]]) -> Optional[float]:
    v = [x for x in xs if x is not None]
    return sum(v) / len(v) if v else None


def run_benchmark(adapter: BenchmarkAdapter, model: Any, items: Sequence[BenchmarkItem], out_path: Optional[Path] = None,
                  resume: bool = True, mode: str = "generate", n_samples: int = 1, data_label: str = "",
                  count_tokens: Callable[[str], int] = whitespace_tokens) -> Dict[str, Any]:
    """Evaluate ``model`` on ``items``. Returns a summary; status='skipped' (with reason) when the adapter's execution
    requirements are missing - a skipped benchmark has NO score."""
    name = getattr(model, "name", type(model).__name__)
    cap = adapter.capability()
    base = {"benchmark": adapter.meta.name, "model": name, "mode": mode, "n_samples": n_samples, "data_label": data_label,
            "capability": {"ok": cap.ok, "requirements": cap.requirements, "missing": cap.missing}}
    if mode not in adapter.meta.modes:
        raise ValueError(f"{adapter.meta.name} supports modes {adapter.meta.modes}, not {mode!r}")
    if not cap.ok:
        return {**base, "status": "skipped", "reason": cap.reason, "n_items": len(items)}
    if mode == "loglikelihood" and not hasattr(model, "loglikelihood"):
        raise TypeError("loglikelihood mode needs a model with loglikelihood(context, continuation)")
    cfg = hashlib.sha256(json.dumps([adapter.meta.name, mode, n_samples]).encode()).hexdigest()[:12]
    done: Dict[str, Dict[str, Any]] = {}
    if out_path and resume and Path(out_path).exists():
        for line in Path(out_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("cfg") == cfg:
                    done[r["id"]] = r
    rows: List[Dict[str, Any]] = []
    token_source = "model"
    for it in items:
        if it.id in done:
            rows.append(done[it.id])
            continue
        req = adapter.build_request(it, mode)
        t0 = time.perf_counter()
        samples, scored, pt, ct, err = [], [], 0, 0, None
        try:
            if mode == "loglikelihood":
                lls = [float(model.loglikelihood(req.prompt, c)) for c in req.continuations]
                scored.append(adapter.score_loglik(it, lls))
                samples.append(json.dumps([round(x, 4) for x in lls]))
            else:
                for _ in range(n_samples):
                    g = _call(model, req)
                    text = apply_stop(g.text, req.stop)
                    samples.append(text)
                    if g.prompt_tokens or g.completion_tokens:
                        pt, ct = pt + g.prompt_tokens, ct + g.completion_tokens
                    else:
                        token_source = "whitespace_approx"
                        pt, ct = pt + count_tokens(req.prompt), ct + count_tokens(text)
                    scored.append(adapter.score_sample(it, text))
        except CapabilityError:
            raise
        except Exception as e:  # noqa: BLE001 - a crashing model/sample scores 0 on that item, never aborts the run
            err = f"{type(e).__name__}: {e}"
        wall = time.perf_counter() - t0
        p = adapter.meta.primary_metric
        names = sorted({k for s in scored for k in s["metrics"]})
        metrics = {k: _mean_or_none([s["metrics"].get(k) for s in scored]) for k in names}
        if err:
            metrics = {p: 0.0}
        prim = metrics.get(p)
        row = {"id": it.id, "cfg": cfg, "benchmark": adapter.meta.name, "subset": it.subset,
               "domain": f"{adapter.meta.name}/{it.subset}" if it.subset else adapter.meta.name, "difficulty": 1,
               "ok": bool(prim is not None and prim >= 1.0), "score": float(prim or 0.0), "metrics": metrics,
               "sample_primary": [float(s["metrics"].get(p) or 0.0) for s in scored] if not err else [0.0] * max(1, n_samples),
               "extracted": [s.get("extracted") for s in scored], "detail": err or "; ".join(s["detail"] for s in scored)[:500],
               "samples": [s[:2000] for s in samples], "prompt_hash": req.prompt_hash, "latency_s": wall,
               "prompt_tokens": pt, "completion_tokens": ct, "meta": {"fixture": it.is_fixture}, "split": "test"}
        rows.append(row)
        if out_path:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, default=str) + "\n")
    lat = sorted(r["latency_s"] for r in rows) or [0.0]
    return {**base, "status": "ok", "n_items": len(rows), "n_fixture_items": sum(r["meta"]["fixture"] for r in rows),
            "metrics": adapter.aggregate(rows), "primary_metric": adapter.meta.primary_metric,
            "latency_p50_s": lat[len(lat) // 2], "latency_p95_s": lat[min(len(lat) - 1, int(math.ceil(0.95 * len(lat))) - 1)],
            "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
            "completion_tokens": sum(r["completion_tokens"] for r in rows), "token_source": token_source, "rows": rows}


# ------------------------------------------------------------------ evalab integration
_EVALAB_VERIFIER = {"gsm8k": "math", "math500": "math", "aime": "math", "mmlu_pro": "mcq", "gpqa_diamond": "mcq",
                    "arc_challenge": "mcq", "hellaswag": "mcq", "truthfulqa": "mcq", "mbpp": "code"}


def to_tasks(adapter: BenchmarkAdapter, items: Sequence[BenchmarkItem]) -> List[Task]:
    """Convert items to ``vincent.evalab.Task`` for benchmarks whose answer can be checked by an evalab verifier
    (math / mcq / code). evalab's generic extractors are looser than the official ones, so use ``run_benchmark`` for
    reportable numbers; Tasks are for mixing benchmark items into evalab suites, routing and ablations."""
    v = _EVALAB_VERIFIER.get(adapter.meta.name)
    if v is None:
        raise ValueError(f"{adapter.meta.name}: no equivalent evalab verifier; use run_benchmark()")
    out = []
    for it in items:
        req = adapter.build_request(it, "generate")
        if v == "math":
            spec = {"gold": str(it.gold)}
        elif v == "mcq":
            spec = {"gold": letters(len(it.choices or []))[it.gold]}
        else:
            spec = {"tests": ((it.meta["setup"] + "\n") if it.meta["setup"] else "") + "\n".join(it.meta["tests"])}
        dom = {"math": "math", "mcq": "science", "code": "code"}[v]
        out.append(Task(f"{adapter.meta.name}-{it.id}", dom, req.prompt, v, spec,
                        meta={"benchmark": adapter.meta.name, "item_id": it.id, "fixture": it.is_fixture}))
    return out


# ------------------------------------------------------------------ mock models (pipeline tests only)
class OracleModel:
    """Returns each item's reference response; assigns the gold continuation(s) the highest log-likelihood.
    NOT a model: it proves the pipeline scores a correct answer as correct."""

    def __init__(self, adapter: BenchmarkAdapter, items: Sequence[BenchmarkItem], name: str = "oracle"):
        self.name = name
        self._by_prompt: Dict[str, str] = {}
        self._gold: set = set()
        for it in items:
            self._by_prompt[adapter.build_request(it).prompt_hash] = adapter.reference_response(it)
            if "loglikelihood" in adapter.meta.modes:
                lreq = adapter.build_request(it, "loglikelihood")
                trues = adapter.true_continuations(it) if hasattr(adapter, "true_continuations") else \
                    [adapter.reference_continuation(it)]
                self._gold |= {(lreq.prompt, c) for c in trues}

    def generate_request(self, req: Request) -> Generation:
        txt = self._by_prompt[req.prompt_hash]
        return Generation(txt, prompt_tokens=whitespace_tokens(req.prompt), completion_tokens=whitespace_tokens(txt),
                          latency_s=0.0)

    def generate(self, prompt: str) -> str:
        raise RuntimeError("OracleModel needs generate_request (it looks answers up by request)")

    def loglikelihood(self, context: str, continuation: str) -> float:
        return -0.1 if (context, continuation) in self._gold else -20.0 - 0.01 * len(continuation)


class ConstantModel:
    """Always answers the same text (a deliberately wrong model)."""

    def __init__(self, text: str = "I am not sure.", name: str = "constant-wrong"):
        self.text, self.name = text, name

    def generate(self, prompt: str) -> str:
        return self.text

    def loglikelihood(self, context: str, continuation: str) -> float:
        return -float(len(continuation))   # prefers the shortest choice: uninformed

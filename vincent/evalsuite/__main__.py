"""CLI for the unified eval suite.

  python -m vincent.evalsuite run --scripted 0.7 --suites math,factual --n 8 --out runs/evalsuite/harness
      -> harness validation with a scripted backend (label L0; not a measure of intelligence)
  python -m vincent.evalsuite run --models configs/realeval/baseline_models.yaml --model-id qwen3-32b-base-vllm \
      --allow-provider-calls --max-requests 400 --max-tokens 2000000 --max-usd 0 --out runs/evalsuite/base
      -> any OpenAI-compatible endpoint; without --allow-provider-calls nothing is sent (exit 2)
  python -m vincent.evalsuite perturb ...same backend flags... --new-seed 1 --out runs/evalsuite/perturb
  python -m vincent.evalsuite compare BEFORE/journal.jsonl AFTER/journal.jsonl --before-model A --after-model B
  python -m vincent.evalsuite router-eval --out docs/results/effort_router_eval.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from ..benchmarks.realeval import harness as H
from . import backends as B
from . import instances as I
from . import runner as R


def _backend_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--suites", default=",".join(I.DEFAULT_SUITES), help=f"comma list of {', '.join(I.SUITES)}")
    p.add_argument("--n", type=int, default=8, help="instances per suite")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--code-seconds", type=float, default=20.0)
    p.add_argument("--scripted", type=float, help="harness validation: scripted backend with this oracle probability")
    p.add_argument("--models", type=Path, help="realeval models file")
    p.add_argument("--model-id", help="model id within --models (default: first)")
    p.add_argument("--revision", default="", help="model revision/commit recorded in the manifest")
    p.add_argument("--allow-provider-calls", action="store_true")
    p.add_argument("--max-requests", type=int)
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--max-usd", type=float)


def _factory(a):
    if a.scripted is not None:
        return lambda: B.ScriptedBackend(a.scripted, seed=a.seed)
    if not a.models:
        raise SystemExit("error: pass --scripted P or --models FILE")
    specs = H.load_models(a.models)
    spec = next((s for s in specs if s.id == a.model_id), None) if a.model_id else specs[0]
    if spec is None:
        raise SystemExit(f"error: no model {a.model_id!r} in {a.models}")
    if not a.allow_provider_calls:
        print(json.dumps({"refused": "no requests sent: pass --allow-provider-calls with --max-requests, --max-tokens "
                          "and --max-usd", "model": spec.public()}, indent=1))
        raise SystemExit(2)
    if a.max_requests is None or a.max_tokens is None or a.max_usd is None:
        raise SystemExit("error: --allow-provider-calls requires --max-requests, --max-tokens and --max-usd")
    return lambda: B.OpenAIBackend(spec, H.Budget(a.max_requests, a.max_tokens, a.max_usd), allow_provider_calls=True,
                                   revision=a.revision)


def _compare(before, after, bm, am):
    path = Path(__file__).resolve().parents[2] / "scripts" / "compare_before_after.py"
    spec = importlib.util.spec_from_file_location("compare_before_after", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.compare(mod.load(before, bm), mod.load(after, am))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m vincent.evalsuite", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    _backend_args(r)
    r.add_argument("--samples", type=int, default=1)
    r.add_argument("--source", choices=("fresh", "frozen"), default="fresh")
    r.add_argument("--corpus", type=Path, default=R.C.DEFAULT_CORPUS, help="training corpus JSONL for n-gram checks")
    q = sub.add_parser("perturb")
    _backend_args(q)
    q.add_argument("--new-seed", type=int, default=1)
    c = sub.add_parser("compare")
    c.add_argument("before")
    c.add_argument("after")
    c.add_argument("--before-model", required=True)
    c.add_argument("--after-model", required=True)
    c.add_argument("--out", type=Path)
    e = sub.add_parser("router-eval")
    e.add_argument("--out", type=Path)
    e.add_argument("--n", type=int, default=200)
    a = p.parse_args(argv)
    if a.cmd == "compare":
        res = _compare(a.before, a.after, a.before_model, a.after_model)
    elif a.cmd == "router-eval":
        from .router_eval import evaluate
        res = evaluate(n=a.n)
    else:
        suites = [s.strip() for s in a.suites.split(",") if s.strip()]
        make = _factory(a)
        if a.cmd == "run":
            rep = R.run(make(), suites, a.out, seed=a.seed, n=a.n, samples=a.samples, source=a.source,
                        seconds=a.code_seconds, corpus=a.corpus,
                        on_unit=lambda row: print(f"{row['key']}: {row['status']}", file=sys.stderr))
            res = {k: rep[k] for k in ("evidence", "complete", "units_done", "units_total", "stopped")}
            res["overall"] = rep["summary"]["overall"]
        else:
            res = R.perturbation(make, suites, a.out, seed=a.seed, new_seed=a.new_seed, n=a.n, seconds=a.code_seconds)
    text = json.dumps(res, indent=1)
    if getattr(a, "out", None) and a.cmd in ("compare", "router-eval"):
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

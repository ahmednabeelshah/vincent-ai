"""CLI: plan, cost-estimate and (only with --allow-provider-calls and a hard budget) run the real-model evaluation.

  python -m vincent.benchmarks.realeval --models models.yaml --suites math,logic --n-per-suite 8 --out runs/realeval/x
      -> prints the plan + worst-case cost estimate and REFUSES to call anything (exit 2)
  ... --allow-provider-calls --max-requests 200 --max-tokens 400000 --max-usd 2.50
      -> runs; re-running the same command resumes from <out>/journal.jsonl; results -> resultsdb (workstream realeval)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import harness as H
from . import suites as S


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m vincent.benchmarks.realeval", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", type=Path, required=True, help="operator models file (YAML/JSON, see docs/research/standalone.md)")
    p.add_argument("--suites", default=",".join(S.SUITES), help=f"comma list of {', '.join(S.SUITES)}, custom")
    p.add_argument("--custom-suite", type=Path, help="JSONL {id, prompt, answer} for the 'custom' suite")
    p.add_argument("--n-per-suite", type=int, default=8, help="deterministic sample size per suite (0 = all items)")
    p.add_argument("--samples", type=int, default=1, help="samples per item")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("runs/realeval/default"))
    p.add_argument("--db", type=Path, default=None, help="resultsdb path (default runs/results.db)")
    p.add_argument("--no-db", action="store_true")
    p.add_argument("--code-seconds", type=float, default=20.0)
    p.add_argument("--allow-provider-calls", action="store_true", help="required to send any request")
    p.add_argument("--max-requests", type=int)
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--max-usd", type=float)
    a = p.parse_args(argv)
    try:
        models = H.load_models(a.models)
        suites = [s.strip() for s in a.suites.split(",") if s.strip()]
        plan = H.build_plan(models, suites, n_per_suite=a.n_per_suite, samples=a.samples, seed=a.seed, custom=a.custom_suite)
    except (H.ConfigError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    desc = plan.describe()
    if not a.allow_provider_calls:
        print(json.dumps({"plan": desc, "refused": "no requests sent: pass --allow-provider-calls with --max-requests, "
                          "--max-tokens and --max-usd to run"}, indent=2))
        return 2
    if a.max_requests is None or a.max_tokens is None or a.max_usd is None:
        print("error: --allow-provider-calls requires --max-requests, --max-tokens and --max-usd", file=sys.stderr)
        return 2
    budget = H.Budget(a.max_requests, a.max_tokens, a.max_usd)
    try:
        report = H.run(plan, a.out, budget, code_seconds=a.code_seconds,
                       on_unit=lambda r: print(f"{r['key']}: {r['status']}", file=sys.stderr))
    except H.ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.no_db:
        from ...improve.resultsdb import DEFAULT_DB
        report["resultsdb_ids"] = H.record(report, plan, a.db or DEFAULT_DB)
    (a.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("complete", "units_done", "units_total", "stopped", "budget", "summary")}, indent=2))
    return 0 if report["complete"] else 3


if __name__ == "__main__":
    raise SystemExit(main())

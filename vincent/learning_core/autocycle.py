"""Self-sustaining research loop: diagnose, propose, train matched arms, decide, retain only demonstrated gains.

    python -m vincent.learning_core.autocycle <workdir> [--seeds 0,1] [--steps 3000] [--parallel 4]

State lives in <workdir>: ledger.jsonl (every decision, rejections kept), INCUMBENT.json (the retained config),
candidates/ (one file per accepted hypothesis), runs/ (raw results), originals.json (sha256 manifest).
Rerunning resumes: finished arms are skipped and rejected configs are not re-proposed.
No external model is called; verification is the programmatic checker in tasks.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .cycle import CheckpointGuard, Cycle, Ledger, diagnose_result
from .launch import launch

BASE = dict(enc="bpe", resp="direct", pv=False, loops=1, curriculum="mixed", bs=32, lr=0.002, probe_every=1000, n_train=8000)

# Hypotheses are ordered by what the measured diagnosis points at. Each is a pure config mutation.
REGISTRY = [
    dict(name="digit_atomic", mutation={"enc": "digit"}, rationale="BPE places the ones digit inside a multi-digit token for about two thirds of 4+ digit numbers."),
    dict(name="verified_scratchpad", mutation={"enc": "digit", "resp": "scratch"}, rationale="Token accuracy far exceeds exact match, so supervise verified local steps."),
    dict(name="extended_verified_scratchpad", mutation={"resp": "scratch2", "max_len": 140, "max_seq_len": 160},
         rationale="Verified steps for long division, running sums, net profit, funding, margin and drawdown, not only add and sub."),
    dict(name="place_value_embedding", mutation={"pv": True}, rationale="Explicit right-aligned digit index."),
    dict(name="looped_depth_2", mutation={"loops": 2}, rationale="Parameter-free iterative depth."),
    dict(name="staged_curriculum", mutation={"curriculum": "staged"}, rationale="Progressive digit-length curriculum."),
    dict(name="lr_x2", mutation={"lr": 0.004}, rationale="Learning-rate sweep point."),
    dict(name="batch_x2", mutation={"bs": 64}, rationale="Batch-size sweep point."),
]


def make_runner(outdir: Path, parallel: int):
    def runner(cfgs):
        launch(cfgs, outdir, parallel=parallel, python=sys.executable)
        return [json.loads((outdir / f"{c['name']}.json").read_text()) for c in cfgs]
    return runner


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("workdir")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--max-hypotheses", type=int, default=8)
    ap.add_argument("--original", action="append", default=[], help="path of an original checkpoint to protect (sha256)")
    a = ap.parse_args(argv)
    work = Path(a.workdir)
    work.mkdir(parents=True, exist_ok=True)
    guard = CheckpointGuard(work / "originals.json")
    for p in a.original:
        guard.register_original(p)
    ledger = Ledger(work / "ledger.jsonl")
    seeds = tuple(int(s) for s in a.seeds.split(","))
    inc_path = work / "INCUMBENT.json"
    base = json.loads(inc_path.read_text()) if inc_path.exists() else dict(BASE, steps=a.steps)
    runner = make_runner(work / "runs", a.parallel)
    cyc = Cycle(work, guard, ledger, runner, base, seeds)
    baseline = runner(cyc._cfgs("incumbent", {}))
    print("diagnosis:", json.dumps(diagnose_result(baseline[0]), default=str)[:600])
    log = cyc.run(REGISTRY, baseline, max_hypotheses=a.max_hypotheses, metric="test", min_gain=0.02)
    inc_path.write_text(json.dumps(cyc.base_cfg, indent=2, sort_keys=True) + "\n")
    for e in log:
        print(f"{e['decision']:9s} {e['hypothesis']:24s} mean_delta={e['evidence']['mean_delta']:+.4f}")
    guard.verify_originals()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

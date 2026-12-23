"""Deterministic batch controller for the free CPU slot: one reviewed job runs the registered units one after another with no model in the loop.

Unit order: the folded noise floor null (FOLDED_NOISE_FLOOR_PREREG_20261223.md), then, only if it says "explained", the folded seed 1
candidate it registers, then the cumulative chain in chain_plan order. The ledger lives in the candidate volume, so a later job continues
where this one ended. Stdlib only. It submits nothing and promotes nothing. Doc: docs/research_intelligence/RESEARCH_CONTROLLER.md."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import chain_plan as P

MODULES = {"chain": ("cumulative", "child_main"), "noise": ("folded_cumulative", "child_main_noise"), "fold": ("folded_cumulative", "child_main")}
KIND = {"chain": 1, "noise": 2, "fold": 3}
# failure classes: OK, SETUP (before any training, retried once), RESOURCE, INTEGRITY (halts everything), REVIEW (blocks its track)
CLASS = {"OK": 0, "SETUP": 1, "RESOURCE": 2, "INTEGRITY": 3, "REVIEW": 4}
CHAIN_STAGE, UNIT_SECONDS, RESERVE_SECONDS, RETRIES = 4, 10800, 1200, 1
ESTIMATE = {"chain": 10800, "noise": 6000, "fold": 6000}
METRICS = ("content_acc", "copy_acc", "derive_acc", "template_acc", "tf_ce", "ret_ce")
# folded candidate, run 980896789588517, step 250 (FOLDED_CANDIDATE_PREREG_20261223.md)
CANDIDATE = {"content_acc": 0.3689, "copy_acc": 0.2541, "derive_acc": 0.1415, "template_acc": 0.9525, "tf_ce": 0.6135, "ret_ce": 3.4284}
TOLERANCE = {"content_acc": 0.01, "copy_acc": 0.01, "derive_acc": 0.01, "template_acc": 0.01, "tf_ce": 0.01, "ret_ce": 0.05}
EXPLAINED = {"copy_acc": 0.010, "derive_acc": 0.010, "ret_ce": 0.030}
VERDICT = {"none": 0, "explained": 1, "not_explained": 2, "inconclusive": 3, "void": 4, "pass": 5, "fail": 6}


def classify(receipt: Dict[str, Any], returned: bool) -> str:
    if any(receipt.get(k) == 0 for k in ("parent_unchanged", "frozen_unchanged", "marker_unchanged", "parent_from_vault")):
        return "INTEGRITY"
    if returned and receipt.get("status") == "COMPLETE" and all(receipt.get(k) == 1 for k in P.INTEGRITY if k != "source_verified"):  # that one is added by the job
        return "OK"
    if receipt.get("error_type") == "MemoryError":
        return "RESOURCE"
    if receipt and receipt.get("stage_code", CHAIN_STAGE) < CHAIN_STAGE:
        return "SETUP"
    return "REVIEW"


def point(record: Dict[str, Any], index: int) -> Dict[str, float]:
    return P.points(record["metrics"]).get(index, {})


def find(records, kind: str, arm: str, seed: int, step: Optional[int] = None) -> Optional[Dict[str, Any]]:
    for r in records:
        if r.get("kind", "chain") == kind and r["arm"] == arm and r["seed"] == seed and (step is None or r["metrics"].get("step") == step):
            return r
    return None


def parent_equal(a: Dict[str, float], b: Dict[str, float]) -> bool:
    keys = set(a) & set(b) & set(METRICS)
    return len(keys) == len(METRICS) and all(abs(a[k] - b[k]) <= 0.001 for k in keys)


def reference(records, seed: int) -> Optional[Dict[str, float]]:
    """The recompute chain's step 250 point for control `seed`, from any of its records (a later segment keeps the whole curve)."""
    for r in records:
        if r.get("kind", "chain") == "chain" and r["arm"] == "control" and r["seed"] == seed and r.get("class", "OK") == "OK":
            for p in P.points(r["metrics"]).values():
                if p.get("step") == 250:
                    return p
    return None


def parent_point(records, seed: int) -> Dict[str, float]:
    for r in records:
        if r.get("kind", "chain") == "chain" and r["arm"] == "control" and r["seed"] == seed and r.get("class", "OK") == "OK":
            return point(r, 0)
    return {}


def noise_verdict(records) -> Dict[str, Any]:
    run, ref = find(records, "noise", "control", 0), reference(records, 0)
    if run is None or ref is None:
        return {"verdict": "none", "d": {}}
    m, end = run["metrics"], point(run, 1)
    if run.get("class") != "OK" or m.get("noise") != 1 or m.get("noise_steps") != 250 or not parent_equal(point(run, 0), parent_point(records, 0)):
        return {"verdict": "void", "d": {}}
    d = {k: round(abs(end[k] - CANDIDATE[k]), 4) for k in METRICS}
    if any(d[k] >= v for k, v in EXPLAINED.items()):
        return {"verdict": "explained", "d": d}
    if all(d[k] < v / 2 for k, v in EXPLAINED.items()):
        return {"verdict": "not_explained", "d": d}
    return {"verdict": "inconclusive", "d": d}


def fold_verdict(records) -> str:
    run, ref, noise = find(records, "fold", "control", 1), reference(records, 1), noise_verdict(records)
    if run is None or ref is None or noise["verdict"] != "explained":
        return "none"
    if run.get("class") != "OK" or not parent_equal(point(run, 0), parent_point(records, 1)):
        return "void"
    end, base = point(run, 1), ref
    wide = {k: TOLERANCE[k] if k in ("content_acc", "tf_ce") else max(TOLERANCE[k], 2 * noise["d"][k]) for k in METRICS}
    ok = all(abs(end[k] - base[k]) <= wide[k] + 1e-9 for k in METRICS) and end["ret_ce"] <= point(run, 0)["ret_ce"] + P.RETENTION_SLACK
    return "pass" if ok else "fail"


def next_unit(records, blocked) -> Optional[Dict[str, Any]]:
    if "noise" not in blocked:
        if find(records, "noise", "control", 0) is None:
            return {"kind": "noise", "arm": "control", "seed": 0, "expect": 0}
        if noise_verdict(records)["verdict"] == "explained" and find(records, "fold", "control", 1) is None and reference(records, 1):
            return {"kind": "fold", "arm": "control", "seed": 1, "expect": 0}
    if "chain" not in blocked:
        step = P.next_action([r for r in records if r.get("kind", "chain") == "chain"])
        if step["action"] == "run":
            return {"kind": "chain", "arm": step["arm"], "seed": step["seed"], "expect": step["expect_step"], "milestone": step["milestone"]}
    return None


def run_child(unit: Dict[str, Any], deadline: float, repo: Path, env: Dict[str, str], expect: int):
    module, fn = MODULES[unit["kind"]]
    code = f"import sys;from vincent.learning_control import {module} as m;m.{fn}(sys.argv[1:])"
    if expect < 0:                                            # recovery of a chain segment: the same child, without the expected step check
        code = ("import sys;from vincent.learning_control import cumulative as m;o=m.segment;"
                "m.segment=lambda *a,**k:o(*a,**dict(k,expect_step=None));m.child_main(sys.argv[1:])")
        expect = unit["expect"]
    with tempfile.TemporaryDirectory(prefix="vincent-controller-", dir="/tmp") as tmp:
        returned = True
        try:
            subprocess.run([sys.executable, "-c", code, tmp, str(deadline), str(RESERVE_SECONDS), unit["arm"], str(unit["seed"]), str(expect)], cwd=repo,
                           env=env, check=True, timeout=max(1, deadline - time.monotonic()), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
            returned = False
        p = Path(tmp) / "receipt.json"
        receipt = json.loads(p.read_text()) if p.is_file() and not p.is_symlink() and p.stat().st_size < 262144 else {}
    return receipt, returned


def numbers(receipt: Dict[str, Any]) -> Dict[str, float]:
    return {k: (int(v) if isinstance(v, bool) else v) for k, v in receipt.items() if isinstance(v, (int, float))}


def read_json(path: Path, default):
    return json.loads(path.read_text()) if path.is_file() else default


def run_batch(store: Path, seeds: List[Dict[str, Any]], *, budget_s: float, max_units: int, runner: Callable, clock: Callable[[], float] = time.monotonic,
              source_verified: int = 0, batch: int = 1, adopt=()) -> Dict[str, Any]:
    """runner(unit, deadline, expect) -> (receipt, returned). `seeds` are verified chain records from the repository; the store adds to them.
    `adopt` names chain units that a job outside the controller ran: they resume from whatever checkpoint that job left."""
    store.mkdir(parents=True, exist_ok=True)
    ledger_path, inflight_path = store / "ledger.jsonl", store / "inflight.json"
    own = P.load(ledger_path)
    records = list(seeds) + [r for r in own if not (r.get("kind", "chain") == "chain" and find(seeds, "chain", r["arm"], r["seed"], r["metrics"].get("step")))]
    start, done, halted = clock(), [], 0
    blocked = {r.get("kind", "chain") for r in own if r.get("class") != "OK"}
    blocked = {"noise" if k == "fold" else k for k in blocked}
    halted = int(any(r.get("class") == "INTEGRITY" for r in own))
    while not halted and len(done) < max_units:
        unit = next_unit(records, blocked)
        if unit is None:
            break
        same = [r["metrics"].get("elapsed_s") for r in records if r.get("kind", "chain") == unit["kind"] and r["arm"] == unit["arm"] and r["metrics"].get("elapsed_s")]
        need = min(UNIT_SECONDS, 1.25 * same[-1]) if same else ESTIMATE[unit["kind"]]
        if budget_s - (clock() - start) < need:
            break
        inflight = read_json(inflight_path, None)
        recover = unit["kind"] == "chain" and (inflight == unit or unit in adopt)   # an earlier job already worked on this very segment
        inflight_path.write_text(json.dumps(unit))
        for attempt in range(RETRIES + 1):
            began = clock()
            receipt, returned = runner(unit, min(began + UNIT_SECONDS, start + budget_s), -1 if recover else unit["expect"])
            kind = classify(receipt, returned)
            if kind != "SETUP":
                break
        metrics = dict(numbers(receipt), source_verified=source_verified, elapsed_s=round(clock() - began, 3))
        if recover and unit["expect"] <= metrics.get("resumed_from_step", -1) <= unit["milestone"]:
            metrics.update(recovered_from_step=metrics["resumed_from_step"], resumed_from_step=unit["expect"])
        record = {"kind": unit["kind"], "arm": unit["arm"], "seed": unit["seed"], "class": kind, "quota": False, "run_id": batch,
                  "status": "CONTROLLER_COMPLETE" if kind == "OK" else "CONTROLLER_HOLD", "metrics": metrics, "attempts": attempt + 1}
        if kind == "OK" and unit["kind"] == "chain":
            previous = [r for r in records if r.get("kind", "chain") == "chain" and r["arm"] == unit["arm"] and r["seed"] == unit["seed"]]
            if P.verify(record, previous[-1] if previous else None):
                record.update({"class": "REVIEW", "status": "CONTROLLER_HOLD"})
        records.append(record)
        own.append(record)
        done.append(record)
        ledger_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in own))
        inflight_path.unlink()
        if record["class"] == "INTEGRITY":
            halted = 1
        elif record["class"] != "OK":
            blocked.add("chain" if unit["kind"] == "chain" else "noise")
    return report(records, done, halted, blocked)


def report(records, done, halted: int, blocked) -> Dict[str, Any]:
    """Flat numbers only (the job's exit payload). u<i>_ rows are the units of this job."""
    noise, following = noise_verdict(records), next_unit(records, blocked)
    out: Dict[str, Any] = {"units_run": len(done), "records_total": len(records), "halted": halted, "blocked_chain": int("chain" in blocked),
                           "blocked_noise": int("noise" in blocked), "noise_verdict": VERDICT[noise["verdict"]],
                           "fold_verdict": VERDICT[fold_verdict(records)], "work_remaining": int(following is not None and not halted)}
    chain = P.next_action([r for r in records if r.get("kind", "chain") == "chain"])
    out["chain_complete"] = int(chain["action"] == "stop" and chain["reason"] == "schedule_complete")
    out.update({"d_" + k: v for k, v in noise["d"].items()})
    for i, r in enumerate(done):
        m, end = r["metrics"], P.points(r["metrics"])
        last = end[max(end)] if end else {}
        row = {"kind": KIND[r["kind"]], "seed": r["seed"], "control": int(r["arm"] == "control"), "class": CLASS[r["class"]], "attempts": r["attempts"],
               "step": m.get("step", -1), "step_seconds": m.get("step_seconds", -1), "elapsed_s": m["elapsed_s"],
               "errno": m.get("errno", 0), "stage_code": m.get("stage_code", -1), **{k: last[k] for k in METRICS if k in last}}
        out.update({f"u{i}_{k}": v for k, v in row.items()})
    return out


def render(result: Dict[str, Any]) -> str:
    """Compact markdown for the handoff, from the job's flat result."""
    names = {v: k for k, v in KIND.items()}
    classes, verdicts = {v: k for k, v in CLASS.items()}, {v: k for k, v in VERDICT.items()}
    lines = [f"units {result.get('units_run', 0)}, halted {result.get('halted')}, noise {verdicts.get(result.get('noise_verdict'), '?')}, "
             f"fold {verdicts.get(result.get('fold_verdict'), '?')}, work remaining {result.get('work_remaining')}", "",
             "| unit | arm | seed | class | step | content | copy | derive | ret_ce | s/step |", "|---|---|---|---|---|---|---|---|---|---|"]
    for i in range(int(result.get("units_run", 0))):
        g = lambda k: result.get(f"u{i}_{k}", "")
        lines.append(f"| {names.get(g('kind'), '?')} | {'control' if g('control') else 'cdr'} | {g('seed')} | {classes.get(g('class'), '?')} | {g('step')} | "
                     f"{g('content_acc')} | {g('copy_acc')} | {g('derive_acc')} | {g('ret_ce')} | {g('step_seconds')} |")
    return "\n".join(lines) + "\n"


def attention(result: Dict[str, Any]) -> int:
    """1 only when a person or a model is needed: a halt, a blocked track, a non passing verdict or a finished registry."""
    bad = result.get("halted") or result.get("blocked_chain") or result.get("blocked_noise")
    return int(bool(bad or result.get("noise_verdict") in (3, 4) or result.get("fold_verdict") in (4, 6) or not result.get("work_remaining")))


if __name__ == "__main__":
    # ingest: python3 -m vincent.learning_control.controller research/controller
    root = Path(sys.argv[1])
    files = sorted((root / "results").glob("*.json"), key=lambda p: int(p.stem.split("_")[0]))
    latest = json.loads(files[-1].read_text())
    body = latest.get("quality_gate", latest)
    res = body.get("result", body)
    (root / "REPORT.md").write_text("# Controller report (generated)\n\n" + "".join(f"## {p.stem}\n\n" + render((lambda j: j.get('quality_gate', j).get('result', j))(json.loads(p.read_text()))) + "\n" for p in files[-5:]))
    (root / "STATE.json").write_text(json.dumps({"latest": files[-1].stem, "attention": attention(res), "work_remaining": res.get("work_remaining"),
                                                "halted": res.get("halted"), "noise_verdict": res.get("noise_verdict"), "fold_verdict": res.get("fold_verdict")}, sort_keys=True) + "\n")

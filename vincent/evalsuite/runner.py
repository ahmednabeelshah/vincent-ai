"""Run suites against a backend: resumable journal (realeval format, so ``scripts/compare_before_after.py`` pairs two
runs), executed scoring, Wilson + bootstrap CIs, calibration, factual reliability, accuracy-per-token, contamination
and a reproducibility manifest."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..benchmarks.realeval import harness as H
from . import contamination as C
from . import instances as I
from .stats import accuracy_block, calibration

SUITE_VERSION = "1.0.0"
_ROOT = Path(__file__).resolve().parents[2]
_SOURCES = {
    "evalsuite": ["vincent/evalsuite/instances.py", "vincent/evalsuite/runner.py", "vincent/evalsuite/backends.py"],
    "corpus_generators": ["vincent/datafactory/corpus/families.py", "vincent/datafactory/corpus/planning.py",
                          "vincent/datafactory/corpus/verify.py"],
    "realeval_longctx": ["vincent/benchmarks/realeval/suites.py", "vincent/evalab/tasks.py"],
    "repo_tasks": ["vincent/benchmarks/repo_tasks.py"],
    "sandbox": ["vincent/code_checks.py"],
}


def _sha_files(paths: Sequence[str]) -> str:
    h = hashlib.sha256()
    for p in paths:
        f = _ROOT / p
        h.update(p.encode() + b"\0" + (f.read_bytes() if f.exists() else b"<missing>"))
    return h.hexdigest()


def _git_rev() -> Optional[str]:
    try:
        return subprocess.run(["git", "-C", str(_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def manifest(backend, suites: Sequence[str], seed: int, n: int, samples: int, source: str,
             insts: Sequence[I.Instance]) -> Dict[str, Any]:
    return {"suite_version": SUITE_VERSION, "suite_hashes": {k: _sha_files(v) for k, v in _SOURCES.items()},
            "instances_sha256": hashlib.sha256("".join(i.id + i.prompt_sha256() for i in insts).encode()).hexdigest(),
            "suites": list(suites), "seed": seed, "n_per_suite": n, "samples": samples, "source": source,
            "backend": backend.info(), "git_commit": _git_rev(), "python": platform.python_version(),
            "canary": C.CANARY, "created": time.time()}


def plan_hash(m: Dict[str, Any]) -> str:
    keep = {k: m[k] for k in ("suite_version", "instances_sha256", "suites", "seed", "n_per_suite", "samples", "source")}
    keep["backend"] = {k: m["backend"].get(k) for k in ("id", "kind", "model", "decoding")}
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------------------------------------- one unit
def _repo_unit(backend, inst: I.Instance, row: Dict[str, Any], seed: int, seconds: float) -> I.Verdict:
    from ..agents.workspace import WorkspaceSpec, edit_workspace
    from ..benchmarks import repo_tasks as R
    task = next(t for t in R.load_tasks() if t["id"] == inst.payload["task_id"])
    turn = [0]

    def provider(messages, max_tokens, timeout):
        out = backend.chat(messages, seed + turn[0], row["key"], inst, turn[0])
        turn[0] += 1
        _account(row, out)
        return out["text"]
    with tempfile.TemporaryDirectory(prefix="vincent-evalsuite-repo-") as scratch:
        repo = R.materialize(task, Path(scratch))
        res = edit_workspace(repo, WorkspaceSpec.from_dict(task["spec"]), task["request"], provider,
                             tests_dir=Path(task["hidden_dir"]), session_dir=Path(scratch) / "session",
                             seconds=seconds, completion_budget=8192, patience=1,
                             independent=R.oracle_for(task, seed=inst.payload["seed"]))
    return I.Verdict(res.status == "passed", res.status if res.status in ("passed", "skipped") else "failed", res.detail[:200])


def _account(row, out) -> None:
    row["calls"] += 1
    row["prompt_tokens"] += int(out.get("prompt_tokens") or 0)
    row["completion_tokens"] += int(out.get("completion_tokens") or 0)
    if out.get("error"):
        row["errors"] = row.get("errors", 0) + 1


def run_unit(backend, inst: I.Instance, k: int, run_seed: int, *, seconds: float = 20.0) -> Dict[str, Any]:
    seed = int(hashlib.sha256(f"{run_seed}|{inst.suite}|{inst.id}|{k}".encode()).hexdigest()[:8], 16)
    row = {"key": f"{backend.id}|{inst.suite}|{inst.id}|{k}", "model": backend.id, "suite": inst.suite, "item": inst.id,
           "sample": k, "family": inst.family, "fresh": inst.fresh, "seed": seed, "prompt_sha256": inst.prompt_sha256(),
           "calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    if inst.check == "repo":
        v = _repo_unit(backend, inst, row, seed, max(seconds, 60.0))
        reply = ""
    else:
        out = backend.chat(inst.messages, seed, row["key"], inst, 0)
        _account(row, out)
        reply = out["text"]
        v = I.score(inst, reply, seconds=seconds)
    row.update(ok=bool(v.ok), status=v.status, detail=v.detail, **v.extra)
    if inst.suite == "calibration":
        row["confidence"] = I.parse_confidence(reply)
    if inst.suite in ("calibration", "math", "science", "factual", "longctx"):
        row["answer_key"] = I.answer_key(inst, reply)
    return row


# ---------------------------------------------------------------------------------------------- run
def run(backend, suites: Sequence[str], out_dir: Path, *, seed: int = 0, n: int = 8, samples: int = 1,
        source: str = "fresh", seconds: float = 20.0, corpus: Optional[Path] = C.DEFAULT_CORPUS,
        on_unit=None) -> Dict[str, Any]:
    insts = I.build(list(suites), seed, n, source)
    man = manifest(backend, suites, seed, n, samples, source, insts)
    ph = plan_hash(man)
    out_dir = Path(out_dir)
    journal = H.Journal(out_dir / "journal.jsonl", ph)
    backend.bind(journal)
    stopped = None
    for inst in insts:
        for k in range(samples):
            key = f"{backend.id}|{inst.suite}|{inst.id}|{k}"
            if key in journal.done:
                continue
            try:
                row = run_unit(backend, inst, k, seed, seconds=seconds)
            except H.BudgetExceeded as e:
                stopped = str(e)
                break
            journal.result(row)
            if on_unit:
                on_unit(row)
        if stopped:
            break
    rows = [r for r in journal.done.values() if r["model"] == backend.id]
    report = {"canary": C.CANARY, "plan_hash": ph, "manifest": man, "complete": stopped is None and
              len(rows) == len(insts) * samples, "stopped": stopped, "units_done": len(rows),
              "units_total": len(insts) * samples, "summary": summarize(rows)}
    if getattr(backend, "budget", None) is not None:
        report["budget"] = backend.budget.as_dict()
    if corpus is not None and Path(corpus).exists():
        report["contamination"] = {"ngram": C.ngram_report(insts, C.NgramIndex.from_jsonl(corpus)),
                                   "canary_in_corpus": C.scan_canary([Path(corpus)]),
                                   "fixed_fixture_suites": sorted({i.suite for i in insts if not i.fresh})}
    report["evidence"] = evidence_level(report)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8")
    (out_dir / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    from .report import render
    (out_dir / "report.md").write_text(render(report), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------------------------- summary
def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by = defaultdict(list)
    for r in rows:
        by[r["suite"]].append(r)
    out: Dict[str, Any] = {"suites": {}}
    for s, rs in sorted(by.items()):
        judged = [r for r in rs if r["status"] != "skipped"]
        tok = sum(r["prompt_tokens"] + r["completion_tokens"] for r in rs)
        blk = accuracy_block([r["ok"] for r in judged])
        blk.update(skipped=len(rs) - len(judged), tokens=tok, tokens_per_item=round(tok / len(rs), 1),
                   correct_per_1k_tokens=round(1000 * blk["correct"] / tok, 4) if tok else None,
                   errors=sum(r.get("errors", 0) for r in rs))
        if s == "calibration":
            blk["stated_confidence"] = calibration([r["confidence"] for r in rs if r.get("confidence") is not None],
                                                   [r["ok"] for r in rs if r.get("confidence") is not None])
            blk["confidence_coverage"] = round(sum(r.get("confidence") is not None for r in rs) / len(rs), 4)
        agree = _agreement(rs)
        if agree:
            blk["sample_agreement_calibration"] = agree
        if s == "factual":
            ans = [r for r in rs if r.get("answerable")]
            un = [r for r in rs if r.get("answerable") is False]
            oc = Counter(r.get("outcome") for r in ans)
            blk["factual"] = {"answerable": len(ans), "unanswerable": len(un),
                              "answerable_accuracy": round(oc["correct"] / len(ans), 4) if ans else None,
                              "answerable_abstain_rate": round(oc["abstained"] / len(ans), 4) if ans else None,
                              "answerable_wrong_rate": round((oc["wrong"] + oc["no_answer"]) / len(ans), 4) if ans else None,
                              "unanswerable_abstain_rate": round(sum(r["ok"] for r in un) / len(un), 4) if un else None,
                              "hallucination_rate": round(sum(not r["ok"] for r in un) / len(un), 4) if un else None}
        out["suites"][s] = blk
    judged = [r for r in rows if r["status"] != "skipped"]
    tok = sum(r["prompt_tokens"] + r["completion_tokens"] for r in rows)
    out["overall"] = accuracy_block([r["ok"] for r in judged])
    out["overall"].update(tokens=tok, correct_per_1k_tokens=round(1000 * out["overall"]["correct"] / tok, 4) if tok else None)
    out["efficiency"] = {s: {"accuracy": b["accuracy"], "tokens_per_item": b["tokens_per_item"],
                             "correct_per_1k_tokens": b["correct_per_1k_tokens"]} for s, b in out["suites"].items()}
    return out


def _agreement(rs: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Confidence = share of an item's samples whose extracted answer equals the majority answer; scored on the
    majority answer's correctness (the first sample with that answer)."""
    items = defaultdict(list)
    for r in rs:
        items[r["item"]].append(r)
    if not items or max(len(v) for v in items.values()) < 2:
        return None
    conf, ok = [], []
    for v in items.values():
        keys = [r.get("answer_key") for r in v]
        if not any(keys):
            continue
        maj, c = Counter(k for k in keys if k).most_common(1)[0]
        conf.append(c / len(v))
        ok.append(next(r["ok"] for r in v if r.get("answer_key") == maj))
    return calibration(conf, ok)


def perturbation(backend_factory, suites: Sequence[str], out_dir: Path, *, seed: int = 0, new_seed: int = 1,
                 n: int = 8, seconds: float = 20.0) -> Dict[str, Any]:
    """Perturbation gap: accuracy on the frozen public instances vs instances regenerated with ``new_seed`` (same
    generators and checkers). ``backend_factory()`` returns a fresh backend per arm (budgets are per arm)."""
    suites = [s for s in suites if s in I.FROZEN_OK]
    arms = {}
    for arm, src, sd in (("original", "frozen", seed), ("regenerated", "fresh", new_seed)):
        arms[arm] = run(backend_factory(), suites, Path(out_dir) / arm, seed=sd, n=n, source=src, seconds=seconds,
                        corpus=None)
    rows = {}
    for arm in arms:
        lines = (Path(out_dir) / arm / "journal.jsonl").read_text(encoding="utf-8").splitlines()
        rows[arm] = [r for r in (json.loads(x) for x in lines if x.strip()) if r.get("type") == "result"]
    gaps = {}
    for s in suites:
        a = [float(r["ok"]) for r in rows["original"] if r["suite"] == s and r["status"] != "skipped"]
        b = [float(r["ok"]) for r in rows["regenerated"] if r["suite"] == s and r["status"] != "skipped"]
        gaps[s] = C.perturbation_gap(a, b, seed=seed)
    out = {"canary": C.CANARY, "seeds": {"original": seed, "regenerated": new_seed}, "suites": gaps,
           "suspect_suites": [s for s, g in gaps.items() if g and g["suspect"]],
           "evidence": arms["original"]["evidence"]}
    (Path(out_dir) / "perturbation.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return out


def evidence_level(report: Dict[str, Any]) -> Dict[str, str]:
    kind = report["manifest"]["backend"]["kind"]
    if kind == "scripted":
        return {"level": "L0", "statement": "Harness validation only: a scripted backend replied with known-correct or "
                "known-wrong answers. These numbers validate checkers, CIs and journals; they are NOT a measure of "
                "intelligence of any model."}
    return {"level": "L1", "statement": "Single-run measurement of one served model on small, synthetic, seeded suites "
            "with executed checks. Not comparable to public leaderboards and NOT evidence of frontier equivalence."}

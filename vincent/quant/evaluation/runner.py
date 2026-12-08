"""Score a backend on an eval set with the executed family checkers.

Refuses to score unless a passing contamination report bound to this eval set is supplied. Writes (all under
``out_dir``): ``journal.jsonl`` (realeval journal format, resumable, budget charges; rows carry ``suite=family``,
``item``, ``sample``, ``ok`` so ``scripts/compare_before_after.py`` pairs two runs), ``report.json`` and ``report.md``.

Per row: correctness and error class from ``Family.check`` (``score_source=exact_match``), holdout axes, token counts,
optional stated confidence (``CONFIDENCE: 0.8``), optional assistant-only eval loss (``loss_fn(item) -> float`` or a
precomputed ``losses`` mapping, e.g. from an owner-run notebook), and the raw output: secret-redacted and truncated to
``max_output_chars``.
"""
from __future__ import annotations

import hashlib
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from ...benchmarks.realeval import harness as H
from ...datafactory.corpus.guard import prompt_hash
from ...evalsuite.contamination import CANARY
from ...evalsuite.runner import _git_rev
from ...evalsuite.stats import accuracy_block, calibration
from ...security.secret_scan import redact, secret_env_values
from . import contamination as QC
from .datasets import EvalSet
from .protocol import ERROR_CLASSES, SCORE_SOURCE, EvalItem, FamilyLike, family_source_sha256, parse_confidence, sha256_json

SCHEMA = "vincent.quant.evalrun/v1"
MAX_OUTPUT_CHARS = 1500
LossFn = Callable[[EvalItem], float]


def bounded_output(text: str, limit: int = MAX_OUTPUT_CHARS) -> Dict[str, Any]:
    t = redact(text or "", secret_env_values())
    return {"raw_output": t[:limit], "output_truncated": len(t) > limit, "output_chars": len(text or "")}


def plan_hash(eval_set: EvalSet, backend_info: Dict[str, Any], contamination_sha: str, system: str) -> str:
    return sha256_json({"schema": SCHEMA, "set_id": eval_set.set_id, "contamination": contamination_sha,
                        "system": system, "backend": {k: backend_info.get(k) for k in ("id", "kind", "model", "decoding")}})


def _seed(set_id: str, item_id: str) -> int:
    return int(hashlib.sha256(f"{set_id}|{item_id}".encode()).hexdigest()[:8], 16)


def score_unit(backend, families: Mapping[str, FamilyLike], item: EvalItem, axes: List[str], set_id: str, *,
               system: str = "", loss: Optional[float] = None, max_output_chars: int = MAX_OUTPUT_CHARS) -> Dict[str, Any]:
    key = f"{backend.id}|{item.family}|{item.id}|0"
    seed = _seed(set_id, item.id)
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": item.prompt}]
    out = backend.chat(messages, seed, key, item, 0)
    reply = out.get("text") or ""
    try:
        v = families[item.family].check(item, reply)
        correct, extracted, err = bool(v.correct), v.extracted, str(v.error_class)
    except Exception as e:                                           # checker crash: never counted correct
        correct, extracted, err = False, None, "checker_error"
        out = {**out, "error": out.get("error") or f"checker:{type(e).__name__}"}
    err = "correct" if correct else (err if err not in ("correct", "", "None") else "wrong_value")
    row = {"key": key, "model": backend.id, "suite": item.family, "item": item.id, "sample": 0, "family": item.family,
           "split": item.split, "axes": list(axes), "seed": seed, "prompt_sha256": prompt_hash(item.prompt),
           "item_sha256": item.content_sha256(), "ok": correct, "correct": correct,
           "status": "passed" if correct else "failed", "error_class": err,
           "extracted": None if extracted is None else str(extracted)[:120], "score_source": SCORE_SOURCE,
           "prompt_tokens": int(out.get("prompt_tokens") or 0), "completion_tokens": int(out.get("completion_tokens") or 0),
           "confidence": parse_confidence(reply), "loss": None if loss is None else float(loss),
           "error": out.get("error")}
    row.update(bounded_output(reply, max_output_chars))
    return row


def run(backend, eval_set: EvalSet, out_dir: Path, *, families: Mapping[str, FamilyLike],
        contamination: Optional[Dict[str, Any]], loss_fn: Optional[LossFn] = None,
        losses: Optional[Mapping[str, float]] = None, system: str = "", max_output_chars: int = MAX_OUTPUT_CHARS,
        on_unit=None) -> Dict[str, Any]:
    QC.require_clean(contamination, eval_set.set_id)                 # raises ContaminationRefused: nothing scored
    unknown = sorted({it.family for it in eval_set.items()} - set(families))
    if unknown:
        raise KeyError(f"no checker for families {unknown}")
    info = backend.info()
    ph = plan_hash(eval_set, info, contamination["report_sha256"], system)
    out_dir = Path(out_dir)
    journal = H.Journal(out_dir / "journal.jsonl", ph)
    backend.bind(journal)
    axes = eval_set.axes()
    stopped = None
    for it in eval_set.items():
        key = f"{backend.id}|{it.family}|{it.id}|0"
        if key in journal.done:
            continue
        loss = loss_fn(it) if loss_fn else (losses or {}).get(it.id)
        try:
            row = score_unit(backend, families, it, axes[it.id], eval_set.set_id, system=system, loss=loss,
                             max_output_chars=max_output_chars)
        except H.BudgetExceeded as e:
            stopped = str(e)
            break
        journal.result(row)
        if on_unit:
            on_unit(row)
    rows = [r for r in journal.done.values() if r["model"] == backend.id]
    checkers = {n: family_source_sha256(families[n]) for n in sorted({it.family for it in eval_set.items()})}
    m = eval_set.manifest
    drift = sorted(n for n, h in checkers.items() if m.get("family_sources", {}).get(n) not in (None, h))
    report = {"schema": SCHEMA, "canary": CANARY, "plan_hash": ph, "created": time.time(), "git_commit": _git_rev(),
              "eval_set": {k: m.get(k) for k in ("set_id", "kind", "split", "seed", "items_sha256", "n_items",
                                                 "holdout_spec_sha256")},
              "backend": info, "system_prompt_sha256": hashlib.sha256(system.encode()).hexdigest(),
              "contamination": {k: contamination.get(k) for k in ("report_sha256", "passed", "training_digest",
                                                                  "flagged_fraction")},
              "checker_sha256": checkers, "checker_drift": drift,
              "loss_source": "loss_fn" if loss_fn else ("precomputed" if losses else None),
              "complete": stopped is None and len(rows) == len(eval_set.records), "stopped": stopped,
              "units_done": len(rows), "units_total": len(eval_set.records), "summary": summarize(rows),
              "score_source": SCORE_SOURCE, "evidence": evidence_level(info)}
    if getattr(backend, "budget", None) is not None:
        report["budget"] = backend.budget.as_dict()
    report["report_sha256"] = sha256_json({k: v for k, v in report.items() if k != "report_sha256"})
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    (out_dir / "report.md").write_text(render(report), encoding="utf-8")
    return report


def load_run(run_dir: Path) -> Dict[str, Any]:
    """{"report": report.json, "rows": result rows of the reported backend} (report digest verified)."""
    d = Path(run_dir)
    rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
    if rep.get("report_sha256") != sha256_json({k: v for k, v in rep.items() if k != "report_sha256"}):
        raise ValueError(f"{d}/report.json digest mismatch (edited?)")
    lines = [json.loads(x) for x in (d / "journal.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    if not lines or lines[0].get("plan_hash") != rep["plan_hash"]:
        raise ValueError(f"{d}/journal.jsonl does not belong to report plan {rep['plan_hash']}")
    rows = {}
    for r in lines[1:]:
        if r.get("type") == "result" and r.get("model") == rep["backend"]["id"]:
            rows[r["item"]] = r
    return {"report": rep, "rows": list(rows.values()), "journal_sha256": hashlib.sha256(
        (d / "journal.jsonl").read_bytes()).hexdigest()}


# ---------------------------------------------------------------------------------------------- summary
def _stats(xs: Sequence[float]) -> Dict[str, Any]:
    xs = [float(x) for x in xs if x is not None]
    return {"n": len(xs), "mean": round(statistics.fmean(xs), 6) if xs else None,
            "median": round(statistics.median(xs), 6) if xs else None}


def _errors(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    c = Counter(r["error_class"] for r in rows)
    n = len(rows)
    return {"counts": {k: c[k] for k in ERROR_CLASSES if c[k]} | {k: v for k, v in c.items() if k not in ERROR_CLASSES},
            "rates": {k: round(c[k] / n, 4) for k in ERROR_CLASSES} if n else {}}


def summarize(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    fam, strata = defaultdict(list), defaultdict(list)
    for r in rows:
        fam[r["family"]].append(r)
        for a in (r.get("axes") or ["in_distribution"]):
            strata[a].append(r)
    out: Dict[str, Any] = {"overall": accuracy_block([r["correct"] for r in rows])}
    out["overall"]["errors"] = _errors(rows)
    out["overall"]["format_error_rate"] = out["overall"]["errors"]["rates"].get("format")
    out["tokens"] = {"completion": _stats([r["completion_tokens"] for r in rows]),
                     "prompt": _stats([r["prompt_tokens"] for r in rows]),
                     "output_chars": _stats([r.get("output_chars", 0) for r in rows])}
    out["loss"] = _stats([r.get("loss") for r in rows])
    out["families"] = {}
    for f, rs in sorted(fam.items()):
        blk = accuracy_block([r["correct"] for r in rs])
        blk.update(errors=_errors(rs), completion_tokens=_stats([r["completion_tokens"] for r in rs]),
                   loss=_stats([r.get("loss") for r in rs]))
        out["families"][f] = blk
    out["strata"] = {a: accuracy_block([r["correct"] for r in rs]) for a, rs in sorted(strata.items())}
    conf = [(r["confidence"], r["correct"]) for r in rows if r.get("confidence") is not None]
    out["calibration"] = calibration([c for c, _ in conf], [y for _, y in conf]) if conf else None
    out["confidence_coverage"] = round(len(conf) / len(rows), 4) if rows else None
    out["transport_errors"] = sum(1 for r in rows if r.get("error"))
    out["checker_errors"] = sum(1 for r in rows if r["error_class"] == "checker_error")
    return out


def evidence_level(info: Dict[str, Any]) -> Dict[str, str]:
    if info.get("kind") == "scripted":
        return {"level": "L0", "statement": "Harness validation only (scripted backend). NOT a measure of any model."}
    return {"level": "L1", "statement": "Single-run measurement on small synthetic quant suites with executed checks. "
            "No profitability, live-trading or frontier-equivalence claim."}


def _f(v) -> str:
    return "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def render(rep: Dict[str, Any]) -> str:
    s, b, es = rep["summary"], rep["backend"], rep["eval_set"]
    o = s["overall"]
    lines = ["# Vincent quant evaluation", "", f"**Evidence {rep['evidence']['level']}.** {rep['evidence']['statement']}", "",
             f"- backend `{b['id']}` ({b['kind']}; model={b.get('model')}, revision={b.get('revision') or '-'})",
             f"- eval set `{es['set_id'][:16]}` ({es['kind']}/{es['split']}, seed {es['seed']}, {es['n_items']} items)",
             f"- contamination passed: {rep['contamination']['passed']} (report {rep['contamination']['report_sha256'][:16]})",
             f"- complete: {rep['complete']} ({rep['units_done']}/{rep['units_total']})"
             + (f", stopped: {rep['stopped']}" if rep.get("stopped") else ""),
             f"- overall {o['correct']}/{o['n']} = {_f(o['accuracy'])}, Wilson95 {o['wilson95']}, format-error rate "
             f"{_f(o['format_error_rate'])}",
             f"- completion tokens mean/median {s['tokens']['completion']['mean']}/{s['tokens']['completion']['median']}; "
             f"eval loss mean {_f(s['loss']['mean'])} (n={s['loss']['n']})", "",
             "| family | n | accuracy | Wilson 95% | format | sign | magnitude | rounding | wrong | loss |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for f, blk in s["families"].items():
        r = blk["errors"]["rates"]
        lines.append(f"| {f} | {blk['n']} | {_f(blk['accuracy'])} | {blk['wilson95']} | {_f(r.get('format'))} | "
                     f"{_f(r.get('sign_error'))} | {_f(r.get('magnitude_error'))} | {_f(r.get('rounding'))} | "
                     f"{_f(r.get('wrong_value'))} | {_f(blk['loss']['mean'])} |")
    lines += ["", "| stratum | n | accuracy | Wilson 95% |", "|---|---|---|---|"]
    lines += [f"| {a} | {blk['n']} | {_f(blk['accuracy'])} | {blk['wilson95']} |" for a, blk in s["strata"].items()]
    if s.get("calibration"):
        lines += ["", f"Calibration (stated confidence, coverage {s['confidence_coverage']}): {s['calibration']}"]
    lines += ["", f"<!-- {rep['canary']} -->", ""]
    return "\n".join(lines)

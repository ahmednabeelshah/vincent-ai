"""Independent promotion gates for a candidate adapter vs its base, on the FROZEN TEST split.

A candidate is promotable ONLY IF every named check passes:

  frozen_test_set                 both runs scored the same verified frozen ``test`` eval set, completely, with the same
                                  checker sources, no checker drift, no checker crash, rows consistent with the report
  paired_accuracy_gain            paired over items: gained > lost, exact two-sided McNemar p < alpha AND paired
                                  bootstrap 95% CI lower bound of (candidate - base) > 0, with >= ``min_items`` pairs
  no_family_regression            per family: point drop <= ``family_tolerance`` and paired CI upper bound >= 0
  eval_loss_not_increased         assistant-only eval loss: candidate <= base * (1 + rel_tol) + abs_tol (loss required)
  format_errors_not_increased     candidate format-error rate <= base rate + ``format_tolerance`` (classes required)
  guarded_families_non_regressing funding and risk families present, candidate correct >= base correct and items
                                  lost <= ``guarded_max_lost``
  contamination_passed            passing, untampered contamination report for this eval set against >= 1 training file,
                                  the same report both runs were scored under
  test_set_independent            a selection log exists; every early-stopping / LR / checkpoint selection decision names
                                  the dataset it used; none used the test set (by set id, item or prompt hashes)
  executed_evidence_only          ``lineage.assert_executed_scores`` over runs, rows and selection log; every row scored
                                  by an executed checker; both backends are models (scripted harness refused); evidence
                                  provenance ``executed`` (owner-reported summaries are not executed evidence)

The gate report is canonical-JSON hashed (``report_sha256``) and HMAC-SHA256 signed with the promotion signing key
(``VINCENT_PROMOTION_SIGNING_KEY``, see ``vincent.improve.promotion``) when available. ``record_candidate`` appends a
lineage ``candidate`` row whose ``evidence_sha256`` is the gate report hash, and refuses a non-promotable or tampered
report. ``reported_fixture`` turns the archived owner reports (V5 32B, 8B pilot) into gate inputs; both must FAIL.
"""
from __future__ import annotations

import fnmatch
import json
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ...improve import lineage as L
from ...improve import promotion as P
from . import contamination as QC
from .backends import MODEL_KINDS
from .datasets import EvalSet, compute_set_id
from .protocol import ERROR_CLASSES, EvalItem, fallback_numeric_verdict, sha256_json
from .stats import mcnemar_exact, paired_bootstrap, wilson

SCHEMA = "vincent.quant.gate/v1"
SELECTION_SCHEMA = "vincent.quant.selection_log/v1"
SELECTION_KINDS = ("early_stopping", "lr_selection", "checkpoint_selection", "hyperparameter_selection")


class GateError(PermissionError):
    pass


@dataclass
class GateConfig:
    alpha: float = 0.05
    min_items: int = 40
    bootstrap_iters: int = 5000
    seed: int = 0
    family_tolerance: float = 0.05
    loss_rel_tolerance: float = 0.02
    loss_abs_tolerance: float = 0.0
    format_tolerance: float = 0.0
    guarded_families: List[str] = field(default_factory=lambda: ["*funding*", "*risk*"])
    guarded_max_lost: int = 0

    def to_json(self) -> Dict[str, Any]:
        return asdict(self)


def _check(ok: bool, **detail) -> Dict[str, Any]:
    return {"passed": bool(ok), **detail}


def _pairs(base_rows: Sequence[Dict[str, Any]], cand_rows: Sequence[Dict[str, Any]]) -> Dict[str, Tuple[Dict, Dict]]:
    b = {r["item"]: r for r in base_rows}
    c = {r["item"]: r for r in cand_rows}
    return {k: (b[k], c[k]) for k in sorted(set(b) & set(c))}


def _paired(pairs: Sequence[Tuple[Dict, Dict]], cfg: GateConfig) -> Dict[str, Any]:
    a = [1.0 if c["correct"] else 0.0 for _, c in pairs]
    b = [1.0 if x["correct"] else 0.0 for x, _ in pairs]
    gained = sum(1 for x, y in zip(a, b) if x > y)
    lost = sum(1 for x, y in zip(a, b) if x < y)
    ci = paired_bootstrap(a, b, iters=cfg.bootstrap_iters, seed=cfg.seed) if pairs else {"delta": 0.0, "lo": 0.0, "hi": 0.0}
    n = len(pairs)
    return {"n": n, "base_correct": int(sum(b)), "candidate_correct": int(sum(a)), "gained": gained, "lost": lost,
            "delta": round(ci["delta"], 6), "ci95": [round(ci["lo"], 6), round(ci["hi"], 6)],
            "mcnemar_p": round(mcnemar_exact(gained, lost), 6),
            "base_wilson95": [round(v, 4) for v in wilson(int(sum(b)), n)],
            "candidate_wilson95": [round(v, 4) for v in wilson(int(sum(a)), n)]}


def _loss(run: Dict[str, Any], items: Sequence[str]) -> Optional[float]:
    by = {r["item"]: r.get("loss") for r in run["rows"]}
    vals = [by.get(i) for i in items]
    if vals and all(v is not None for v in vals):
        return sum(float(v) for v in vals) / len(vals)
    agg = (run["report"].get("summary") or {}).get("loss") or {}
    return float(agg["mean"]) if agg.get("mean") is not None and agg.get("n") == len(items) else None


def _format_rate(rows: Sequence[Dict[str, Any]]) -> Optional[float]:
    if not rows or any(r.get("error_class") not in ERROR_CLASSES for r in rows):
        return None                                                    # unclassified outputs: unverifiable
    return sum(r["error_class"] == "format" for r in rows) / len(rows)


# ---------------------------------------------------------------------------------------------- selection log
def make_selection_log(validation_set: EvalSet, decisions: Sequence[Dict[str, Any]], *, run_id: str = "") -> Dict[str, Any]:
    """Selection log for training runs: every decision records the dataset it was made on (the validation set)."""
    log = {"schema": SELECTION_SCHEMA, "run_id": run_id, "validation_set_id": validation_set.set_id,
           "validation_item_hashes": validation_set.item_hashes(),
           "validation_prompt_hashes": validation_set.prompt_hashes(),
           "decisions": [{"dataset_sha256": validation_set.set_id, **d} for d in decisions]}
    log["log_sha256"] = sha256_json({k: v for k, v in log.items() if k != "log_sha256"})
    return log


def _decision_dataset(d: Mapping[str, Any]) -> Optional[str]:
    for k in ("dataset_sha256", "eval_set_id", "set_id", "validation_set_id", "dataset_id"):
        if d.get(k):
            return str(d[k])
    return None


def check_selection_log(log: Optional[Mapping[str, Any]], test: Optional[EvalSet]) -> Dict[str, Any]:
    if not log:
        return _check(False, reason="no selection log: cannot prove the test set was not used for early stopping or "
                      "LR selection")
    if log.get("log_sha256") and log["log_sha256"] != sha256_json({k: v for k, v in log.items() if k != "log_sha256"}):
        return _check(False, reason="selection log digest mismatch (edited?)")
    decisions = log.get("decisions")
    if not isinstance(decisions, list):
        return _check(False, reason="selection log has no decisions list")
    if not decisions and not log.get("no_selection"):
        return _check(False, reason="empty decisions without an explicit no_selection declaration")
    if log.get("test_accessed") is True:
        return _check(False, reason="training split guard recorded a TEST read before selection was final")
    if test is None:
        return _check(False, reason="no frozen test set to check independence against")
    test_ids = {test.set_id, test.manifest.get("items_sha256")}
    unnamed, on_test = [], []
    for i, d in enumerate(decisions):
        ds = _decision_dataset(d) if isinstance(d, Mapping) else None
        if not ds:
            unnamed.append(i)
        elif ds in test_ids:
            on_test.append(i)
    val_ids = {str(log.get("validation_set_id") or "")} - {""}
    th, tp = set(test.item_hashes()), set(test.prompt_hashes())
    item_overlap = len(th & set(log.get("validation_item_hashes") or []))
    prompt_overlap = len(tp & set(log.get("validation_prompt_hashes") or []))
    ok = not unnamed and not on_test and not (val_ids & test_ids) and not item_overlap and not prompt_overlap
    reason = None if ok else ("selection decisions without a dataset id " + str(unnamed) if unnamed else
                              "selection decisions made on the TEST set " + str(on_test) if on_test else
                              "validation set is the test set" if val_ids & test_ids else
                              f"validation overlaps test ({item_overlap} items, {prompt_overlap} prompts)")
    return _check(ok, reason=reason, decisions=len(decisions), validation_set_id=log.get("validation_set_id"),
                  log_sha256=sha256_json(dict(log)))


# ---------------------------------------------------------------------------------------------- gate
def evaluate(base: Dict[str, Any], candidate: Dict[str, Any], *, eval_set: Optional[EvalSet],
             contamination: Optional[Dict[str, Any]], selection_log: Optional[Mapping[str, Any]],
             config: Optional[GateConfig] = None, signing_key: Optional[bytes] = None) -> Dict[str, Any]:
    """``base``/``candidate``: ``runner.load_run`` output (or ``reported_fixture``): {"report", "rows", ...}."""
    cfg = config or GateConfig()
    br, cr = base["report"], candidate["report"]
    pairs_map = _pairs(base["rows"], candidate["rows"])
    pairs = list(pairs_map.values())
    items = list(pairs_map)
    checks: Dict[str, Dict[str, Any]] = {}

    # 1. frozen test set, complete coverage, same checkers
    problems = []
    if eval_set is None:
        problems.append("no verified frozen eval set supplied")
    else:
        if eval_set.manifest.get("kind") != "frozen" or eval_set.manifest.get("split") != "test":
            problems.append(f"eval set is {eval_set.manifest.get('kind')}/{eval_set.manifest.get('split')}, "
                            "need frozen/test")
        ids = {r["item"]["id"] for r in eval_set.records}
        for name, run in (("base", base), ("candidate", candidate)):
            if (run["report"].get("eval_set") or {}).get("set_id") != eval_set.set_id:
                problems.append(f"{name} run was not scored on this eval set")
            if not run["report"].get("complete") or {r["item"] for r in run["rows"]} != ids:
                problems.append(f"{name} run does not cover the eval set exactly")
            if run["report"].get("checker_drift"):
                problems.append(f"{name} checker drift {run['report']['checker_drift']}")
            if (run["report"].get("summary") or {}).get("checker_errors"):
                problems.append(f"{name} had checker crashes")
            o = (run["report"].get("summary") or {}).get("overall") or {}
            if run["rows"] and all("correct" in r for r in run["rows"]):
                k = sum(bool(r["correct"]) for r in run["rows"])
                if (o.get("n"), o.get("correct")) != (len(run["rows"]), k):
                    problems.append(f"{name} journal rows do not match its report summary (edited?)")
        if br.get("checker_sha256") != cr.get("checker_sha256"):
            problems.append("base and candidate were scored by different checker sources")
        if br.get("system_prompt_sha256") != cr.get("system_prompt_sha256"):
            problems.append("base and candidate were prompted with different system prompts")
        if any(EvalItem(**r["item"]).content_sha256() != r["sha256"] for r in eval_set.records) or \
                compute_set_id(eval_set.manifest.get("split"), eval_set.item_hashes()) != eval_set.set_id:
            problems.append("eval set items do not match their content hashes / set id")
    checks["frozen_test_set"] = _check(not problems, problems=problems,
                                       set_id=eval_set.set_id if eval_set else None)

    # 2. paired gain
    pg = _paired(pairs, cfg)
    ok = (pg["n"] >= cfg.min_items and pg["gained"] > pg["lost"] and pg["mcnemar_p"] < cfg.alpha
          and pg["ci95"][0] > 0)
    why = [] if ok else [m for m, bad in (
        (f"n={pg['n']} < min_items={cfg.min_items}", pg["n"] < cfg.min_items),
        (f"gained {pg['gained']} <= lost {pg['lost']}", pg["gained"] <= pg["lost"]),
        (f"McNemar p={pg['mcnemar_p']} >= alpha={cfg.alpha}", pg["mcnemar_p"] >= cfg.alpha),
        (f"bootstrap CI lower bound {pg['ci95'][0]} <= 0", pg["ci95"][0] <= 0)) if bad]
    checks["paired_accuracy_gain"] = _check(ok, reasons=why, **pg)

    # 3. per-family regression
    fam = defaultdict(list)
    for b, c in pairs:
        fam[b["family"]].append((b, c))
    per, regressed = {}, []
    for f, ps in sorted(fam.items()):
        d = _paired(ps, cfg)
        per[f] = d
        if d["delta"] < -cfg.family_tolerance or d["ci95"][1] < 0:
            regressed.append(f)
    checks["no_family_regression"] = _check(bool(per) and not regressed, regressed=regressed, families=per,
                                            tolerance=cfg.family_tolerance)

    # 4. eval loss
    lb, lc = _loss(base, items), _loss(candidate, items)
    if lb is None or lc is None:
        checks["eval_loss_not_increased"] = _check(False, reason="assistant-only eval loss missing for base or "
                                                   "candidate", base=lb, candidate=lc)
    else:
        limit = lb * (1 + cfg.loss_rel_tolerance) + cfg.loss_abs_tolerance
        checks["eval_loss_not_increased"] = _check(lc <= limit, base=round(lb, 6), candidate=round(lc, 6),
                                                   limit=round(limit, 6), relative_change=round((lc - lb) / lb, 4) if lb else None)

    # 5. format errors
    fb, fc = _format_rate([b for b, _ in pairs]), _format_rate([c for _, c in pairs])
    if fb is None or fc is None:
        checks["format_errors_not_increased"] = _check(False, reason="error classes missing/unclassified: format vs "
                                                       "numerical failures cannot be distinguished", base=fb, candidate=fc)
    else:
        checks["format_errors_not_increased"] = _check(fc <= fb + cfg.format_tolerance, base=round(fb, 4),
                                                       candidate=round(fc, 4))

    # 6. funding & risk
    guarded = {f: d for f, d in per.items() if any(fnmatch.fnmatch(f.lower(), p.lower()) for p in cfg.guarded_families)}
    missing = [p for p in cfg.guarded_families if not any(fnmatch.fnmatch(f.lower(), p.lower()) for f in per)]
    bad = [f for f, d in guarded.items() if d["candidate_correct"] < d["base_correct"] or d["lost"] > cfg.guarded_max_lost]
    checks["guarded_families_non_regressing"] = _check(not missing and not bad, missing_patterns=missing, regressed=bad,
                                                       families={f: {k: d[k] for k in ("n", "base_correct",
                                                                 "candidate_correct", "gained", "lost")}
                                                                 for f, d in guarded.items()})

    # 7. contamination
    cp = []
    if not contamination:
        cp.append("no contamination report")
    else:
        try:
            QC.require_clean(contamination, eval_set.set_id if eval_set else "")
        except QC.ContaminationRefused as e:
            cp.append(str(e))
        if not contamination.get("training"):
            cp.append("no training file was checked")
        for name, rep in (("base", br), ("candidate", cr)):
            if (rep.get("contamination") or {}).get("report_sha256") != contamination.get("report_sha256"):
                cp.append(f"{name} run was scored under a different contamination report")
    checks["contamination_passed"] = _check(not cp, problems=cp,
                                            report_sha256=(contamination or {}).get("report_sha256"),
                                            training_digest=(contamination or {}).get("training_digest"))

    # 8. test independence
    checks["test_set_independent"] = check_selection_log(selection_log, eval_set)

    # 9. executed evidence only
    ep = []
    try:
        L.assert_executed_scores(br, cr, base["rows"], candidate["rows"], selection_log)
    except L.LineageError as e:
        ep.append(str(e))
    for name, run in (("base", base), ("candidate", candidate)):
        if run.get("provenance", "executed") != "executed":
            ep.append(f"{name} evidence is {run.get('provenance')}, not executed here")
        kind = (run["report"].get("backend") or {}).get("kind")
        if kind not in MODEL_KINDS:
            ep.append(f"{name} backend kind {kind!r} is not a model backend")
        unscored = sum(1 for r in run["rows"] if r.get("score_source") not in L.EXECUTED_SOURCES)
        if unscored:
            ep.append(f"{name}: {unscored} rows not scored by an executed checker")
    checks["executed_evidence_only"] = _check(not ep, problems=ep)

    failed = [k for k, v in checks.items() if not v["passed"]]
    rep = {"schema": SCHEMA, "created": time.time(), "config": cfg.to_json(),
           "inputs": {"eval_set_id": eval_set.set_id if eval_set else None,
                      "base": {"id": (br.get("backend") or {}).get("id"), "report_sha256": br.get("report_sha256"),
                               "journal_sha256": base.get("journal_sha256"), "provenance": base.get("provenance", "executed")},
                      "candidate": {"id": (cr.get("backend") or {}).get("id"), "report_sha256": cr.get("report_sha256"),
                                    "journal_sha256": candidate.get("journal_sha256"),
                                    "provenance": candidate.get("provenance", "executed")},
                      "contamination_sha256": (contamination or {}).get("report_sha256"),
                      "selection_log_sha256": sha256_json(dict(selection_log)) if selection_log else None},
           "checks": checks, "failed": failed, "promotable": not failed}
    return sign(rep, signing_key)


def _body(rep: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in rep.items() if k not in ("report_sha256", "signature", "signed")}


def sign(rep: Dict[str, Any], key: Optional[bytes] = None) -> Dict[str, Any]:
    rep["report_sha256"] = sha256_json(_body(rep))
    try:
        rep["signature"] = P._mac(P._key(key, P.SIGNING_ENV), rep["report_sha256"])
        rep["signed"] = True
    except P.PromotionError:
        rep["signature"], rep["signed"] = "", False
    return rep


def verify(rep: Mapping[str, Any], key: Optional[bytes] = None, *, require_signature: bool = True) -> bool:
    if rep.get("schema") != SCHEMA or rep.get("report_sha256") != sha256_json(_body(rep)):
        return False
    if not require_signature:
        return True
    try:
        k = P._key(key, P.SIGNING_ENV)
    except P.PromotionError:
        return False
    import hmac
    return bool(rep.get("signature")) and hmac.compare_digest(rep["signature"], P._mac(k, rep["report_sha256"]))


def record_candidate(ledger: L.LineageLedger, rep: Mapping[str, Any], *, model: str, version: str,
                     manifest_sha256: str, data_sha256: str, config_sha256: str, parent_sha256: str = "",
                     actor: str = "quant-gate", key: Optional[bytes] = None) -> Dict[str, Any]:
    """Append a lineage ``candidate`` row bound to a verified, signed, PROMOTABLE gate report."""
    if not verify(rep, key):
        raise GateError("gate report failed hash/signature verification")
    if not rep.get("promotable"):
        raise GateError(f"gate failed {rep.get('failed')}: not recorded as a promotion candidate")
    return ledger.append("candidate", model, version, manifest_sha256=manifest_sha256, parent_sha256=parent_sha256,
                         data_sha256=data_sha256, config_sha256=config_sha256, evidence_sha256=rep["report_sha256"],
                         actor=actor)


# ---------------------------------------------------------------------------------------------- reported fixtures
def _rows_from_families(families: Mapping[str, Mapping[str, int]], arm: str) -> List[Dict[str, Any]]:
    """Minimal-discordance per-item reconstruction: min(before, after) items correct in both arms."""
    rows = []
    for f, d in families.items():
        n, kb, ka = int(d["n"]), int(d["before"]), int(d["after"])
        both = min(kb, ka)
        for i in range(n):
            if i < both:
                ok = True
            elif i < both + (kb - both) + (ka - both):
                j = i - both
                ok = (j < kb - both) if arm == "before" else (j >= kb - both)
            else:
                ok = False
            rows.append({"item": f"{f}/{i}", "family": f, "correct": ok, "error_class": "correct" if ok else "unclassified",
                         "score_source": "owner_reported", "loss": None})
    return rows


def reported_fixture(path: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """(base, candidate) gate inputs from an archived owner report (``runs/gpu_smoke/quant_*.json``). Numbers are the
    owner-reported ones; provenance is ``owner_reported`` (not executed here)."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    model = d.get("base_model") or d.get("model")
    arms = {}
    if "families" in d:                                                    # 8B pilot: per-family counts
        fams = d["families"]
        for arm in ("before", "after"):
            arms[arm] = _rows_from_families(fams, arm)
        loss_key = "mean_example_loss"
        paired = d.get("paired") or {}
        g = sum(1 for b, a in zip(arms["before"], arms["after"]) if a["correct"] and not b["correct"])
        l_ = sum(1 for b, a in zip(arms["before"], arms["after"]) if b["correct"] and not a["correct"])
        if paired and (g, l_) != (paired.get("improved"), paired.get("regressed")):
            raise ValueError(f"{path}: family counts inconsistent with reported paired outcomes")
    else:                                                                  # V5: totals + funding raw outputs
        fund = d.get("funding") or {}
        exp = fund.get("expected") or []
        loss_key = "loss"
        for arm in ("before", "after"):
            n, k = int(d[arm]["n"]), int(d[arm]["correct"])
            rows = []
            for i, (out, e) in enumerate(zip(fund.get(arm, []), exp)):
                v = fallback_numeric_verdict(out, e)
                rows.append({"item": f"funding/{i}", "family": "funding", "correct": v.correct, "error_class": v.error_class,
                             "score_source": "owner_reported", "loss": None, "raw_output": out[:200]})
            rest_ok = k - sum(r["correct"] for r in rows)
            for i in range(n - len(rows)):
                ok = i < rest_ok
                rows.append({"item": f"other/{i}", "family": "unreported_non_funding", "correct": ok,
                             "error_class": "correct" if ok else "unclassified", "score_source": "owner_reported",
                             "loss": None})
            arms[arm] = rows
    out = []
    for arm in ("before", "after"):
        rows = arms[arm]
        loss = d[arm].get(loss_key)
        rep = {"backend": {"kind": "owner-report", "id": f"{model}:{arm}", "model": model},
               "eval_set": {"set_id": None, "kind": "same_family_synthetic_holdout", "split": "holdout",
                            "dataset_sha256": (d.get("dataset") or {}).get("sha256") or (d.get("training") or {}).get("dataset_sha256")},
               "complete": True, "summary": {"loss": {"n": len(rows), "mean": loss}, "checker_errors": 0},
               "source": str(path)}
        out.append({"report": rep, "rows": rows, "provenance": "owner_reported"})
    return out[0], out[1]

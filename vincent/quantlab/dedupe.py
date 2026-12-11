"""Deduplication and contamination control for the quantlab corpus.

Dedupe (:func:`dedupe_splits`), applied across splits with evaluation splits taking priority (a duplicate is removed
from the lower-priority split):
  exact        normalized prompt hash (``corpus.guard.prompt_hash``: lower-cased word/punctuation tokens)
  numeric      the sorted multiset of numeric literals in the prompt (>= 3 numbers): the same instance re-worded
  params       (family, sorted generating parameters) -- the same key as the contamination ``param_tuple`` check:
               the same instance under another template or another derived-item kind

Contamination (:func:`frozen_contamination`) runs the existing :func:`vincent.quant.evaluation.contamination.check`
(exact / ngram8 / numeric_tuple / param_tuple / holdout / canary) of the frozen quant test and validation sets
against every output file: the training file must pass the full check; the validation / test_ood files must show
no overlap (holdout-axis reasons do not apply to them, see :func:`eval_side_clean`). The frozen sets are only read (``load_eval_set`` verifies their digests). The internal
OOD check (:func:`internal_leakage`) applies the same checker with ``test_ood`` and ``validation`` as the eval side
and ``train`` as the training side. :func:`require_clean` raises if any report fails; the build calls it before
moving files into place, so a contaminated corpus is never written.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from ..datafactory.corpus.guard import prompt_hash
from ..quant.evaluation.contamination import ContaminationRefused, Thresholds, check
from ..quant.evaluation.datasets import EvalSet, HoldoutSpec, compute_set_id, load_eval_set
from ..quant.evaluation.protocol import EvalItem, numbers, sha256_json

ROOT = Path(__file__).resolve().parents[2]
FROZEN = {"frozen_test_v1": ROOT / "data" / "quant" / "eval" / "frozen_test_v1",
          "frozen_validation_v1": ROOT / "data" / "quant" / "eval" / "frozen_validation_v1"}
MIN_NUMERIC = 3


def user_prompt(row: Dict[str, Any]) -> str:
    return next(m["content"] for m in row["messages"] if m["role"] == "user")


def keys(row: Dict[str, Any]) -> Dict[str, Optional[str]]:
    p = user_prompt(row)
    ns = numbers(p)
    m = row["meta"]
    return {"exact": prompt_hash(p),
            "numeric": sha256_json(sorted(ns)) if len(ns) >= MIN_NUMERIC else None,
            "params": sha256_json([m.get("family"), sorted((str(k), json.dumps(v, sort_keys=True))
                                                         for k, v in (m.get("params") or {}).items())])}


def dedupe_splits(splits: Dict[str, List[Dict[str, Any]]],
                  priority: Sequence[str] = ("test_ood", "validation", "train")) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    seen: Dict[str, Dict[str, str]] = {"exact": {}, "numeric": {}, "params": {}}
    out: Dict[str, List[Dict[str, Any]]] = {}
    dropped: Dict[str, Counter] = {s: Counter() for s in splits}
    for s in priority:
        kept = []
        for row in splits.get(s, []):
            k = keys(row)
            hit = next((name for name in ("exact", "numeric", "params") if k[name] and k[name] in seen[name]), None)
            if hit:
                where = "within" if seen[hit][k[hit]] == s else "cross"
                dropped[s][f"{hit}_{where}"] += 1
                continue
            for name, val in k.items():
                if val:
                    seen[name][val] = s
            kept.append(row)
        out[s] = kept
    stats = {"dropped": {s: dict(sorted(c.items())) for s, c in dropped.items()},
             "kept": {s: len(v) for s, v in out.items()},
             "input": {s: len(v) for s, v in splits.items()}, "min_numeric_literals": MIN_NUMERIC,
             "rules": ["exact normalized prompt hash", "sorted numeric-literal multiset", "(family, params)"]}
    return out, stats


def frozen_contamination(paths: Iterable[Path], frozen: Optional[Dict[str, Path]] = None) -> Dict[str, Dict[str, Any]]:
    paths = [Path(p) for p in paths]
    reps = {}
    for name, d in (frozen or FROZEN).items():
        es = load_eval_set(d)
        reps[name] = check(es, paths)
    return reps


def eval_set_from_rows(rows: Sequence[Dict[str, Any]], split: str) -> EvalSet:
    """An in-memory ``EvalSet`` over built rows (for the internal OOD leakage check; never written)."""
    from .verifier import item_from_row
    records = []
    for r in rows:
        it = EvalItem.from_item(item_from_row(r))
        records.append({"item": it.to_json(), "sha256": it.content_sha256(), "axes": []})
    hashes = [r["sha256"] for r in records]
    man = {"set_id": compute_set_id(split, hashes), "holdout_spec": HoldoutSpec().to_json(), "split": split}
    return EvalSet(man, records)


def internal_leakage(eval_rows: Dict[str, Sequence[Dict[str, Any]]], train_path: Path) -> Dict[str, Dict[str, Any]]:
    th = Thresholds(ngram_containment=0.8, max_flagged_fraction=0.0)
    return {s: check(eval_set_from_rows(rows, s), [train_path], th) for s, rows in eval_rows.items() if rows}


def summarize(rep: Dict[str, Any]) -> Dict[str, Any]:
    return {k: rep.get(k) for k in ("eval_set_id", "n_items", "counts", "flagged_fraction", "max_containment",
                                    "holdout_violations", "canary_in_training", "passed", "reasons", "report_sha256")}


def eval_side_clean(rep: Dict[str, Any]) -> Dict[str, Any]:
    """For our own evaluation files (validation / test_ood) checked against the frozen sets: the frozen-set holdout
    axis does not apply (these rows are never trained on, and ``holdout_variant`` there marks OUR held-out
    sub-families), so only overlap signals count: exact / ngram8 / numeric_tuple / param_tuple hits and the canary."""
    reasons = [r for r in rep.get("reasons", []) if "holdout axis" not in r]
    out = dict(rep)
    out["passed"] = not reasons
    out["reasons"] = reasons
    out["note"] = "eval-side check: holdout-axis reasons ignored (rows are not training data)"
    return out


def require_clean(reports: Dict[str, Dict[str, Any]]) -> None:
    bad = {k: r.get("reasons") for k, r in reports.items() if not r.get("passed")}
    if bad:
        raise ContaminationRefused(f"contamination check failed, refusing to write: {bad}")


__all__ = ["FROZEN", "ContaminationRefused", "dedupe_splits", "eval_side_clean", "eval_set_from_rows", "frozen_contamination",
           "internal_leakage", "keys", "require_clean", "summarize"]

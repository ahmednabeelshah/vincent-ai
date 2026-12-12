"""Contamination checks of an eval set against training JSONL files; scoring is refused when contaminated.

Per eval item (any hit flags the item):
  exact          normalized prompt hash (``corpus.guard.prompt_hash``) equals a training prompt's hash
  ngram8         >= ``ngram_containment`` of the item's word 8-grams (prompt + answer + reference working) occur in ONE training
                 row, after discarding boilerplate 8-grams: those shared by >= 2 eval items (same rule as
                 ``corpus.guard`` / ``evalsuite.contamination``) or occurring in >= ``train_boilerplate_df`` training
                 rows (template wording repeated across many training instances). What remains is instance content
                 (numbers, entities), so a high containment means the same instance was trained on. Default 0.8, not the
                 generic 0.5: short templated quant prompts sharing ONE parameter value with a different training
                 instance already reach ~0.5; reworded copies are caught by ``numeric_tuple`` instead.
  numeric_tuple  the sorted multiset of numeric literals in the prompt (>= ``min_numbers`` of them) equals that of a
                 training prompt: the same instance re-worded with another template.
  param_tuple    (family, sorted meta.params) equals a training row's (family, meta.params).
Per training row:
  holdout        a row whose family/meta lies on a holdout axis of the eval set's ``HoldoutSpec``
  canary         the evalsuite canary GUID (eval artifacts ingested into training)

``passed`` requires: no exact hit, flagged fraction <= ``max_flagged_fraction``, no holdout violation, no canary, and
at least one training file checked (``require_training``). The report is bound to the eval ``set_id`` and to the
sha256 of each training file.
"""
from __future__ import annotations

import hashlib
import gzip
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from ...datafactory.corpus.guard import grams, prompt_hash
from ...evalsuite.contamination import scan_canary
from .datasets import EvalSet, HoldoutSpec
from .protocol import numbers, sha256_json

SCHEMA = "vincent.quant.contamination/v1"
TEXT_FIELDS = ("prompt", "question", "input", "response", "reference", "answer", "completion", "output", "text")


class ContaminationRefused(PermissionError):
    pass


@dataclass
class Thresholds:
    ngram_containment: float = 0.8
    max_flagged_fraction: float = 0.0
    min_numbers: int = 2
    train_boilerplate_df: int = 5
    require_training: bool = True

    def to_json(self) -> Dict[str, Any]:
        return asdict(self)


def _row_texts(row: Dict[str, Any]) -> Tuple[str, str]:
    """(prompt text, full text incl. assistant/answer fields) of one training row."""
    prompt_parts, full = [], []
    for f in TEXT_FIELDS:
        if isinstance(row.get(f), (str, int, float)):
            full.append(str(row[f]))
            if f in ("prompt", "question", "input"):
                prompt_parts.append(str(row[f]))
    for m in row.get("messages") or []:
        if isinstance(m, dict) and isinstance(m.get("content"), str):
            full.append(m["content"])
            if m.get("role") == "user":
                prompt_parts.append(m["content"])
    return "\n".join(prompt_parts), "\n".join(full)


def _numeric_key(text: str, min_numbers: int) -> Optional[Tuple[str, ...]]:
    ns = numbers(text)
    return tuple(sorted(ns)) if len(ns) >= min_numbers else None


def _param_key(family: Any, meta: Any) -> Optional[str]:
    params = (meta or {}).get("params") if isinstance(meta, dict) else None
    if not family or not isinstance(params, dict) or not params:
        return None
    return sha256_json([str(family), sorted((str(k), str(v)) for k, v in params.items())])


def _iter_rows(paths: Sequence[Path]) -> Iterator[Tuple[int, Dict[str, Any]]]:
    for i, p in enumerate(paths):
        with (gzip.open if p.suffix == ".gz" else open)(p, "rt", encoding="utf-8", errors="strict") as f:
            for line in f:
                if line.strip():
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(row, dict):
                        yield i, row


def _file_sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(eval_set: EvalSet, training: Iterable[Path], thresholds: Optional[Thresholds] = None,
          spec: Optional[HoldoutSpec] = None) -> Dict[str, Any]:
    th = thresholds or Thresholds()
    spec = spec or HoldoutSpec.from_json(eval_set.manifest.get("holdout_spec"))
    paths = [Path(p) for p in training]
    files = [{"path": str(p), "sha256": _file_sha(p), "rows": 0} for p in paths]
    items = eval_set.items()
    item_grams = [grams(it.prompt + "\n" + str(it.answer) + ("\n" + it.reference if it.reference else ""))
                  for it in items]
    df: Counter = Counter()
    for g in item_grams:
        df.update(g)
    own = [{x for x in g if df[x] < 2} for g in item_grams]
    wanted = set().union(*own) if own else set()
    eval_prompts = {prompt_hash(it.prompt): it.id for it in items}
    eval_num = {}
    for it in items:
        k = _numeric_key(it.prompt, th.min_numbers)
        if k:
            eval_num.setdefault(k, []).append(it.id)
    eval_par = {}
    for it in items:
        k = _param_key(it.family, it.meta)
        if k:
            eval_par.setdefault(k, []).append(it.id)

    hit_df: Counter = Counter()
    row_hits: List[frozenset] = []
    flags: Dict[str, set] = {it.id: set() for it in items}
    holdout_rows: List[Dict[str, Any]] = []
    for fi, row in _iter_rows(paths):
        files[fi]["rows"] += 1
        ptxt, full = _row_texts(row)
        if ptxt and prompt_hash(ptxt) in eval_prompts:
            flags[eval_prompts[prompt_hash(ptxt)]].add("exact")
        if wanted:
            h = grams(full) & wanted
            if h:
                hit_df.update(h)
                row_hits.append(frozenset(h))
        k = _numeric_key(ptxt, th.min_numbers) if ptxt else None
        for iid in eval_num.get(k, []) if k else []:
            flags[iid].add("numeric_tuple")
        meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
        fam = row.get("family") or meta.get("family")
        pk = _param_key(fam, meta)
        for iid in eval_par.get(pk, []) if pk else []:
            flags[iid].add("param_tuple")
        if fam:
            axes = spec.axes_of(str(fam), meta)
            if axes and len(holdout_rows) < 1000:
                holdout_rows.append({"file": files[fi]["path"], "family": fam, "axes": axes})
    # containment of an item in its best-matching training row (not in the union of all rows: values shared one at
    # a time with many different instances are not the instance)
    keep = [{x for x in g if hit_df[x] < th.train_boilerplate_df} for g in own]
    inv: Dict[str, List[int]] = {}
    for j, g in enumerate(keep):
        for x in g:
            inv.setdefault(x, []).append(j)
    best = [0] * len(items)
    for h in row_hits:
        cnt: Counter = Counter()
        for x in h:
            for j in inv.get(x, ()):
                cnt[j] += 1
        for j, k in cnt.items():
            best[j] = max(best[j], k)
    containment = {}
    for j, it in enumerate(items):
        c = best[j] / len(keep[j]) if keep[j] else 0.0
        containment[it.id] = round(c, 4)
        if c >= th.ngram_containment:
            flags[it.id].add("ngram8")
    canary = scan_canary(paths)
    counts = Counter(f for fs in flags.values() for f in fs)
    flagged = [{"item": iid, "checks": sorted(fs), "containment": containment[iid]} for iid, fs in flags.items() if fs]
    frac = len(flagged) / len(items) if items else 0.0
    reasons = []
    if counts["exact"]:
        reasons.append(f"{counts['exact']} eval prompts appear verbatim in training")
    if frac > th.max_flagged_fraction:
        reasons.append(f"flagged fraction {frac:.4f} > {th.max_flagged_fraction}")
    if holdout_rows:
        reasons.append(f"{len(holdout_rows)} training rows lie on a holdout axis")
    if canary:
        reasons.append(f"eval canary found in training files {canary}")
    if th.require_training and not paths:
        reasons.append("no training data checked")
    rep = {"schema": SCHEMA, "eval_set_id": eval_set.set_id, "training": files,
           "training_digest": sha256_json(sorted(f["sha256"] for f in files)), "thresholds": th.to_json(),
           "n_items": len(items), "counts": {k: counts[k] for k in ("exact", "ngram8", "numeric_tuple", "param_tuple")},
           "flagged_fraction": round(frac, 6), "flagged_items": flagged[:200],
           "max_containment": max(containment.values(), default=0.0), "holdout_violations": len(holdout_rows),
           "holdout_examples": holdout_rows[:20], "canary_in_training": canary,
           "passed": not reasons, "reasons": reasons}
    rep["report_sha256"] = sha256_json({k: v for k, v in rep.items() if k != "report_sha256"})
    return rep


def verify_report(rep: Dict[str, Any]) -> bool:
    return rep.get("report_sha256") == sha256_json({k: v for k, v in rep.items() if k != "report_sha256"})


def require_clean(rep: Optional[Dict[str, Any]], eval_set_id: str) -> None:
    """Refuse to score: missing, tampered, mismatched or failing contamination report."""
    if not rep:
        raise ContaminationRefused("no contamination report: scoring refused")
    if not verify_report(rep):
        raise ContaminationRefused("contamination report digest mismatch (edited?)")
    if rep.get("eval_set_id") != eval_set_id:
        raise ContaminationRefused("contamination report belongs to a different eval set")
    if not rep.get("passed"):
        raise ContaminationRefused("eval set contaminated, scoring refused: " + "; ".join(rep.get("reasons", [])))

"""Difficulty-balanced curriculum schedules over a corpus train split (ids only; rows come from ``train.jsonl``).

* ``easy_to_hard``  -- one stage, ordered by (bucket, family-normalized cost, id);
* ``balanced``      -- one stage, round-robin over domains, each domain easy -> hard (every prefix is domain-balanced);
* ``staged``        -- three disjoint stages matching ``training.staged_qlora`` (sft -> rft -> grpo):
                       sft = buckets 1-2 + half of bucket 3, rft = other half of 3 + half of 4, grpo = other half of 4 + 5
                       (hash split, deterministic); inside each stage a domain round-robin ordered easy -> hard, so every
                       stage is a balanced mix of domains at increasing difficulty.

:func:`load_schedule` returns the ``(row, difficulty)`` pairs ``training.curriculum.curriculum_batch_fn`` expects.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


def _hb(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16) % 2


def _norm_cost(rows: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    hi: Dict[str, float] = defaultdict(float)
    for r in rows:
        hi[r["family"]] = max(hi[r["family"]], float(r["difficulty"]["cost"]))
    return {r["id"]: min(0.999, float(r["difficulty"]["cost"]) / (hi[r["family"]] or 1.0)) for r in rows}


def easy_to_hard(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    nc = _norm_cost(rows)
    return sorted(rows, key=lambda r: (r["difficulty"]["bucket"], nc[r["id"]], r["id"]))


def round_robin(rows: Sequence[Dict[str, Any]], key="domain") -> List[Dict[str, Any]]:
    pools: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in easy_to_hard(rows):
        pools[r[key]].append(r)
    names = sorted(pools)
    pos = {n: 0 for n in names}
    out: List[Dict[str, Any]] = []
    # proportional interleave: always emit from the domain that is furthest behind its share
    total = {n: len(pools[n]) for n in names}
    while len(out) < len(rows):
        n = min((n for n in names if pos[n] < total[n]), key=lambda n: (pos[n] / total[n], n))
        out.append(pools[n][pos[n]])
        pos[n] += 1
    return out


def stage_of(r: Dict[str, Any]) -> str:
    b = r["difficulty"]["bucket"]
    if b <= 2:
        return "sft"
    if b == 3:
        return "sft" if _hb(r["id"]) == 0 else "rft"
    if b == 4:
        return "rft" if _hb(r["id"]) == 0 else "grpo"
    return "grpo"


def schedules(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    staged: Dict[str, List[Dict[str, Any]]] = {"sft": [], "rft": [], "grpo": []}
    for r in rows:
        staged[stage_of(r)].append(r)
    return {"easy_to_hard": {"all": easy_to_hard(rows)}, "balanced": {"all": round_robin(rows)},
            "staged": {k: round_robin(v) for k, v in staged.items()}}


def _stats(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {"items": len(rows), "by_domain": dict(sorted(Counter(r["domain"] for r in rows).items())),
            "by_bucket": dict(sorted(Counter(r["difficulty"]["bucket"] for r in rows).items()))}


def write_schedules(rows: Sequence[Dict[str, Any]], out: Path) -> Dict[str, Any]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, stages in schedules(rows).items():
        doc = {"schedule": name, "stages": {s: [r["id"] for r in rs] for s, rs in stages.items()},
               "stats": {s: _stats(rs) for s, rs in stages.items()}}
        p = out / f"{name}.json"
        p.write_text(json.dumps(doc, sort_keys=True) + "\n", encoding="utf-8")
        summary[name] = {"file": f"curricula/{p.name}", "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                         "stats": doc["stats"]}
    return summary


def load_schedule(corpus: Path, name: str, stage: str = "all") -> List[Tuple[Dict[str, Any], float]]:
    corpus = Path(corpus)
    rows = {}
    for line in (corpus / "train.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["id"]] = r
    doc = json.loads((corpus / "curricula" / f"{name}.json").read_text(encoding="utf-8"))
    sel = [rows[i] for i in doc["stages"][stage]]
    nc = _norm_cost(sel)
    return [({"prompt": r["prompt"], "response": r["reference"], "id": r["id"], "domain": r["domain"]},
             r["difficulty"]["bucket"] + nc[r["id"]]) for r in sel]

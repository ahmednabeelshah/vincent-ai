"""Streaming, cached, resumable dataset pipeline.

Stages (each record flows through all; first failing stage rejects it with a reason):
  1 schema  -> 2 decontaminate (n-gram vs eval) -> 3 exact+near dedupe -> 4 verify (objective verifier)
  -> 5 difficulty bin -> 6 quality score >= min_quality -> accepted shard (JSONL)
Resumability: a checkpoint file stores `n_consumed` input records + dedupe state; verification results are
cached on disk by content hash (so re-verifying code is free). Interrupt anywhere and re-run: output is identical.
Streaming: inputs are iterators; memory is O(#kept signatures).
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Optional

from ..verifiers import verify
from .decontam import Decontaminator
from .dedupe import Deduper
from .scoring import DifficultyModel, difficulty_bin, quality_score


class VerifyCache:
    def __init__(self, path: Optional[Path]):
        self.path, self.d = path, {}
        if path and Path(path).exists():
            for line in Path(path).read_text().splitlines():
                if line.strip():
                    k, v = json.loads(line)
                    self.d[k] = v

    def get_or_run(self, key: str, fn):
        if key in self.d:
            return self.d[key]
        v = fn()
        self.d[key] = v
        if self.path:
            with open(self.path, "a") as f:
                f.write(json.dumps([key, v]) + "\n")
        return v


def _spec(rec: Dict[str, Any]) -> Dict[str, Any]:
    return {k: rec[k] for k in ("gold", "tests", "constraints", "answerable", "context", "entry_point") if k in rec}


def process(records: Iterable[Dict[str, Any]], out_dir: Path, decon: Optional[Decontaminator] = None,
            min_quality: float = 0.8, checkpoint_every: int = 200, max_records: Optional[int] = None) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_path, out_path, dd_path = out_dir / "checkpoint.json", out_dir / "accepted.jsonl", out_dir / "dedupe.json"
    stats: Counter = Counter()
    consumed = 0
    dd = Deduper()
    if ck_path.exists():
        ck = json.loads(ck_path.read_text())
        consumed, stats = ck["consumed"], Counter(ck["stats"])
        dd_file = out_dir / ck.get("dedupe_file", "dedupe.json")
        if dd_file.exists():
            dd.load(dd_file)
        # drop any partial tail written after the last checkpoint so replay is exact
        lines = out_path.read_text().splitlines() if out_path.exists() else []
        out_path.write_text("".join(l + "\n" for l in lines[:ck["accepted_lines"]]))
    cache = VerifyCache(out_dir / "verify_cache.jsonl")
    accepted_lines = len(out_path.read_text().splitlines()) if out_path.exists() else 0
    dm = DifficultyModel()

    def checkpoint():
        # crash-consistent (ws_security): dedupe state goes to a file versioned by `consumed`, then the checkpoint that
        # names it is replaced atomically (tmp + os.replace); a crash or ENOSPC at any point leaves the previous
        # (checkpoint, dedupe) pair intact and mutually consistent.
        dd_name = f"dedupe.{consumed}.json"
        dd.save(out_dir / dd_name)
        tmp = ck_path.with_name(".checkpoint.json.tmp")
        tmp.write_text(json.dumps({"consumed": consumed, "stats": dict(stats), "accepted_lines": accepted_lines, "dedupe_file": dd_name}))
        os.replace(tmp, ck_path)
        for old in out_dir.glob("dedupe*.json"):
            if old.name != dd_name:
                old.unlink(missing_ok=True)

    with open(out_path, "a", encoding="utf-8") as sink:
        for idx, rec in enumerate(records):
            if idx < consumed:
                continue
            if max_records is not None and idx >= max_records:
                break
            consumed = idx + 1
            stats["seen"] += 1
            reason = None
            if not rec.get("prompt") or not rec.get("response") or not rec.get("verifier"):
                reason = "schema"
            elif decon and decon.contaminated(rec["prompt"]):
                reason = "contaminated"
            elif dd.check_and_add(rec.get("id", str(idx)), rec["prompt"] + "\n" + rec["response"]):
                reason = "duplicate"
            else:
                key = hashlib.sha1(json.dumps([rec["verifier"], rec["response"], _spec(rec)], sort_keys=True).encode()).hexdigest()
                ok = cache.get_or_run(key, lambda: verify(rec["verifier"], rec["response"], _spec(rec)).ok)
                if not ok:
                    reason = "unverified"
                else:
                    q = quality_score(rec["prompt"], rec["response"], True)
                    if q < min_quality:
                        reason = "low_quality"
            if reason:
                stats["rej_" + reason] += 1
            else:
                rec = dict(rec, difficulty_bin=difficulty_bin(dm.predict(rec["prompt"])), quality=q)
                sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
                accepted_lines += 1
                stats["accepted"] += 1
            if consumed % checkpoint_every == 0:
                sink.flush()
                checkpoint()
        sink.flush()
        checkpoint()
    return dict(stats) | {"consumed": consumed}


def to_sharegpt(rec: Dict[str, Any], system: str = "") -> Dict[str, Any]:
    conv = ([{"from": "system", "value": system}] if system else []) + [{"from": "human", "value": rec["prompt"]}, {"from": "gpt", "value": rec["response"]}]
    return {"conversations": conv, "metadata": {k: rec.get(k) for k in ("id", "domain", "lang", "difficulty_bin", "quality")}}

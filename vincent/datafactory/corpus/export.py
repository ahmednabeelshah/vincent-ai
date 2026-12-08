"""Curriculum export: difficulty-ordered chat JSONL for ``vincent/training`` (SFT / staged QLoRA).

    python -m vincent.datafactory.corpus.export --corpus data/corpus/v1 --out runs/corpus_v1/train_chat.jsonl

Each row has ``messages`` (user / assistant chat turns), the ``prompt`` / ``response`` pair that
``training.jobs.run_sft`` and ``scripts/databricks_bench.py`` read, and ``difficulty`` (bucket 1..5) + ``cost``.
Rows are ordered easy-first by (bucket, cost, id); :func:`curriculum_items` gives the ``(row, difficulty)`` pairs
``training.curriculum.curriculum_batch_fn`` expects, :func:`domain_pools` the pools for ``mix_sample``.

Refusals: the train file must match its manifest hash, and the eval guard (:mod:`.guard`) must find no train row
matching the eval split -- otherwise nothing is written. Only ``train.jsonl`` is ever exported.

Length check (tokenizer-agnostic): ``est_tokens = ceil(max(chars / 4, words * 4 / 3))`` is a typical-BPE estimate;
``max_tokens_bound = utf-8 bytes`` is a hard upper bound for any byte-level BPE tokenizer (each token covers >= 1
byte), plus ``CHAT_OVERHEAD`` tokens for the chat template. Rows whose estimate exceeds ``--max-tokens`` are refused;
rows whose hard bound exceeds it are counted in the report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from .guard import EVAL_DIRS, EvalGuard, MultiGuard

CHAT_OVERHEAD = 16


def estimate_tokens(text: str) -> Tuple[int, int]:
    est = math.ceil(max(len(text) / 4, len(text.split()) * 4 / 3)) + CHAT_OVERHEAD
    return est, len(text.encode("utf-8")) + CHAT_OVERHEAD


def load_train(corpus: Path) -> List[Dict[str, Any]]:
    corpus = Path(corpus)
    manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    path = corpus / "train.jsonl"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["files"]["train.jsonl"]["sha256"]:
        raise ValueError("train.jsonl does not match its manifest hash")
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def to_chat(item: Dict[str, Any]) -> Dict[str, Any]:
    est, bound = estimate_tokens(item["prompt"] + "\n" + item["reference"])
    return {"id": item["id"], "domain": item["domain"], "family": item["family"], "variant": item["variant"],
            "difficulty": item["difficulty"]["bucket"], "cost": item["difficulty"]["cost"],
            "messages": [{"role": "user", "content": item["prompt"]}, {"role": "assistant", "content": item["reference"]}],
            "prompt": item["prompt"], "response": item["reference"], "source": "synthetic:vincent-generators",
            "est_tokens": est, "max_tokens_bound": bound}


def curriculum_order(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(rows, key=lambda r: (r["difficulty"], float(r["cost"]), r["id"]))


def curriculum_items(rows: Sequence[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], float]]:
    """(row, difficulty) for ``curriculum_batch_fn``; ties inside a bucket broken by normalized raw cost."""
    by = defaultdict(list)
    for r in rows:
        by[r["family"]].append(float(r["cost"]))
    hi = {f: max(v) or 1.0 for f, v in by.items()}
    return [(r, r["difficulty"] + min(0.999, float(r["cost"]) / hi[r["family"]])) for r in rows]


def domain_pools(rows: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    pools: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        pools[r["domain"]].append(r)
    return dict(pools)


def export(corpus: Path, out: Path, *, max_tokens: int = 4096, guard_dirs=None) -> Dict[str, Any]:
    """``guard_dirs``: other eval splits to guard against; default = every committed split (v1, v2) when ``corpus``
    is itself a committed corpus under ``data/corpus`` (a scratch build in another directory only guards its own)."""
    items = load_train(corpus)
    if guard_dirs is None:
        committed = EVAL_DIRS[0].parent.resolve()
        guard_dirs = EVAL_DIRS if committed in Path(corpus).resolve().parents else ()
    dirs = [Path(d) for d in guard_dirs if (Path(d) / "manifest.json").exists() and Path(d).resolve() != Path(corpus).resolve()]
    MultiGuard([EvalGuard.load(corpus)] + [EvalGuard.load(d) for d in dirs]).assert_trainable(items)   # every eval split
    rows = curriculum_order([to_chat(it) for it in items])
    too_long = [r["id"] for r in rows if r["est_tokens"] > max_tokens]
    if too_long:
        raise ValueError(f"{len(too_long)} rows exceed max_tokens={max_tokens} (estimate), e.g. {too_long[:3]}")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    est = sorted(r["est_tokens"] for r in rows)
    return {"out": str(out), "rows": len(rows), "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
            "order": "easy-first by (difficulty bucket, cost, id)",
            "difficulty": dict(sorted(Counter(r["difficulty"] for r in rows).items())),
            "tokens": {"est_total": sum(est), "est_p50": est[len(est) // 2], "est_max": est[-1],
                       "bound_max": max(r["max_tokens_bound"] for r in rows),
                       "bound_over_max_tokens": sum(r["max_tokens_bound"] > max_tokens for r in rows),
                       "max_tokens": max_tokens}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default="data/corpus/v1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=4096)
    a = ap.parse_args(argv)
    print(json.dumps(export(Path(a.corpus), Path(a.out), max_tokens=a.max_tokens), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

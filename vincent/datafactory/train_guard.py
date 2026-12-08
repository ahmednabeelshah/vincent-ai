"""Training-data guards for the coding SFT preparation path (dry-run tooling only).

Reuses ``dedupe`` (exact + MinHash-LSH near duplicates) and ``decontam`` (8-gram overlap):

* deterministic split by prompt hash (``split_of``);
* exact and near-duplicate dedup within a split;
* train/holdout leakage: exact or near-duplicate prompts across splits;
* decontamination of every row against the adversarial coding suite and the public
  benchmark fixtures shipped under ``vincent/benchmarks/fixtures``;
* row-level licence provenance via ``licensing.check_dataset``;
* a dataset card / manifest with file hashes, counts, sources and the contamination result.

Any contamination makes the dataset not ready for training (callers refuse).
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Iterable

from .. import licensing
from .decontam import Decontaminator
from .dedupe import Deduper, exact_key

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "vincent" / "benchmarks" / "fixtures"
SPLIT_RULE = "holdout iff int(sha256(prompt)[:8], 16) % 5 == 0, else train"
DEFAULT_SOURCE = "unspecified"
NGRAM = 8
NEAR_THRESHOLD = 0.8
MIN_REFERENCE_WORDS = NGRAM


def split_of(prompt: str) -> str:
    return "holdout" if int(hashlib.sha256(prompt.encode()).hexdigest()[:8], 16) % 5 == 0 else "train"


def _strings(value) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def fixture_texts(directory: Path = FIXTURES) -> list[tuple[str, str]]:
    """(id, text) for every long-enough string in the public benchmark fixtures."""
    out = []
    for path in sorted(Path(directory).rglob("*")):
        if not path.is_file():
            continue
        label = f"fixture:{path.relative_to(directory)}"
        raw = path.read_text(encoding="utf-8", errors="replace")
        if path.suffix == ".jsonl":
            values = [json.loads(line) for line in raw.splitlines() if line.strip()]
        elif path.suffix == ".json":
            values = [json.loads(raw)]
        elif path.suffix == ".csv":
            values = list(csv.reader(raw.splitlines()))
        else:
            values = [raw]
        out += [(label, s) for s in _strings(values) if len(s.split()) >= MIN_REFERENCE_WORDS]
    return out


def reasoning_texts() -> list[tuple[str, str]]:
    """(id, text) of the reasoning benchmark: questions, answers, references, cheats, cases."""
    from ..benchmarks.reasoning_bench import load_suite as load_reasoning
    out = []
    for task in load_reasoning().tasks:
        tid = f"reasoning:{task['id']}"
        out += [(tid, s) for s in _strings(task) if len(s.split()) >= MIN_REFERENCE_WORDS]
    return out


def reference_texts(*, adversarial: bool = True, public: bool = True,
                    reasoning: bool = False) -> list[tuple[str, str]]:
    texts = []
    if reasoning:
        texts += reasoning_texts()
    if adversarial:
        from ..benchmarks.adversarial_code import load_suite, suite_texts
        texts += [(i, t) for i, t in suite_texts(load_suite()) if len(t.split()) >= MIN_REFERENCE_WORDS]
    if public:
        texts += fixture_texts()
    return texts


def corpus_eval_violations(rows: list[dict], guard=None) -> dict:
    """Rows that match the immutable corpus eval split (``data/corpus/v1/eval.jsonl``): exact prompt hash or
    >= 50% 8-gram containment of an eval item (see ``corpus/guard.py``). Training on any of them is refused."""
    from .corpus.guard import default_guard
    guard = default_guard() if guard is None else guard
    if guard is None:
        return {"checked": False, "violations": [], "reason": "no corpus eval split present"}
    rows = [{"prompt": r["prompt"], "response": r.get("response", "")} for r in rows]
    bad = guard.violations(rows)
    return {"checked": True, "eval_items": guard.n_eval, "violations": bad[:50], "count": len(bad)}


def references_digest(references: list[tuple[str, str]]) -> str:
    return hashlib.sha256(json.dumps(sorted(references)).encode()).hexdigest()


def row_text(row: dict) -> str:
    return row["prompt"] + "\n" + row["response"]


def dedup_rows(rows: list[dict], threshold: float = 0.9) -> tuple[list[dict], int]:
    """Drop exact and near-duplicate (prompt+response) rows within one split, keeping the first."""
    deduper, kept = Deduper(threshold=threshold), []
    for index, row in enumerate(rows):
        if deduper.check_and_add(str(index), row_text(row)) is None:
            kept.append(row)
    return kept, len(rows) - len(kept)


def contamination(train: list[dict], holdout: list[dict], references: list[tuple[str, str]], *,
                  threshold: float = NEAR_THRESHOLD, n: int = NGRAM) -> dict:
    """Train/holdout prompt leakage (exact + MinHash) and n-gram overlap with benchmarks."""
    held = {exact_key(r["prompt"]): i for i, r in enumerate(holdout)}
    exact = [{"train": i, "holdout": held[exact_key(r["prompt"])]}
             for i, r in enumerate(train) if exact_key(r["prompt"]) in held]
    deduper = Deduper(threshold=threshold)
    for i, row in enumerate(holdout):
        deduper.check_and_add(f"h{i}", row["prompt"])
    near = []
    for i, row in enumerate(train):
        match = deduper.check_and_add(f"t{i}", row["prompt"])
        if match is not None and match.startswith("h"):
            near.append({"train": i, "holdout": int(match[1:])})
    index = Decontaminator(n=n)
    index.add_eval_texts(references)
    benchmark = []
    for split, rows in (("train", train), ("holdout", holdout)):
        for i, row in enumerate(rows):
            hit = index.contaminated(row_text(row))
            if hit:
                benchmark.append({"split": split, "row": i, "matches": hit})
    exact_pairs = {(e["train"], e["holdout"]) for e in exact}
    near = [m for m in near if (m["train"], m["holdout"]) not in exact_pairs]
    return {"clean": not (exact or near or benchmark), "train_holdout_exact": exact[:50],
            "train_holdout_near": near[:50], "benchmark_overlap": benchmark[:50],
            "counts": {"train_holdout_exact": len(exact), "train_holdout_near": len(near),
                       "benchmark_overlap": len(benchmark)},
            "method": {"ngram": n, "near_duplicate": f"MinHash-LSH Jaccard >= {threshold} on prompts",
                       "references": len(references), "references_sha256": references_digest(references)}}


class ContaminationError(RuntimeError):
    pass


def guard_training_rows(train: list[dict], *, holdout: list[dict] | None = None,
                        references: list[tuple[str, str]] | None = None, reasoning: bool = True) -> dict:
    """Fail closed on the TRAINING data path: raise ContaminationError if any training row (prompt + response) matches a
    holdout prompt (exact / near duplicate) or shares an n-gram with an evaluation reference text. Rows need
    'prompt' and 'response' (a missing response is treated as ''). Returns the contamination report when clean."""
    rows = [{"prompt": str(r["prompt"]), "response": str(r.get("response") or "")} for r in train]
    held = [{"prompt": str(r["prompt"]), "response": str(r.get("response") or "")} for r in (holdout or [])]
    refs = references if references is not None else reference_texts(reasoning=reasoning)
    rep = contamination(rows, held, refs)
    bad = rep["counts"]["train_holdout_exact"] + rep["counts"]["train_holdout_near"] + \
        sum(1 for b in rep["benchmark_overlap"] if b["split"] == "train")
    if bad:
        first = (rep["train_holdout_exact"] + rep["train_holdout_near"] +
                 [b for b in rep["benchmark_overlap"] if b["split"] == "train"])[:3]
        raise ContaminationError(f"{bad} training row(s) match evaluation data; refusing to train: {first}")
    return rep


def provenance(rows: Iterable[dict], *, strict: bool, registry: dict | None = None) -> dict:
    counts: dict[str, int] = {}
    for row in rows:
        source = row.get("source", DEFAULT_SOURCE)
        counts[source] = counts.get(source, 0) + 1
    decisions = {s: licensing.check_dataset(s, registry=registry, strict=strict) for s in sorted(counts)}
    return {"sources": {s: {"rows": counts[s], "allowed": d.allowed, "reason": d.reason}
                        for s, d in decisions.items()},
            "blocked": [f"dataset {s}: {d.reason}" for s, d in decisions.items() if not d.allowed]}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_card(directory: Path, *, report: dict, contamination_result: dict, provenance_result: dict) -> dict:
    """Manifest of the prepared directory. Hashes cover every JSONL file it lists."""
    files = {p.name: {"sha256": sha256_file(p), "bytes": p.stat().st_size}
             for p in sorted(Path(directory).glob("*.jsonl"))}
    return {"kind": "vincent-coding-sft-dataset", "card_version": 1, "files": files,
            "split_rule": SPLIT_RULE, "rows": report.get("rows"), "statuses": report.get("statuses"),
            "provenance": provenance_result, "contamination": contamination_result,
            "intended_use": "execution-verified SFT candidates; holdout.jsonl is evaluation-only",
            "dry_run_only": True}

"""Independent re-audit of the validated quant training data against the frozen evaluation sets (read-only).

Re-derives, from the files themselves and without the corpus builder's code, the claims the corpus quality report
makes, so a builder bug cannot certify its own output:

* frozen-set integrity: items.jsonl sha256 equals the manifest's items_sha256 (and the files are read-only);
* exact duplicates inside each split (same prompt and answer) and CONTRADICTIONS (same prompt, different answer);
* cross-split overlap of normalised prompts: train/validation vs frozen test/validation, real_v2 test;
* near-duplicates: 8-gram (word) Jaccard >= threshold between training prompts and frozen-test prompts
  (MinHash-free exact check on a sample bounded by `near_sample`);
* answer leakage: the gold answer appearing verbatim in the user prompt (label answers such as PASS/FAIL, which
  the prompt must list as options, are excluded). Known benign case: risk.var_hist, where historical VaR is by
  definition one element of the listed sample (an order statistic), so the answer always appears in the prompt;
* label consistency: the assistant's final `ANSWER:` line equals the row's `answer` field;
* family balance per split.

Nothing here edits data. `python -m vincent.data_audit [--out report.json]`.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data/quant/corpus_v1"
FROZEN = {"frozen_test_v1": ROOT / "data/quant/eval/frozen_test_v1",
          "frozen_validation_v1": ROOT / "data/quant/eval/frozen_validation_v1"}
REAL_V2 = ROOT / "data/quant/real_v2"
_WS = re.compile(r"\s+")
_ANSWER = re.compile(r"^\s*ANSWER:\s*(.+?)\s*$", re.M)


def _open(p: Path):
    return gzip.open(p, "rt", encoding="utf-8") if p.suffix == ".gz" else open(p, encoding="utf-8")


def rows(p: Path) -> Iterator[Dict[str, Any]]:
    with _open(p) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def norm(text: str) -> str:
    return _WS.sub(" ", text.strip().lower())


def prompt_of(r: Dict[str, Any]) -> str:
    if "item" in r:                                   # frozen eval set record
        r = r["item"]
    if r.get("prompt"):
        return r["prompt"]
    return next((m["content"] for m in r.get("messages", []) if m.get("role") == "user"), "")


def answer_of(r: Dict[str, Any]) -> Optional[str]:
    if "item" in r:
        r = r["item"]
    return None if r.get("answer") is None else str(r["answer"])


def family_of(r: Dict[str, Any]) -> str:
    return str((r.get("item") or r).get("family", "?"))


def h(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def frozen_integrity(d: Path) -> Dict[str, Any]:
    man = json.loads((d / "manifest.json").read_text())
    raw = (d / "items.jsonl").read_bytes()
    return {"items_sha256_ok": hashlib.sha256(raw).hexdigest() == man.get("items_sha256"),
            "read_only": not os.access(d / "items.jsonl", os.W_OK) or os.geteuid() == 0 and
            not ((d / "items.jsonl").stat().st_mode & 0o222),
            "n_items": len(raw.splitlines()), "manifest_n_items": man.get("n_items")}


def split_stats(name: str, rs: Sequence[Dict[str, Any]],
                labels: Optional[Dict[str, Tuple[str, str]]] = None) -> Dict[str, Any]:
    by_prompt: Dict[str, Set[Optional[str]]] = collections.defaultdict(set)
    pairs = collections.Counter()
    leak, label_bad, label_checked = [], [], 0
    fam = collections.Counter()
    for r in rs:
        p, a = norm(prompt_of(r)), answer_of(r)
        kind = (r.get("item") or r).get("answer_kind")
        if a is None and labels is not None and r.get("id") in labels:
            a, kind = labels[r["id"]]
        by_prompt[h(p)].add(a)
        pairs[(h(p), a)] += 1
        fam[family_of(r)] += 1
        if a and kind != "label" and len(a) >= 4 and re.search(r"(?<![\w.])" + re.escape(a.lower()) + r"(?![\w])", p):
            leak.append((r.get("item") or r).get("id"))
        msgs = r.get("messages") or []
        if msgs and a is not None and msgs[-1].get("role") == "assistant":
            label_checked += 1
            got = _ANSWER.findall(msgs[-1]["content"])
            if not got or got[-1].strip() != a.strip():
                label_bad.append(r.get("id"))
    return {"split": name, "rows": len(rs), "unique_prompts": len(by_prompt),
            "exact_duplicate_rows": sum(c - 1 for c in pairs.values() if c > 1),
            "contradictory_prompts": sum(1 for s in by_prompt.values() if len(s) > 1),
            "answer_in_prompt": len(leak), "answer_in_prompt_examples": leak[:5],
            "label_checked": label_checked, "label_mismatch": len(label_bad), "label_mismatch_examples": label_bad[:5],
            "families": dict(sorted(fam.items())),
            "family_imbalance_ratio": (max(fam.values()) / min(fam.values())) if fam else None}


def ngrams(text: str, n: int = 8) -> Set[int]:
    w = norm(text).split()
    return {hash(tuple(w[i:i + n])) for i in range(max(0, len(w) - n + 1))}


def near_duplicates(train: Sequence[str], test: Sequence[str], threshold: float = 0.8, sample: int = 3000,
                    n: int = 8) -> Dict[str, Any]:
    """Exact Jaccard over word 8-grams; candidate pairs come from an inverted index (no MinHash approximation)."""
    test_sets = [ngrams(t, n) for t in test]
    inv: Dict[int, List[int]] = collections.defaultdict(list)
    for j, s in enumerate(test_sets):
        for g in s:
            inv[g].append(j)
    step = max(1, len(train) // sample) if sample else 1
    hits, checked, worst = [], 0, 0.0
    for i in range(0, len(train), step):
        s = ngrams(train[i], n)
        if not s:
            continue
        checked += 1
        cand = collections.Counter(j for g in s for j in inv.get(g, ()))
        for j, inter in cand.most_common(3):
            jac = inter / len(s | test_sets[j])
            worst = max(worst, jac)
            if jac >= threshold:
                hits.append((i, j, round(jac, 3)))
    return {"checked_train_prompts": checked, "test_prompts": len(test), "threshold": threshold, "ngram": n,
            "pairs_at_or_above": len(hits), "max_jaccard": round(worst, 4), "examples": hits[:5]}


def audit(near_sample: int = 3000) -> Dict[str, Any]:
    splits = {"train": list(rows(CORPUS / "train_chat.jsonl.gz")),
              "validation": list(rows(CORPUS / "validation_chat.jsonl.gz"))}
    # gold labels live in the source rows; the chat rows carry only the rendered reply
    labels = {r["id"]: (str(r["answer"]), r.get("answer_kind")) for r in rows(CORPUS / "train.jsonl.gz")}
    labels.update({r["id"]: (str(r["answer"]), r.get("answer_kind")) for r in rows(CORPUS / "validation.jsonl")})
    frozen = {k: list(rows(d / "items.jsonl")) for k, d in FROZEN.items()}
    real_test = list(rows(REAL_V2 / "test.jsonl")) if (REAL_V2 / "test.jsonl").exists() else []
    out: Dict[str, Any] = {"schema": "vincent.data_audit/v1",
                           "frozen_integrity": {k: frozen_integrity(d) for k, d in FROZEN.items()},
                           "splits": {**{k: split_stats(k, v, labels) for k, v in splits.items()},
                                      **{k: split_stats(k, v) for k, v in frozen.items()}}}
    prompt_sets = {k: {h(norm(prompt_of(r))) for r in v} for k, v in {**splits, **frozen}.items()}
    prompt_sets["real_v2_test"] = {h(norm(prompt_of(r))) for r in real_test}
    out["exact_prompt_overlap"] = {f"{a}__{b}": len(prompt_sets[a] & prompt_sets[b])
                                   for a in ("train", "validation")
                                   for b in ("frozen_test_v1", "frozen_validation_v1", "real_v2_test")}
    out["exact_prompt_overlap"]["train__validation"] = len(prompt_sets["train"] & prompt_sets["validation"])
    out["exact_prompt_overlap"]["frozen_validation_v1__frozen_test_v1"] = len(
        prompt_sets["frozen_validation_v1"] & prompt_sets["frozen_test_v1"])
    ids = {k: {(r.get("item") or r).get("id") for r in v} for k, v in {**splits, **frozen}.items()}
    out["id_overlap"] = {f"{a}__{b}": len(ids[a] & ids[b]) for a in ("train", "validation")
                         for b in ("frozen_test_v1", "frozen_validation_v1")}
    out["near_duplicates_train_vs_frozen_test"] = near_duplicates(
        [prompt_of(r) for r in splits["train"]], [prompt_of(r) for r in frozen["frozen_test_v1"]],
        sample=near_sample)
    # Overlap between two SELECTION splits (corpus validation, frozen validation) cannot leak test answers; it is
    # reported, not failed. Anything touching the frozen TEST set, or train vs any held-out split, is a problem.
    info_pairs = {"validation__frozen_validation_v1"}
    out["info"] = {k: v for k, v in {**out["exact_prompt_overlap"], **out["id_overlap"]}.items()
                   if k in info_pairs and v}
    problems = []
    for k, v in out["frozen_integrity"].items():
        if not v["items_sha256_ok"]:
            problems.append(f"{k}: items.jsonl does not match its manifest hash")
    for k, v in out["exact_prompt_overlap"].items():
        if v and k not in info_pairs:
            problems.append(f"exact prompt overlap {k}: {v}")
    for k, v in out["id_overlap"].items():
        if v and k not in info_pairs:
            problems.append(f"id overlap {k}: {v}")
    for k, s in out["splits"].items():
        if s["contradictory_prompts"]:
            problems.append(f"{k}: {s['contradictory_prompts']} prompts with conflicting answers")
        if s["label_mismatch"]:
            problems.append(f"{k}: {s['label_mismatch']} rows whose ANSWER line differs from the label")
    nd = out["near_duplicates_train_vs_frozen_test"]
    if nd["pairs_at_or_above"]:
        problems.append(f"near-duplicates train vs frozen test: {nd['pairs_at_or_above']} (sampled)")
    out["problems"] = problems
    out["verdict"] = "PASS" if not problems else "REVIEW"
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--near-sample", type=int, default=3000)
    a = ap.parse_args(argv)
    rep = audit(a.near_sample)
    text = json.dumps(rep, indent=1, sort_keys=True)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)
    return 0 if rep["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

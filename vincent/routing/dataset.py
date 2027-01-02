"""Held-out routing dataset: parsing of the hand-written sources, cluster-level splits and overlap audits.

Source format (``data/routing/src/batch_*.txt``)::

    ## cluster: <topic>
    <label>|<difficulty>|<flags>|<text with \\n escapes>

``flags`` is ``-`` or comma-separated ``lang=<code>`` / ``amb=<alternative label>``.

Split policy (anti template-leak): whole *topic clusters* are assigned to a split, stratified by writing batch.
Within every batch the clusters are shuffled with a fixed seed; 2 go to test, 1 to dev, the rest to train. Hence
no test prompt shares a topic cluster with any train prompt, and every writing batch contributes to every split.

Overlap audit: for each test prompt x we report (i) the fraction of its word 3-grams that occur anywhere in train,
(ii) max_{t in train} Jaccard(C5(x), C5(t)) over character 5-gram sets, so near-duplicates/templates are visible.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set

CLASSES: List[str] = ["coding", "pro_code", "reasoning", "summarization", "fast_chat", "general", "creative", "multilingual"]
# orchestrator.TASKS has no creative / multilingual: they are served by the "general" chain there.
TO_ORCH: Dict[str, str] = {c: c for c in CLASSES[:6]} | {"creative": "general", "multilingual": "general"}
DIFFICULTIES = ("easy", "medium", "hard")
ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "data" / "routing" / "src"
DATA_PATH = ROOT / "data" / "routing" / "routing_eval_v1.jsonl"
#: The shipped copy is stored as ordered part files (kept small enough to review and to re-push without transcription
#: loss); ``load()`` concatenates them and refuses to return data whose SHA-256 differs from ``DATA_SHA256``.
DATA_DIR = ROOT / "data" / "routing" / "routing_eval_v1"
DATA_SHA256 = "cae2f0b98474631b1b80c5ca22f379e60edea6bb726d214cde93c3072041b38e"
N_ROWS = 405
SPLIT_SEED = 2026


def parse_source(path: Path) -> List[Dict]:
    """Parse one hand-written batch file into row dicts (without split)."""
    batch = path.stem.replace("batch_", "")
    rows, cluster = [], None
    for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.rstrip()
        if not line or (line.startswith("#") and not line.startswith("## cluster:")):
            continue
        if line.startswith("## cluster:"):
            cluster = line.split(":", 1)[1].strip()
            continue
        label, diff, flags, text = line.split("|", 3)
        if label not in CLASSES or diff not in DIFFICULTIES or cluster is None:
            raise ValueError(f"{path.name}:{ln}: bad row {line[:60]!r}")
        f = {} if flags.strip() == "-" else dict(kv.split("=", 1) for kv in flags.split(","))
        alt = f.get("amb")
        if alt is not None and alt not in CLASSES:
            raise ValueError(f"{path.name}:{ln}: bad amb label {alt}")
        rows.append({"text": text.replace("\\n", "\n"), "label": label, "difficulty": diff, "lang": f.get("lang", "en"),
                     "ambiguous": alt is not None, "alt_label": alt, "cluster": cluster, "batch": batch})
    return rows


def assign_splits(rows: List[Dict], seed: int = SPLIT_SEED, n_test: int = 2, n_dev: int = 1) -> None:
    """In-place: per writing batch, shuffle clusters (seeded); first n_test -> test, next n_dev -> dev, rest train."""
    by_batch: Dict[str, List[str]] = {}
    for r in rows:
        cl = by_batch.setdefault(r["batch"], [])
        if r["cluster"] not in cl:
            cl.append(r["cluster"])
    split_of = {}
    for b in sorted(by_batch):
        cl = sorted(by_batch[b])
        random.Random(f"{seed}-{b}").shuffle(cl)
        for i, c in enumerate(cl):
            split_of[c] = "test" if i < n_test else "dev" if i < n_test + n_dev else "train"
    for r in rows:
        r["split"] = split_of[r["cluster"]]


def build(src_dir: Path = SRC_DIR) -> List[Dict]:
    rows: List[Dict] = []
    for p in sorted(src_dir.glob("batch_*.txt")):
        rows.extend(parse_source(p))
    assign_splits(rows)
    for i, r in enumerate(rows):
        r["id"] = f"rt{i:04d}"
    return rows


def write_jsonl(rows: Iterable[Dict], path: Path = DATA_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = ["id", "split", "batch", "cluster", "label", "alt_label", "ambiguous", "difficulty", "lang", "text"]
    path.write_text("".join(json.dumps({k: r[k] for k in keys}, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def load(path: Optional[Path] = None, verify: bool = True) -> List[Dict]:
    """Load rows. With no path, read the shipped part files and verify their SHA-256 (``verify=False`` skips that for
    experiments on a regenerated dataset). An explicit ``path`` may be a single .jsonl file or a directory of parts."""
    if path is None:
        path = DATA_DIR
    path = Path(path)
    parts = sorted(path.glob("part_*.jsonl")) if path.is_dir() else [path]
    if not parts:
        raise FileNotFoundError(f"no routing data found at {path}")
    text = "".join(p.read_text(encoding="utf-8") for p in parts)
    if verify and path == DATA_DIR and hashlib.sha256(text.encode("utf-8")).hexdigest() != DATA_SHA256:
        raise ValueError("routing_eval_v1 does not match DATA_SHA256: a part file is missing or was altered")
    return [json.loads(l) for l in text.splitlines() if l.strip()]


def split(rows: Sequence[Dict], name: str) -> List[Dict]:
    return [r for r in rows if r["split"] == name]


# ---------------------------------------------------------------- overlap audit
def _words(t: str) -> List[str]:
    return re.findall(r"\w+", t.lower())


def word_ngrams(t: str, n: int = 3) -> Set[tuple]:
    w = _words(t)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def char_ngrams(t: str, n: int = 5) -> Set[str]:
    c = re.sub(r"\s+", " ", t.lower())
    return {c[i:i + n] for i in range(max(1, len(c) - n + 1))}


def overlap_report(train: Sequence[str], test: Sequence[str]) -> Dict[str, float]:
    """Train/test leakage statistics (see module docstring). near_dup = max char-5 Jaccard > 0.5."""
    tr_w = set().union(*(word_ngrams(t) for t in train)) if train else set()
    tr_c = [char_ngrams(t) for t in train]
    frac_w, max_j = [], []
    for t in test:
        g = word_ngrams(t)
        if g:
            frac_w.append(len(g & tr_w) / len(g))
        c = char_ngrams(t)
        max_j.append(max((len(c & s) / len(c | s) for s in tr_c), default=0.0))
    n = max(1, len(max_j))
    return {"n_train": len(train), "n_test": len(test),
            "word3_frac_seen_mean": float(sum(frac_w) / max(1, len(frac_w))),
            "char5_maxjaccard_mean": float(sum(max_j) / n), "char5_maxjaccard_max": float(max(max_j, default=0.0)),
            "near_dup_frac": float(sum(j > 0.5 for j in max_j) / n)}

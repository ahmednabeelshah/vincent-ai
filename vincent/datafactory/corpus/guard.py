"""Eval isolation guard: refuse training on anything that matches the immutable corpus eval split.

An item (or any training row with a ``prompt``) is refused if

1. its normalized prompt hash equals an eval prompt hash (``exact``);
2. it contains at least ``CONTAINMENT`` (50%) of some eval item's word 8-grams (``ngram8``), i.e. the
   fuzzy-containment criterion of ``scale/contamination.py`` at n=8. 8-grams that occur in at least ``boilerplate_df`` (2)
   eval items are template boilerplate and are not counted (IDF-style filter). A plain "any shared 8-gram" rule is
   unusable on templated synthetic data: in a 700/132 trial it refused 433 of 700 train items for sharing fixed
   template wording ("put the final answer in boxed", "is a knight and the") with no instance content in common.
   A copied eval item has containment 1.0; editing an L-gram item with e scattered edits keeps >= 1 - 8e/L;
3. for families with a tiny answer space (4x4 sudoku: 288 grids) its answer hash equals an eval answer hash
   (``answer``), so no eval solution grid is ever trained on.

The eval split is content-hashed: :meth:`EvalGuard.load` refuses an ``eval.jsonl`` whose sha256 differs from the
manifest, and every eval item's ``hash`` is recomputed from its prompt.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


NGRAM = 8
BOILERPLATE_DF = 2
CONTAINMENT = 0.5
MAX_POSTING = 64
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DIR = ROOT / "data" / "corpus" / "v1"
V2_DIR = ROOT / "data" / "corpus" / "v2"
EVAL_DIRS = (DEFAULT_DIR, V2_DIR)        # every committed, immutable corpus eval split


class EvalContamination(RuntimeError):
    pass


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(" ".join(tokens(prompt)).encode()).hexdigest()


def answer_hash(answer: Any) -> str:
    return hashlib.sha256(json.dumps(answer, sort_keys=True).encode()).hexdigest()


def tokens(text: str) -> List[str]:
    """Lower-cased words AND punctuation symbols: ``dedupe.normalize`` would erase grid / code structure
    ('#', '.', '=', brackets), which is exactly the instance content of maze, sudoku and code items."""
    return re.findall(r"\w+|[^\w\s]", text.lower())


def grams(text: str, n: int = NGRAM) -> set:
    w = tokens(text)
    if len(w) <= n:
        return {" ".join(w)} if w else set()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def item_text(item: Dict[str, Any]) -> str:
    return item["prompt"] + "\n" + item.get("reference", item.get("response", ""))


class EvalGuard:
    def __init__(self, eval_items: Iterable[Dict[str, Any]], *, boilerplate_df: int = BOILERPLATE_DF):
        items = list(eval_items)
        self.n_eval = len(items)
        self.hashes = {prompt_hash(it["prompt"]): it["id"] for it in items}
        self.answers = {answer_hash(it["verifier"].get("answer")): it["id"] for it in items if it.get("small_answer_space")}
        df: Counter = Counter()
        per = []
        for it in items:
            g = grams(item_text(it))
            per.append((it["id"], g))
            df.update(g)
        self.boilerplate = {g for g, c in df.items() if c >= boilerplate_df}
        self.index: Dict[str, List[int]] = {}
        self.ids, self.sizes = [], []
        for k, (iid, gs) in enumerate(per):
            own = gs - self.boilerplate
            self.ids.append(iid)
            self.sizes.append(len(own))
            for g in own:
                posting = self.index.setdefault(g, [])
                if len(posting) < MAX_POSTING:
                    posting.append(k)

    @classmethod
    def load(cls, directory: Path = DEFAULT_DIR) -> "EvalGuard":
        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        path = directory / "eval.jsonl"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != manifest["files"]["eval.jsonl"]["sha256"]:
            raise EvalContamination("eval.jsonl does not match its manifest hash (the eval split is immutable)")
        items = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        for it in items:
            if prompt_hash(it["prompt"]) != it["hash"]:
                raise EvalContamination(f"eval item {it['id']} hash does not match its prompt")
        return cls(items, boilerplate_df=manifest.get("guard", {}).get("boilerplate_df", BOILERPLATE_DF))

    def match(self, row: Dict[str, Any]) -> Optional[Dict[str, str]]:
        """Why ``row`` (a corpus item or a ``{prompt, response}`` training row) must not be trained on, or None."""
        h = prompt_hash(row["prompt"])
        if h in self.hashes:
            return {"reason": "exact", "eval_id": self.hashes[h]}
        if row.get("small_answer_space") and "verifier" in row:
            a = answer_hash(row["verifier"].get("answer"))
            if a in self.answers:
                return {"reason": "answer", "eval_id": self.answers[a]}
        hits: Counter = Counter()
        for g in grams(item_text(row)):
            for k in self.index.get(g, ()):
                hits[k] += 1
        for k, c in sorted(hits.items(), key=lambda kc: (-kc[1] / max(1, self.sizes[kc[0]]), kc[0])):
            if self.sizes[k] and c / self.sizes[k] >= CONTAINMENT:
                return {"reason": "ngram8", "eval_id": self.ids[k], "containment": round(c / self.sizes[k], 3)}
        return None

    def shared_ngram_rows(self, rows: Iterable[Dict[str, Any]]) -> int:
        """Diagnostic: rows sharing ANY non-boilerplate 8-gram with eval (reported, not a refusal criterion)."""
        return sum(any(g in self.index for g in grams(item_text(r))) for r in rows)

    def violations(self, rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        for i, row in enumerate(rows):
            m = self.match(row)
            if m:
                out.append({"row": i, **m})
        return out

    def assert_trainable(self, rows: Iterable[Dict[str, Any]]) -> None:
        bad = self.violations(rows)
        if bad:
            raise EvalContamination(f"{len(bad)} training rows match the corpus eval split, e.g. {bad[:3]}; refusing to train")


class MultiGuard:
    """Union of several eval guards (v1 + v2 eval splits): a row is refused if ANY guard matches it.
    Each member keeps its own boilerplate filter, so one split's template wording never masks another's."""

    def __init__(self, guards: Iterable[EvalGuard], names: Iterable[str] = ()):
        self.guards = list(guards)
        self.names = list(names) or [f"guard{i}" for i in range(len(self.guards))]
        self.n_eval = sum(g.n_eval for g in self.guards)

    def match(self, row: Dict[str, Any]) -> Optional[Dict[str, str]]:
        for name, g in zip(self.names, self.guards):
            m = g.match(row)
            if m:
                return {**m, "split": name}
        return None

    def shared_ngram_rows(self, rows: Iterable[Dict[str, Any]]) -> int:
        rows = list(rows)
        return sum(any(any(gr in g.index for g in self.guards) for gr in grams(item_text(r))) for r in rows)

    def violations(self, rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        for i, row in enumerate(rows):
            m = self.match(row)
            if m:
                out.append({"row": i, **m})
        return out

    def assert_trainable(self, rows: Iterable[Dict[str, Any]]) -> None:
        bad = self.violations(rows)
        if bad:
            raise EvalContamination(f"{len(bad)} training rows match a corpus eval split, e.g. {bad[:3]}; refusing to train")


def load_all(dirs: Iterable[Path] = EVAL_DIRS) -> Optional[MultiGuard]:
    """Guard over every committed eval split under ``dirs`` (hash-checked against each manifest)."""
    found = [Path(d) for d in dirs if (Path(d) / "eval.jsonl").exists() and (Path(d) / "manifest.json").exists()]
    if not found:
        return None
    return MultiGuard([EvalGuard.load(d) for d in found], [d.name for d in found])


def default_guard():
    """Guard over all committed corpus eval splits (v1, and v2 when present), or None if no corpus has been built."""
    return load_all()

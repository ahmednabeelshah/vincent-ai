"""Contamination detection against registered benchmark files (embedding-free).

Three detectors, applied in order, all on ``dedupe.normalize``-d text (lower-case, punctuation stripped):

1. **exact substring** -- a benchmark item of >= ``min_words`` words occurring verbatim inside a record. Linear-time
   via an anchor index: the item's first 5-gram is indexed; a record's 5-grams are looked up and only anchored
   items are string-compared.
2. **13-gram overlap** -- the GPT-3 / Llama criterion, reusing :class:`vincent.datafactory.Decontaminator` (n=13):
   any shared 13-gram flags the record.
3. **fuzzy containment** -- c(item, rec) = |G5(item) ∩ G5(rec)| / |G5(item)| over word 5-grams; flags when
   c >= ``tau`` (default 0.5). Catches paraphrases that insert/replace words (every edit destroys at most 5 of the
   item's 5-grams, so an item of L words with e scattered edits keeps c >= 1 - 5e/(L-4)), which 13-grams miss once
   edits are spaced < 13 words apart.
Decision rule: a record is contaminated if any detector fires; the result names the detector, benchmark and item.
Benchmark files are JSONL; ``text_keys`` names the fields concatenated as the item text (e.g. question + answer).
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ..decontam import Decontaminator
from ..dedupe import normalize


@dataclass
class ContamHit:
    method: str
    benchmark: str
    item_id: str
    score: float


def _g5(words: List[str]) -> List[str]:
    return [" ".join(words[i:i + 5]) for i in range(len(words) - 4)]


class BenchmarkIndex:
    VERSION = "1.0.0"

    def __init__(self, min_words: int = 8, tau: float = 0.5, ngram: int = 13, max_posting: int = 200):
        self.min_words, self.tau, self.max_posting = min_words, tau, max_posting
        self.items: List[Tuple[str, str, str, int]] = []          # (bench, item_id, normalized text, n 5-grams)
        self.anchors: Dict[str, List[int]] = defaultdict(list)
        self.post: Dict[str, List[int]] = defaultdict(list)
        self.dec = Decontaminator(ngram)
        self.benchmarks: Dict[str, int] = {}

    def add_items(self, bench: str, items: Iterable[Tuple[str, str]]) -> int:
        n = 0
        for item_id, text in items:
            norm = normalize(text)
            w = norm.split()
            if len(w) < self.min_words:
                continue
            g = set(_g5(w))
            idx = len(self.items)
            self.items.append((bench, item_id, norm, len(g)))
            self.anchors[" ".join(w[:5])].append(idx)
            for x in g:
                if len(self.post[x]) < self.max_posting:
                    self.post[x].append(idx)
            self.dec.add_eval_texts([(f"{bench}:{item_id}", text)])
            n += 1
        self.benchmarks[bench] = self.benchmarks.get(bench, 0) + n
        return n

    def add_jsonl(self, path: Path, bench: Optional[str] = None, text_keys: Sequence[str] = ("question",),
                  id_key: Optional[str] = None) -> int:
        rows = []
        for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
            if line.strip():
                r = json.loads(line)
                rows.append((str(r.get(id_key, i)) if id_key else str(i), " ".join(str(r.get(k, "")) for k in text_keys)))
        return self.add_items(bench or Path(path).stem, rows)

    def check(self, text: str) -> Optional[ContamHit]:
        norm = normalize(text)
        w = norm.split()
        grams = _g5(w)
        padded = f" {norm} "
        for g in grams:
            for idx in self.anchors.get(g, ()):
                b, iid, itext, _ = self.items[idx]
                if f" {itext} " in padded:
                    return ContamHit("exact_substring", b, iid, 1.0)
        hit = self.dec.contaminated(text)
        if hit:
            b, iid = hit.split(":", 1)
            return ContamHit("ngram13", b, iid, 1.0)
        cnt: Counter = Counter()
        for g in set(grams):
            for idx in self.post.get(g, ()):
                cnt[idx] += 1
        for idx, c in cnt.most_common(3):
            b, iid, _, ng = self.items[idx]
            if ng and c / ng >= self.tau:
                return ContamHit("fuzzy_containment", b, iid, round(c / ng, 4))
        return None

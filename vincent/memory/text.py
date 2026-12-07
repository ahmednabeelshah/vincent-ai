"""Text utilities shared by the memory subsystem: tokenisation for lexical retrieval, a light suffix stemmer,
sentence splitting, entity-mention detection and a model-agnostic token counter.

The stemmer is intentionally tiny (suffix stripping, then a trailing "e" drop) so that inflections used by the
templated world collapse together: lives/lived/living/live -> "liv", moves/moved -> "mov", cities -> "city".
It is not Porter; it only needs to be deterministic and conflate the common English inflections.
"""
from __future__ import annotations

import re
from typing import List

STOPWORDS = frozenset(
    "a an the of in on at to for is are was were be been being by with and or as from that this these those it its "
    "does do did what which who whom whose where when how now has have had will would can could should into about "
    "than then there their they them he she his her i you we our your me my not no".split()
)
_QUESTION_WORDS = STOPWORDS | {"where", "who", "which", "in", "what", "when", "how"}

_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-]*")
_TOKEN = re.compile(r"\w+|[^\w\s]")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[])")
_ENTITY = re.compile(r"\b[A-Z][a-z0-9'\-]+(?:\s+[A-Z][a-z0-9'\-]+)*")


def stem(word: str) -> str:
    """Deterministic light stemmer (see module docstring)."""
    w = word
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    elif len(w) > 4 and w.endswith("es"):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    return w


def tokenize(text: str, keep_stopwords: bool = False) -> List[str]:
    """Lower-cased, stop-word-filtered, stemmed word tokens (possessive 's removed)."""
    out = []
    for m in _WORD.finditer(text):
        w = m.group(0).lower()
        if w.endswith("'s"):
            w = w[:-2]
        if not w or (not keep_stopwords and w in STOPWORDS):
            continue
        out.append(stem(w))
    return out


def count_tokens(text: str) -> int:
    """Approximate LLM token count: words + punctuation marks (within ~15% of BPE counts for English prose)."""
    return len(_TOKEN.findall(text))


def split_sentences(text: str) -> List[str]:
    """Split on sentence-final punctuation followed by whitespace and an upper-case letter or '['."""
    return [s.strip() for s in _SENT.split(text.strip()) if s.strip()]


def norm_entity(name: str) -> str:
    """Canonical key for an entity name: lower-case, single-spaced, possessive stripped."""
    n = " ".join(name.strip().split()).lower()
    return n[:-2] if n.endswith("'s") else n


def entity_mentions(text: str) -> List[str]:
    """Maximal runs of capitalised words, minus leading question/stop words ("Where", "Who", "In"...)."""
    out = []
    for m in _ENTITY.finditer(text):
        words = m.group(0).split()
        while words and words[0].lower() in _QUESTION_WORDS:
            words = words[1:]
        if not words:
            continue
        if words[-1].endswith("'s"):
            words[-1] = words[-1][:-2]
        out.append(" ".join(words))
    return out

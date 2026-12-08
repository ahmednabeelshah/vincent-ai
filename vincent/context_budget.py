"""Bounded, extractive context selection and operator-configured provider budgets.

No model calls are required. Estimates are deliberately conservative UTF-8
byte proxies, not tokenizer measurements or claims about provider capabilities.
"""
from __future__ import annotations

import json
import os
import re
from bisect import bisect_left, bisect_right
from collections.abc import Sequence

from memory_store import tokens

MAX_HISTORY_CHARS = 262144
DEFAULT_HISTORY_CHARS = 64000
MAX_HISTORY_TURNS = 512
EXCERPT_MARKER = "\n[... context omitted ...]\n"


def history_budget() -> int:
    try:
        value = int(os.environ.get("VINCENT_HISTORY_CHARS", str(DEFAULT_HISTORY_CHARS)))
    except ValueError:
        return DEFAULT_HISTORY_CHARS
    return max(1024, min(MAX_HISTORY_CHARS, value))


def search_terms(text: str) -> set[str]:
    """Retain exact identifiers as well as their natural-language components."""
    text = text or ""
    split = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    split = re.sub(r"[_./-]", " ", split)
    return tokens(text) | tokens(split)


_TOKEN_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_+#.")
_V1_CLASS = "[a-z0-9_+#.]"
_V2_CLASS = "[A-Za-z0-9+#]"
_CAMEL = re.compile(r"[a-z0-9][A-Z]")


def _is_camel(text: str, i: int) -> bool:
    return 0 < i < len(text) and ("a" <= text[i - 1] <= "z" or "0" <= text[i - 1] <= "9") and "A" <= text[i] <= "Z"


class TermCounter:
    """``count(start, end) == len(terms & search_terms(text[start:end]))`` without re-tokenising slices.

    ``search_terms`` is the union of two tokenisations: (1) runs of ``[a-z0-9_+#.]`` in the lower-cased
    text, (2) the same after a camelCase split and ``_./-`` -> space (runs of ``[a-z0-9+#]``). A term is a
    token of a slice iff one of its occurrences in the lower-cased slice is bounded, in one of the two
    tokenisations, by non-token characters or by the slice edges. Occurrences are located with
    ``str.find`` and each is checked in O(len(term)), stopping at the first valid one. Needs a
    length-preserving ``lower()`` that maps no non-ASCII character into ASCII (true for nearly all text);
    otherwise it tokenises the slice as before. Equivalence is property-tested against ``search_terms``.
    """

    #: Set True to force the slice-tokenising reference path (benchmarks and equivalence tests).
    force_reference = False

    def __init__(self, text: str, terms: set[str]):
        self.text, self.terms = text, terms
        self.low = low = text.lower()
        self.fast = len(low) == len(text) and "\u212a" not in text and not TermCounter.force_reference

    def _valid(self, t: str, i: int, start: int, end: int) -> bool:
        size, low, text = len(t), self.low, self.text
        j = i + size
        l1 = i == start or low[i - 1] not in _TOKEN_CHARS
        r1 = j == end or low[j] not in _TOKEN_CHARS
        if l1 and r1:
            return True
        if "_" in t or "." in t or _CAMEL.search(text, i, j):
            return False
        l2 = l1 or text[i - 1] in "_." or _is_camel(text, i)
        r2 = r1 or text[j] in "_." or _is_camel(text, j)
        return l2 and r2

    def count(self, start: int = 0, end: int | None = None) -> int:
        end = len(self.text) if end is None else min(end, len(self.text))
        if not self.fast:
            return len(self.terms & search_terms(self.text[start:end]))
        hits = 0
        for t in self.terms:
            i = self.low.find(t, start, end)
            while i >= 0:
                if self._valid(t, i, start, end):
                    hits += 1
                    break
                i = self.low.find(t, i + 1, end)
        return hits


def excerpt(text: str, query: str, budget: int) -> str:
    """Keep a contiguous relevant window, explicitly marking omitted text."""
    if budget <= 0:
        return ""
    if len(text) <= budget:
        return text
    marker = EXCERPT_MARKER
    if budget <= 2 * len(marker) + 16:
        return ""
    width = budget - 2 * len(marker)
    terms = search_terms(query[:8000])
    # Rank bounded windows, including the tail; avoid dropping a late answer
    # simply because a long message has a large unrelated prefix.
    stride = max(1, width // 2)
    starts = list(range(0, max(1, len(text) - width + 1), stride))
    starts.append(max(0, len(text) - width))
    # At most ~250 windows per 40k-character history turn, even for tiny budgets.
    if len(starts) > 256:
        stride = max(stride, (len(text) - width) // 254 + 1)
        starts = list(range(0, max(1, len(text) - width + 1), stride))
        starts.append(max(0, len(text) - width))
    counter = TermCounter(text, terms)
    best = max(starts, key=lambda start: (counter.count(start, start + width), start))
    if not terms or not counter.count(best, best + width):
        best = 0
    end = min(len(text), best + width)
    return (marker if best else "") + text[best:end] + (marker if end < len(text) else "")


def select_history(turns: Sequence[dict[str, str]], query: str, limit: int,
                   budget: int) -> list[dict[str, str]]:
    """Reserve space for relevant old turns, retain recency and chronological order.

    Returned content never exceeds the character budget; excerpts are lossily
    extracted rather than synthesized. The current user request is not included.
    """
    if limit <= 0 or budget <= 0 or not turns:
        return []
    turns = list(turns[-MAX_HISTORY_TURNS:])
    terms = search_terms(query[:8000])
    recent_count = min(4, len(turns), limit)
    cutoff = len(turns) - recent_count
    ranks = [(TermCounter(turns[i]["content"], terms).count(), i) for i in range(cutoff)]
    ranks.sort(reverse=True)
    older = [i for score, i in ranks if score][:max(0, limit - recent_count)]
    # Reserve up to 35% for earlier matching evidence when recent text is long.
    old_reserve = min(budget * 35 // 100, sum(len(turns[i]["content"]) for i in older))
    chosen: dict[int, dict[str, str]] = {}
    used = 0

    def add(i: int, available: int) -> None:
        nonlocal used
        if available <= 0 or len(chosen) >= limit:
            return
        text = excerpt(turns[i]["content"], query, available)
        if text:
            chosen[i] = {"role": turns[i]["role"], "content": text}
            used += len(text)

    for i in range(len(turns) - 1, cutoff - 1, -1):
        # Split the remaining recent allocation when necessary; short turns
        # leave their unused space for the next older turn.
        room = max(0, budget - old_reserve - used)
        add(i, min(room, max(room // max(1, i - cutoff + 1), 1)))
    for i in older:
        add(i, budget - used)
    # If no old evidence exists, use remaining capacity for older recent turns.
    if len(chosen) < limit:
        for i in range(cutoff - 1, -1, -1):
            if i not in chosen:
                add(i, budget - used)
                if used >= budget or len(chosen) >= limit:
                    break
    return [chosen[i] for i in sorted(chosen)]


def configured_window(model: str) -> int | None:
    """Only operator-provided native context limits are used; no guessed defaults."""
    raw = os.environ.get("VINCENT_CONTEXT_WINDOWS", "")
    if not raw or len(raw) > 16384:
        return None
    try:
        spec = json.loads(raw)
        value = spec.get(model) if isinstance(spec, dict) else None
        if type(value) is int and 4096 <= value <= 1048576:
            return value
    except (ValueError, TypeError, RecursionError):
        pass
    return None


def prompt_cost(messages: Sequence[dict[str, str]]) -> int:
    """Conservative proxy: UTF-8 bytes plus per-message and template allowance."""
    return 32 + sum(12 + len(str(m.get("role", "")).encode()) + len(_text(m.get("content", "")).encode())
                    for m in messages)


def _text(content) -> str:
    """Message content as text; structured (multimodal) content is costed by its JSON form."""
    if isinstance(content, str):
        return content
    try:
        return json.dumps(content, ensure_ascii=False, default=str)
    except (TypeError, ValueError, RecursionError):
        return str(content)


def fit_messages(messages: list[dict[str, str]], window: int,
                 output_tokens: int) -> list[dict[str, str]]:
    """Trim old context only, never system messages or the active request.

    Raises when protected content cannot fit the configured estimate. A provider
    may impose additional formatting overhead; this is not exact tokenization.
    """
    available = window - output_tokens - 256
    if prompt_cost(messages) <= available:
        return messages
    if not messages:
        raise ValueError("Configured context budget is too small")
    last = len(messages) - 1
    required = {i for i, m in enumerate(messages) if m.get("role") == "system"} | {last}
    protected = [m for i, m in enumerate(messages) if i in required]
    if prompt_cost(protected) > available:
        raise ValueError("Active request and instructions exceed the configured context budget")
    chosen = set(required)
    remaining = available - prompt_cost(protected)
    query = _text(messages[last].get("content", ""))[:8000]
    terms = search_terms(query)
    # Preserve recent history first and favor relevant older messages. Do not
    # synthesize or truncate protected instructions, current request or code.
    older = [i for i in range(last) if i not in required]
    recent = older[-4:]
    distant = sorted(older[:-4], key=lambda i: (
        len(terms & search_terms(_text(messages[i].get("content", ""))[:40000])), i), reverse=True)
    relevant = [i for i in distant if terms & search_terms(_text(messages[i].get("content", ""))[:40000])]
    # If old evidence fits, reserve some room before consuming the recent turns.
    reserve = min(remaining // 3, sum(prompt_cost([messages[i]]) - 32 for i in relevant[:2]))
    for i in reversed(recent):
        cost = prompt_cost([messages[i]]) - 32
        if cost <= remaining - reserve:
            chosen.add(i)
            remaining -= cost
    for i in relevant + list(reversed(recent)) + distant:
        if i in chosen:
            continue
        cost = prompt_cost([messages[i]]) - 32
        if cost <= remaining:
            chosen.add(i)
            remaining -= cost
    return [m for i, m in enumerate(messages) if i in chosen]

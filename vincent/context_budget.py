"""Bounded, extractive context selection and operator-configured provider budgets.

No model calls are required. Estimates are deliberately conservative UTF-8
byte proxies, not tokenizer measurements or claims about provider capabilities.
"""
from __future__ import annotations

import json
import os
import re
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
    best = max(starts, key=lambda start: (
        len(terms & search_terms(text[start:start + width])),
        start,
    ))
    if not terms or not (terms & search_terms(text[best:best + width])):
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
    ranks = [(len(terms & search_terms(turns[i]["content"])), i) for i in range(cutoff)]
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

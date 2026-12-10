"""Byte-offset alignment of two tokenizations of the same text.

Both tokenizers tokenize the same response text. A *boundary* is a byte offset where a token starts (tokens
that share a start, e.g. the byte pieces of one multi-byte character, form one group). The common boundaries of
the two tokenizations cut the text into spans; each span is covered by a contiguous run of teacher tokens and a
contiguous run of student tokens, and at a common boundary both models condition on exactly the same text prefix.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple


class AlignmentError(ValueError):
    pass


@dataclass(frozen=True)
class Span:
    start: int                        # byte offsets into the UTF-8 text
    end: int
    t: Tuple[int, int]                # teacher token index range [i0, i1)
    s: Tuple[int, int]                # student token index range [j0, j1)


def char_to_byte(text: str) -> List[int]:
    """Prefix table: byte offset of every character offset 0..len(text)."""
    out, b = [0], 0
    for ch in text:
        b += len(ch.encode("utf-8"))
        out.append(b)
    return out


def group_starts(text: str, offsets: Sequence[Tuple[int, int]]) -> List[int]:
    """Byte start of each token; non-decreasing. Leading gaps attach to the first token (start 0)."""
    tab = char_to_byte(text)
    starts = []
    for i, (s, _) in enumerate(offsets):
        if not 0 <= s <= len(text):
            raise AlignmentError(f"offset {s} outside text")
        b = tab[s] if i else 0
        if starts and b < starts[-1]:
            raise AlignmentError("token offsets are not monotonic")
        starts.append(b)
    return starts


def align_spans(text: str, t_offsets: Sequence[Tuple[int, int]], s_offsets: Sequence[Tuple[int, int]]) -> List[Span]:
    if not t_offsets or not s_offsets:
        return []
    ts, ss = group_starts(text, t_offsets), group_starts(text, s_offsets)
    end = len(text.encode("utf-8"))
    common = sorted((set(ts) & set(ss)) | {end})
    spans = []
    ti = sj = 0
    for a, b in zip(common, common[1:]):
        i0 = ti
        while ti < len(ts) and ts[ti] < b:
            ti += 1
        j0 = sj
        while sj < len(ss) and ss[sj] < b:
            sj += 1
        if ti > i0 and sj > j0:
            spans.append(Span(a, b, (i0, ti), (j0, sj)))
    if ti != len(ts) or sj != len(ss):
        raise AlignmentError("alignment did not consume every token")
    return spans

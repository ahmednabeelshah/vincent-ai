"""Student-side examples: assistant-only SFT masking and cross-tokenizer KD targets.

Prompt and response are tokenized separately and concatenated, so the prompt/response boundary never moves under
BPE merges and the loss mask covers exactly the response tokens (plus the end-of-turn token)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from .align import Span, align_spans
from .provenance import TeacherRecord
from .teacher import render_chat_prompt

IGNORE = -100


@dataclass
class StudentExample:
    input_ids: List[int]
    labels: List[int]
    prompt_len: int
    response: str
    weight: float = 1.0
    kind: str = "gold"                                  # gold | teacher
    item_id: str = ""
    teacher_id: str = ""
    resp_ids: List[int] = field(default_factory=list)
    spans: List[Span] = field(default_factory=list)
    teacher_span_lp: List[float] = field(default_factory=list)
    teacher_topk_lp: List[List[float]] = field(default_factory=list)    # at the first teacher token of each span
    teacher_hidden: Optional[torch.Tensor] = None        # [n_spans, H_t] state after each span (live teacher)


def build_sft_example(tok: Any, prompt: str, response: str, *, weight: float = 1.0, kind: str = "gold",
                      item_id: str = "", teacher_id: str = "", render: Optional[Callable[[str], str]] = None,
                      add_eos: bool = True) -> StudentExample:
    ptxt = render(prompt) if render else render_chat_prompt(tok, prompt)
    p = tok(ptxt, add_special_tokens=False).input_ids
    r = tok(response, add_special_tokens=False).input_ids
    tail = [tok.eos_token_id] if add_eos and tok.eos_token_id is not None else []
    return StudentExample(input_ids=p + r + tail, labels=[IGNORE] * len(p) + r + tail, prompt_len=len(p),
                          response=response, weight=weight, kind=kind, item_id=item_id, teacher_id=teacher_id, resp_ids=r)


def build_kd_example(tok: Any, rec: TeacherRecord, *, weight: float = 1.0, teacher: Any = None,
                     render: Optional[Callable[[str], str]] = None) -> StudentExample:
    """SFT example on a teacher response plus span-aligned teacher targets. ``teacher`` (an :class:`HFTeacher`)
    adds live hidden states for representation alignment."""
    ex = build_sft_example(tok, rec.prompt, rec.response, weight=weight, kind="teacher", item_id=rec.item_id,
                           teacher_id=rec.provenance.teacher_id if rec.provenance else "", render=render)
    enc = tok(rec.response, add_special_tokens=False, return_offsets_mapping=True)
    assert list(enc.input_ids) == ex.resp_ids
    spans = align_spans(rec.response, rec.scores.offsets, [tuple(o) for o in enc.offset_mapping])
    tlp = torch.tensor(rec.scores.logprobs, dtype=torch.float64)
    c = torch.cat([tlp.new_zeros(1), tlp.cumsum(0)])
    ex.spans = spans
    ex.teacher_span_lp = [float(c[s.t[1]] - c[s.t[0]]) for s in spans]
    ex.teacher_topk_lp = [list(rec.scores.topk_logprobs[s.t[0]]) for s in spans]
    if teacher is not None and spans:
        h = teacher.hidden_states(rec.prompt_text, rec.response)
        ex.teacher_hidden = h[torch.tensor([s.t[1] - 1 for s in spans])]
    return ex


def collate(examples: Sequence[StudentExample], pad_id: int) -> Dict[str, torch.Tensor]:
    L = max(len(e.input_ids) for e in examples)
    ids = torch.full((len(examples), L), pad_id, dtype=torch.long)
    lab = torch.full((len(examples), L), IGNORE, dtype=torch.long)
    att = torch.zeros((len(examples), L), dtype=torch.long)
    for i, e in enumerate(examples):
        n = len(e.input_ids)
        ids[i, :n] = torch.tensor(e.input_ids)
        lab[i, :n] = torch.tensor(e.labels)
        att[i, :n] = 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att,
            "weight": torch.tensor([e.weight for e in examples], dtype=torch.float32)}

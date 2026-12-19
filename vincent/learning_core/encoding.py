"""Checkpoint-compatible example encoding.

'bpe' is the unchanged native encoding. 'digit' encodes every decimal digit as its own existing
single-digit token and BPE-encodes only the non-digit text, so a number's length and place
values are visible in the token sequence. No vocabulary or embedding change is needed.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence

import torch

from .tasks import Task, render_response

_DIGIT_SPLIT = re.compile(r"(\d)")


def encode_text(tok, text: str, enc: str) -> List[int]:
    if enc == "bpe":
        return tok.encode(text)
    if enc != "digit":
        raise ValueError(f"Unknown encoding {enc}")
    ids: List[int] = []
    for i, part in enumerate(_DIGIT_SPLIT.split(text)):
        if not part:
            continue
        piece = tok.encode(part)
        if i % 2 == 1 and len(piece) != 1:
            raise ValueError("Single digit is not a single token in this tokenizer")
        ids.extend(piece)
    return ids


def digit_token_ids(tok) -> List[int]:
    ids = [tok.encode(str(d)) for d in range(10)]
    if any(len(x) != 1 for x in ids) or len({x[0] for x in ids}) != 10:
        raise ValueError("Tokenizer lacks ten distinct single-digit tokens")
    return [x[0] for x in ids]


class Encoder:
    def __init__(self, tok, enc: str = "digit", resp_mode: str = "direct", max_len: int = 112):
        self.tok, self.enc, self.resp_mode, self.max_len = tok, enc, resp_mode, max_len
        self.pad = tok.pad_token_id
        self.stop = {tok.eos_token_id, tok.special_to_id["<|vincent_end|>"]}
        self.assistant_id = tok.special_to_id["<|vincent_assistant|>"]

    def prompt_ids(self, task: Task) -> List[int]:
        text = self.tok.render_chat([{"role": "user", "content": task.prompt}], add_generation_prompt=True)
        return encode_text(self.tok, text, self.enc)

    def example(self, task: Task, response: Optional[str] = None) -> Optional[Dict[str, Any]]:
        response = render_response(task, self.resp_mode) if response is None else response
        msgs = [{"role": "user", "content": task.prompt}, {"role": "assistant", "content": response}]
        p = self.prompt_ids(task)
        full = encode_text(self.tok, self.tok.render_chat(msgs), self.enc)
        if full[: len(p)] != p or len(full) <= len(p):
            raise ValueError("Prompt/response boundary is not exact")
        if len(full) > self.max_len:
            return None
        return {"input_ids": full, "labels": [-100] * len(p) + full[len(p):], "prompt_tokens": len(p)}

    def batch(self, tasks: Sequence[Task], responses: Optional[Sequence[str]] = None):
        rows = [self.example(t, None if responses is None else responses[i]) for i, t in enumerate(tasks)]
        rows = [r for r in rows if r is not None]
        if not rows:
            raise ValueError("Empty batch after length filtering")
        n = max(len(r["input_ids"]) for r in rows)
        x = torch.full((len(rows), n), self.pad, dtype=torch.long)
        y = torch.full((len(rows), n), -100, dtype=torch.long)
        for i, r in enumerate(rows):
            x[i, : len(r["input_ids"])] = torch.tensor(r["input_ids"])
            y[i, : len(r["labels"])] = torch.tensor(r["labels"])
        return x, y

"""Harmony conversation format for GPT-OSS, with assistant-only supervision.

Rendering mirrors the vendored official ``chat_template.jinja`` (pinned revision) for
plain conversations without tools; ``render_with_official_template`` runs the template
itself so tests can assert the two strings are identical.

Supervision: in a training conversation the final assistant turn is rendered as
  <|start|>assistant<|channel|>analysis<|message|>{thinking}<|end|>
  <|start|>assistant<|channel|>final<|message|>{content}<|return|>
Everything the model would generate after the generation prompt ``<|start|>assistant``
is supervised (channel tags, analysis, final answer and ``<|return|>``); system,
developer and user tokens, and earlier assistant turns, are context only.

Encoding is segment-wise: every segment boundary is a special token, and BPE
pre-tokenization never merges across special tokens, so encoding each text segment
separately and inserting special-token ids gives the same ids as encoding the whole
string. ``check_segmentwise_encoding`` verifies this on the real tokenizer (GPU host).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from vincent.gptoss.spec import SPEC_DIR

SPECIAL_TOKENS = {
    "<|startoftext|>": 199998, "<|endoftext|>": 199999, "<|return|>": 200002, "<|constrain|>": 200003,
    "<|channel|>": 200005, "<|start|>": 200006, "<|end|>": 200007, "<|message|>": 200008, "<|call|>": 200012,
    "<|endofprompt|>": 200018,
}
DEFAULT_IDENTITY = "You are Vincent, a quantitative trading research assistant."
FIXED_DATE = "2026-01-01"   # fixed so rendered training data is deterministic


def load_special_tokens(spec_dir: Path = SPEC_DIR) -> Dict[str, int]:
    cfg = json.loads((spec_dir / "tokenizer_config.json").read_text())
    return {v["content"]: int(k) for k, v in cfg["added_tokens_decoder"].items()}


@dataclass
class Segment:
    text: str
    special: bool
    supervised: bool


def _sys_text(identity: str, date: str, effort: str) -> str:
    return (f"{identity}\nKnowledge cutoff: 2024-06\nCurrent date: {date}\n\nReasoning: {effort}\n\n"
            "# Valid channels: analysis, commentary, final. Channel must be included for every message.")


def _check_content(s: str, field: str):
    if "<|channel|>analysis<|message|>" in s or "<|channel|>final<|message|>" in s:
        raise ValueError(f"{field} contains harmony channel tags")
    for tok in SPECIAL_TOKENS:
        if tok in s:
            raise ValueError(f"{field} contains special token {tok}; refusing to render injected control tokens")


def segments(messages: Sequence[Dict[str, Any]], identity: str = DEFAULT_IDENTITY, date: str = FIXED_DATE,
             reasoning_effort: str = "medium", add_generation_prompt: bool = False) -> List[Segment]:
    S = lambda t, sup=False: Segment(t, True, sup)
    T = lambda t, sup=False: Segment(t, False, sup)
    out: List[Segment] = [S("<|start|>"), T("system"), S("<|message|>"), T(_sys_text(identity, date, reasoning_effort)), S("<|end|>")]
    msgs = list(messages)
    if msgs and msgs[0]["role"] in ("developer", "system"):
        dev, msgs = msgs[0]["content"], msgs[1:]
        if dev:
            _check_content(dev, "developer")
            out += [S("<|start|>"), T("developer"), S("<|message|>"), T(f"# Instructions\n\n{dev}\n\n"), S("<|end|>")]
    for n, m in enumerate(msgs):
        last = n == len(msgs) - 1
        role = m["role"]
        if role == "user":
            _check_content(m["content"], "user")
            out += [S("<|start|>"), T("user"), S("<|message|>"), T(m["content"]), S("<|end|>")]
        elif role == "assistant":
            if m.get("tool_calls"):
                raise NotImplementedError("tool calls are not used in quant training data")
            _check_content(m["content"], "assistant content")
            if last and not add_generation_prompt:
                out += [S("<|start|>"), T("assistant")]
                if "thinking" in m:
                    _check_content(m["thinking"], "assistant thinking")
                    out += [S("<|channel|>", True), T("analysis", True), S("<|message|>", True), T(m["thinking"], True),
                            S("<|end|>", True), S("<|start|>", True), T("assistant", True)]
                out += [S("<|channel|>", True), T("final", True), S("<|message|>", True), T(m["content"], True),
                        S("<|return|>", True)]
            else:
                out += [S("<|start|>"), T("assistant"), S("<|channel|>"), T("final"), S("<|message|>"), T(m["content"]), S("<|end|>")]
        else:
            raise ValueError(f"unsupported role {role!r}")
    if add_generation_prompt:
        out += [S("<|start|>"), T("assistant")]
    return [s for s in out if s.text != ""]


def render(messages, **kw) -> str:
    return "".join(s.text for s in segments(messages, **kw))


def render_with_official_template(messages, identity: str = DEFAULT_IDENTITY, date: str = FIXED_DATE,
                                  reasoning_effort: str = "medium", add_generation_prompt: bool = False,
                                  spec_dir: Path = SPEC_DIR) -> str:
    import jinja2
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(msg):
        raise ValueError(msg)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda x, **k: json.dumps(x, ensure_ascii=False)
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: date
    tpl = env.from_string((spec_dir / "chat_template.jinja").read_text())
    return tpl.render(messages=list(messages), model_identity=identity, reasoning_effort=reasoning_effort,
                      add_generation_prompt=add_generation_prompt)


def encode(segs: Sequence[Segment], tokenizer, special_ids: Optional[Dict[str, int]] = None) -> Tuple[List[int], List[int]]:
    """Return (input_ids, labels) with labels = -100 outside supervised segments."""
    special_ids = special_ids or SPECIAL_TOKENS
    ids: List[int] = []
    labels: List[int] = []
    for s in segs:
        if s.special:
            if s.text not in special_ids:
                raise KeyError(f"unknown special token {s.text}")
            t = [special_ids[s.text]]
        else:
            t = tokenizer.encode(s.text, add_special_tokens=False)
        ids += t
        labels += t if s.supervised else [-100] * len(t)
    return ids, labels


def encode_example(row: Dict[str, Any], tokenizer, special_ids=None, **kw) -> Dict[str, Any]:
    """Chat row {"messages": [...]} -> ids/labels. A final assistant message's working before the
    ANSWER line goes to the analysis channel when ``split_analysis`` (default) is set."""
    split = kw.pop("split_analysis", True)
    msgs = [dict(m) for m in row["messages"]]
    if split and msgs and msgs[-1]["role"] == "assistant" and "thinking" not in msgs[-1]:
        msgs[-1] = split_answer(msgs[-1]["content"])
    ids, labels = encode(segments(msgs, **kw), tokenizer, special_ids)
    if not any(l != -100 for l in labels):
        raise ValueError("example has no supervised tokens")
    return {"input_ids": ids, "labels": labels}


def split_answer(content: str) -> Dict[str, str]:
    """Working -> analysis channel; the closing ``ANSWER:`` line -> final channel."""
    lines = content.rstrip().split("\n")
    idx = max((i for i, l in enumerate(lines) if l.strip().startswith("ANSWER:")), default=None)
    if idx is None:
        return {"role": "assistant", "content": content}
    thinking = "\n".join(lines[:idx]).strip()
    final = "\n".join(lines[idx:]).strip()
    msg = {"role": "assistant", "content": final}
    if thinking:
        msg["thinking"] = thinking
    return msg


def check_segmentwise_encoding(tokenizer, messages, **kw) -> Dict[str, Any]:
    """On the real tokenizer: segment-wise ids must equal whole-string ids."""
    segs = segments(messages, **kw)
    seg_ids, _ = encode(segs, tokenizer, load_special_tokens())
    whole = tokenizer.encode("".join(s.text for s in segs), add_special_tokens=False)
    return {"equal": seg_ids == whole, "n_tokens": len(whole)}

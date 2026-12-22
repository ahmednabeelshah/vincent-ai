"""Model-agnostic driver for the powered diagnostic. The real notebook supplies `step`, `encode` and `decode`;
tests supply fakes. No raw model text is stored: only counts, categories and aggregate scores.

step(ids) -> (four_letter_scores, argmax_token_id)   scores for A, B, C, D at the last position
encode(prompt) -> list of token ids (chat template applied by the caller)
decode(token_id) -> text of one token
"""
from __future__ import annotations

import time
from collections import Counter
from typing import Callable, Dict, List, Sequence, Set

from . import scoring
from .tasks import LETTERS, render_prompt, rotated, task_set_sha256


def run_diagnostic(tasks: List[Dict], step: Callable, encode: Callable, decode: Callable, stop_ids: Set[int],
                   max_prompt: int = 160, probe_n: int = 16, max_new: int = 6, deadline: float = None,
                   clock: Callable[[], float] = time.monotonic) -> Dict:
    def check_time():
        if deadline is not None and clock() > deadline:
            raise TimeoutError("deadline")

    # 1. every prompt must fit before any compute is spent
    lengths = []
    for t in tasks:
        for r in range(4):
            opts, _ = rotated(t, r)
            lengths.append(len(encode(render_prompt(t, opts))))
    if not lengths or max(lengths) > max_prompt or min(lengths) < 1:
        raise ValueError("prompt length outside the envelope")

    # 2. forced choice over all rotations, recording the category of the unrestricted first token
    first_tokens = Counter()
    calls = [0]

    def letter_scores(prompt: str):
        check_time()
        ids = encode(prompt)
        scores, top = step(ids)
        calls[0] += 1
        first_tokens["end_token" if top in stop_ids else scoring.categorize_token(decode(top))] += 1
        return list(scores)

    report = scoring.evaluate(tasks, letter_scores)

    # 3. short free-generation probe on the unrotated prompts (format and exactness, kept separate from forced choice)
    probe = {"tasks": 0, "format_valid": 0, "exact_correct": 0, "ended_within_limit": 0, "length_histogram": {}}
    lens = Counter()
    for t in tasks[:probe_n]:
        check_time()
        ids = encode(render_prompt(t, t["options"]))
        out, ended = [], False
        for _ in range(max_new):
            _, top = step(ids + out)
            calls[0] += 1
            if top in stop_ids:
                ended = True
                break
            out.append(top)
        text = "".join(decode(i) for i in out).strip()
        probe["tasks"] += 1
        probe["format_valid"] += int(len(text) == 1 and text in LETTERS)
        probe["exact_correct"] += int(text == LETTERS[t["answer_index"]])
        probe["ended_within_limit"] += int(ended)
        lens[len(out)] += 1
    probe["length_histogram"] = {str(k): v for k, v in sorted(lens.items())}

    return {"task_set_sha256": task_set_sha256(tasks), "forced_choice": report,
            "first_token_categories": dict(sorted(first_tokens.items())), "generation_probe": probe,
            "forward_calls": calls[0], "prompt_tokens": {"min": min(lengths), "max": max(lengths), "mean": round(sum(lengths) / len(lengths), 1)},
            "self_correction_measured": False,
            "self_correction_note": "not measured: only meaningful when forced choice shows evidence above chance"}

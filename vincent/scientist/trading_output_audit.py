"""Bounded, public synthetic trading answer/trace contract diagnostic.

This is an audit, not a substitute for independent generated-answer evaluation.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Sequence

from vincent.factory import AsciiCodec, normalize_answer

_PATTERN = re.compile(
    r"TRADING long qty=(\d+) entry=(\d+) exit=(\d+) "
    r"fee_per_side=(\d+) funding=(\d+) net_pnl \| ANSWER:"
)


def arithmetic_oracle(prompt: str) -> int:
    """Independently recompute the benchmark's net long P&L, fees and funding."""
    m = _PATTERN.fullmatch(prompt)
    if m is None:
        raise ValueError("Unsupported trading prompt; refusing to guess arithmetic")
    qty, entry, exit_px, fee, funding = (int(x) for x in m.groups())
    return qty * (exit_px - entry) - 2 * qty * fee - funding


def audit_public_trading_contract(
    tasks: Sequence[Any], *, max_seq_len: int = 96, max_new_tokens: int = 12
) -> dict:
    if max_seq_len < 32 or max_new_tokens < 4 or max_new_tokens >= max_seq_len:
        raise ValueError("Invalid bounded codec budget")
    codec = AsciiCodec()
    count = oracle_ok = answer_target_ok = trace_target_ok = 0
    prompt_truncated_train = prompt_truncated_decode = 0
    operand_loss_train = operand_loss_decode = 0
    roundtrip_ok = extraction_ok = 0
    for task in tasks:
        if task.domain != "trading":
            continue
        count += 1
        oracle = str(arithmetic_oracle(task.prompt))
        oracle_ok += int(oracle == str(task.answer))
        answer_ids = codec.encode_text(str(task.answer)) + [codec.EOS_ID]
        _, labels = codec.encode_task(task, max_seq_len=max_seq_len)
        actual = [t for t in labels if t != -100]
        answer_target_ok += int(actual == answer_ids)
        prompt_max = max_seq_len - 16
        dec_max = max_seq_len - max_new_tokens
        raw_len = len([codec.BOS_ID] + codec.encode_text(task.prompt.rstrip() + " "))
        prompt_truncated_train += int(raw_len > prompt_max)
        prompt_truncated_decode += int(raw_len > dec_max)
        train_prompt = codec.decode_ids(codec.encode_prompt(task.prompt, max_len=prompt_max))
        decode_prompt = codec.decode_ids(codec.encode_prompt(task.prompt, max_len=dec_max))
        operand_loss_train += int("qty=" not in train_prompt or "entry=" not in train_prompt)
        operand_loss_decode += int("qty=" not in decode_prompt or "entry=" not in decode_prompt)
        # A diagnostic only: the current trace target may exceed the configured
        # context, silently clipping the final ANSWER. Never infer trace learning.
        full_trace = codec.encode_text(f"{task.trace} | ANSWER: {task.answer}") + [codec.EOS_ID]
        prompt_ids = codec.encode_prompt(task.prompt, max_len=prompt_max)
        trace_target_ok += int(len(prompt_ids) + len(full_trace) <= max_seq_len)
        roundtrip_ok += int(codec.decode_ids(answer_ids) == str(task.answer))
        extraction_ok += int(normalize_answer(f"ANSWER: {oracle}") == normalize_answer(task.answer))
    if count == 0:
        raise ValueError("No public synthetic trading tasks")
    return {
        "scope": "public_synthetic_training_split_contract_only",
        "trading_tasks": count,
        "oracle_exact": oracle_ok,
        "answer_target_complete": answer_target_ok,
        "trace_target_fits_context": trace_target_ok,
        "train_prompts_left_truncated": prompt_truncated_train,
        "decode_prompts_left_truncated": prompt_truncated_decode,
        "train_operand_prefix_lost": operand_loss_train,
        "decode_operand_prefix_lost": operand_loss_decode,
        "answer_token_roundtrip_exact": roundtrip_ok,
        "answer_extraction_oracle_exact": extraction_ok,
        "max_seq_len": max_seq_len,
        "max_new_tokens": max_new_tokens,
        "trace_supervision_admitted": trace_target_ok == count and operand_loss_train == 0,
        "generated_reasoning_improved": False,
    }


def audit_generated_trading(
    tasks: Sequence[Any], predict: Callable[[str], tuple[str, float, int]]
) -> dict:
    """Count failure modes without exporting sealed questions or raw generations."""
    total = correct = empty = invalid_integer = negative_expected = negative_correct = 0
    for task in tasks:
        if task.domain != "trading":
            continue
        predicted, _, _ = predict(task.prompt)
        text = normalize_answer(predicted)
        total += 1
        correct += int(task.verify(predicted))
        empty += int(not text)
        invalid_integer += int(re.fullmatch(r"-?\d+", text) is None)
        if int(task.answer) < 0:
            negative_expected += 1
            negative_correct += int(task.verify(predicted))
    return {
        "scope": "generated_answers_descriptive_only_no_question_disclosure",
        "count": total, "correct": correct, "empty": empty,
        "invalid_integer": invalid_integer,
        "negative_expected": negative_expected, "negative_correct": negative_correct,
    }

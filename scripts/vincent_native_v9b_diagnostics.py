#!/usr/bin/env python3
"""Pure-Python sanitized diagnostics, adaptive batching, and resumable H-003 state helpers."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

PROGRESS_SCHEMA = "vincent-native-v9b-progress-v1"
MAX_RESUME_ATTEMPTS = 12
TOTAL_PANEL_TASKS = 176
MIB = 1 << 20


def canonical_hash(value: Any) -> str:
    raw = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def select_representative_indices(tasks: Sequence[Dict[str, Any]]) -> List[int]:
    """Select first and last index of each panel, matching verified_generation."""
    indices: List[int] = []
    for panel in sorted({row["panel"] for row in tasks}):
        panel_indices = [i for i, row in enumerate(tasks) if row["panel"] == panel]
        if panel_indices:
            indices.extend([panel_indices[0], panel_indices[-1]])
    return sorted(set(indices))


def choose_initial_batch_size(
    address_limit_bytes: Optional[int],
    virtual_bytes: Optional[int],
    max_batch: int = 4,
) -> int:
    """Pick a memory-safe starting CPU batch size inside RLIMIT_AS."""
    capped = max(1, min(int(max_batch), 4))
    if address_limit_bytes is None or virtual_bytes is None:
        return capped
    headroom = int(address_limit_bytes) - int(virtual_bytes)
    if capped >= 4 and headroom >= 900 * MIB:
        return 4
    if capped >= 2 and headroom >= 500 * MIB:
        return 2
    return 1


def candidate_batch_sizes(initial: int) -> List[int]:
    start = max(1, min(int(initial), 4))
    sizes = [bs for bs in (4, 2, 1) if bs <= start]
    return sizes or [1]


def build_chunk_plan(order: Sequence[int], chunk_size: int = 16) -> List[List[int]]:
    size = max(1, int(chunk_size))
    return [list(order[i : i + size]) for i in range(0, len(order), size)]


def _safe_decimal(value: Any) -> Optional[Decimal]:
    if value is None:
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None


def parse_expected(value: Any) -> Optional[Decimal]:
    """Parse bare numeric ground-truth strings (e.g. '1', '12.5') matching score_pairs."""
    if value is None:
        return None
    text = str(value).strip()
    if text.startswith("ANSWER:"):
        text = text.split(":", 1)[1].strip()
    try:
        return Decimal(text)
    except (InvalidOperation, ValueError):
        return None


def summarize_output_diagnostics(
    tasks: Sequence[Dict[str, Any]],
    outputs: Sequence[Dict[str, Any]],
    *,
    stop_eos_id: Optional[int],
    stop_end_id: Optional[int],
    max_new_tokens: int,
    numeric_answer_fn: Callable[[str], Any],
) -> Dict[str, Any]:
    """Aggregate strictly sanitized counts/hashes; never emit raw prompts, text, or token IDs."""
    if len(tasks) != len(outputs):
        raise ValueError("diagnostics_length_mismatch")
    total = len(tasks)
    parsed_count = 0
    exact_correct = 0
    empty_count = 0
    stopped_eos_count = 0
    stopped_end_count = 0
    hit_max_tokens_count = 0
    contains_answer_label_count = 0
    contains_answer_casefold_count = 0
    contains_digit_count = 0
    non_ascii_count = 0
    replacement_char_count = 0
    predicted_0_count = 0
    predicted_1_count = 0
    predicted_negative_count = 0
    predicted_other_count = 0
    sum_len = 0
    min_len: Optional[int] = None
    max_len: Optional[int] = None
    output_hash_counts: Counter[str] = Counter()
    per_panel: Dict[str, Dict[str, Any]] = {}
    per_family: Dict[str, Dict[str, Any]] = {}

    for task, output in zip(tasks, outputs):
        gen_ids = list(output.get("generated_ids", []))
        gen_text = str(output.get("generated_text", ""))
        length = len(gen_ids)
        sum_len += length
        min_len = length if min_len is None else min(min_len, length)
        max_len = length if max_len is None else max(max_len, length)
        if length == 0:
            empty_count += 1
        last_id = gen_ids[-1] if gen_ids else None
        stopped_eos = stop_eos_id is not None and last_id == stop_eos_id
        stopped_end = stop_end_id is not None and last_id == stop_end_id
        stopped_early = bool(stopped_eos or stopped_end)
        if stopped_eos:
            stopped_eos_count += 1
        if stopped_end:
            stopped_end_count += 1
        if not stopped_early and length >= max_new_tokens:
            hit_max_tokens_count += 1

        has_label = "ANSWER:" in gen_text
        if has_label:
            contains_answer_label_count += 1
        if "answer" in gen_text.lower():
            contains_answer_casefold_count += 1
        if re.search(r"\d", gen_text):
            contains_digit_count += 1
        if any(ord(ch) > 127 for ch in gen_text):
            non_ascii_count += 1
        if "\ufffd" in gen_text:
            replacement_char_count += 1

        predicted = numeric_answer_fn(gen_text)
        expected = parse_expected(task["expected"])
        is_parsed = predicted is not None
        is_exact = bool(is_parsed and expected is not None and predicted == expected)
        if is_parsed:
            parsed_count += 1
            pred_dec = _safe_decimal(predicted)
            if pred_dec == Decimal(0):
                predicted_0_count += 1
            elif pred_dec == Decimal(1):
                predicted_1_count += 1
            elif pred_dec is not None and pred_dec < 0:
                predicted_negative_count += 1
            else:
                predicted_other_count += 1
        if is_exact:
            exact_correct += 1

        out_hash = canonical_hash(gen_ids)[:16]
        output_hash_counts[out_hash] += 1

        panel = str(task["panel"])
        p_row = per_panel.setdefault(
            panel,
            {
                "tested": 0,
                "parsed": 0,
                "exact_correct": 0,
                "contains_answer_label": 0,
                "stopped_early": 0,
                "sum_len": 0,
                "min_len": None,
                "max_len": None,
            },
        )
        p_row["tested"] += 1
        p_row["parsed"] += int(is_parsed)
        p_row["exact_correct"] += int(is_exact)
        p_row["contains_answer_label"] += int(has_label)
        p_row["stopped_early"] += int(stopped_early)
        p_row["sum_len"] += length
        p_row["min_len"] = length if p_row["min_len"] is None else min(p_row["min_len"], length)
        p_row["max_len"] = length if p_row["max_len"] is None else max(p_row["max_len"], length)

        family = str(task["family"])
        f_row = per_family.setdefault(
            family,
            {
                "tested": 0,
                "parsed": 0,
                "exact_correct": 0,
                "contains_answer_label": 0,
                "predicted_0": 0,
                "predicted_1": 0,
            },
        )
        f_row["tested"] += 1
        f_row["parsed"] += int(is_parsed)
        f_row["exact_correct"] += int(is_exact)
        f_row["contains_answer_label"] += int(has_label)
        if is_parsed:
            pred_dec = _safe_decimal(predicted)
            if pred_dec == Decimal(0):
                f_row["predicted_0"] += 1
            elif pred_dec == Decimal(1):
                f_row["predicted_1"] += 1

    for p_row in per_panel.values():
        p_row["mean_len"] = round(p_row["sum_len"] / max(p_row["tested"], 1), 3)

    return {
        "total": total,
        "parsed_count": parsed_count,
        "exact_correct": exact_correct,
        "empty_count": empty_count,
        "stopped_eos_count": stopped_eos_count,
        "stopped_end_count": stopped_end_count,
        "hit_max_tokens_count": hit_max_tokens_count,
        "contains_answer_label_count": contains_answer_label_count,
        "contains_answer_casefold_count": contains_answer_casefold_count,
        "contains_digit_count": contains_digit_count,
        "non_ascii_count": non_ascii_count,
        "replacement_char_count": replacement_char_count,
        "predicted_0_count": predicted_0_count,
        "predicted_1_count": predicted_1_count,
        "predicted_negative_count": predicted_negative_count,
        "predicted_other_count": predicted_other_count,
        "sum_generated_tokens": sum_len,
        "mean_generated_tokens": round(sum_len / max(total, 1), 3),
        "min_generated_tokens": 0 if min_len is None else min_len,
        "max_generated_tokens": 0 if max_len is None else max_len,
        "distinct_output_hashes": len(output_hash_counts),
        "top_output_hash_count": max(output_hash_counts.values()) if output_hash_counts else 0,
        "output_hash_counts": dict(output_hash_counts),
        "per_panel": per_panel,
        "per_family": per_family,
    }


def merge_chunk_diagnostics(chunks: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Combine chunk-level sanitized diagnostics identically to a contiguous run."""
    scalar_sums = (
        "total",
        "parsed_count",
        "exact_correct",
        "empty_count",
        "stopped_eos_count",
        "stopped_end_count",
        "hit_max_tokens_count",
        "contains_answer_label_count",
        "contains_answer_casefold_count",
        "contains_digit_count",
        "non_ascii_count",
        "replacement_char_count",
        "predicted_0_count",
        "predicted_1_count",
        "predicted_negative_count",
        "predicted_other_count",
        "sum_generated_tokens",
    )
    merged: Dict[str, Any] = {key: 0 for key in scalar_sums}
    min_len: Optional[int] = None
    max_len: Optional[int] = None
    hash_counts: Counter[str] = Counter()
    per_panel: Dict[str, Dict[str, Any]] = {}
    per_family: Dict[str, Dict[str, Any]] = {}

    for chunk in chunks:
        if not chunk:
            continue
        for key in scalar_sums:
            merged[key] += int(chunk.get(key, 0))
        if chunk.get("total", 0) > 0:
            c_min = int(chunk.get("min_generated_tokens", 0))
            c_max = int(chunk.get("max_generated_tokens", 0))
            min_len = c_min if min_len is None else min(min_len, c_min)
            max_len = c_max if max_len is None else max(max_len, c_max)
        for h, cnt in (chunk.get("output_hash_counts") or {}).items():
            hash_counts[str(h)] += int(cnt)
        for panel, row in (chunk.get("per_panel") or {}).items():
            dst = per_panel.setdefault(
                panel,
                {
                    "tested": 0,
                    "parsed": 0,
                    "exact_correct": 0,
                    "contains_answer_label": 0,
                    "stopped_early": 0,
                    "sum_len": 0,
                    "min_len": None,
                    "max_len": None,
                },
            )
            for k in ("tested", "parsed", "exact_correct", "contains_answer_label", "stopped_early", "sum_len"):
                dst[k] += int(row.get(k, 0))
            if row.get("tested", 0) > 0:
                r_min = int(row.get("min_len", 0))
                r_max = int(row.get("max_len", 0))
                dst["min_len"] = r_min if dst["min_len"] is None else min(dst["min_len"], r_min)
                dst["max_len"] = r_max if dst["max_len"] is None else max(dst["max_len"], r_max)
        for family, row in (chunk.get("per_family") or {}).items():
            dst = per_family.setdefault(
                family,
                {
                    "tested": 0,
                    "parsed": 0,
                    "exact_correct": 0,
                    "contains_answer_label": 0,
                    "predicted_0": 0,
                    "predicted_1": 0,
                },
            )
            for k in dst:
                dst[k] += int(row.get(k, 0))

    for row in per_panel.values():
        row["mean_len"] = round(row["sum_len"] / max(row["tested"], 1), 3)

    merged["mean_generated_tokens"] = round(
        merged["sum_generated_tokens"] / max(merged["total"], 1), 3
    )
    merged["min_generated_tokens"] = 0 if min_len is None else min_len
    merged["max_generated_tokens"] = 0 if max_len is None else max_len
    merged["distinct_output_hashes"] = len(hash_counts)
    merged["top_output_hash_count"] = max(hash_counts.values()) if hash_counts else 0
    merged["per_panel"] = per_panel
    merged["per_family"] = per_family
    return merged


def compact_diagnostics_for_receipt(merged: Dict[str, Any]) -> Dict[str, Any]:
    """Strip intermediate hash frequency map before publishing to public dashboard/receipt."""
    return {k: v for k, v in merged.items() if k != "output_hash_counts"}


def compare_state_digests(
    streamed_entries: Sequence[Tuple[Any, ...]],
    expanded_entries: Sequence[Tuple[Any, ...]],
) -> Dict[str, Any]:
    """Compare ordered (shape, dtype, is_finite, sha256) tuples without tensor names."""
    count_s = len(streamed_entries)
    count_e = len(expanded_entries)
    limit = min(count_s, count_e)
    exact = 0
    shape_or_dtype_mismatch = 0
    value_mismatch = 0
    finite_mismatch = 0
    for i in range(limit):
        s_shape, s_dtype, s_fin, s_sha = streamed_entries[i]
        e_shape, e_dtype, e_fin, e_sha = expanded_entries[i]
        if s_shape != e_shape or s_dtype != e_dtype:
            shape_or_dtype_mismatch += 1
        else:
            if s_fin != e_fin:
                finite_mismatch += 1
            if s_sha == e_sha:
                exact += 1
            else:
                value_mismatch += 1
    return {
        "state_tensor_count_streamed": count_s,
        "state_tensor_count_expanded": count_e,
        "state_counts_match": count_s == count_e,
        "state_exact_match_count": exact,
        "state_shape_or_dtype_mismatch_count": shape_or_dtype_mismatch,
        "state_value_mismatch_count": value_mismatch,
        "state_finite_mismatch_count": finite_mismatch,
        "state_all_exact": (
            count_s == count_e
            and exact == count_s
            and shape_or_dtype_mismatch == 0
            and value_mismatch == 0
        ),
    }


def validate_progress(
    progress: Any,
    *,
    release_id: int,
    panel_sha256: str,
    script_sha256: str,
    max_resume_attempts: int = MAX_RESUME_ATTEMPTS,
    total_tasks: int = TOTAL_PANEL_TASKS,
) -> bool:
    """Strictly validate resumable H-003 progress against exact release, panel, and code."""
    if not isinstance(progress, dict):
        return False
    if progress.get("schema") != PROGRESS_SCHEMA:
        return False
    if progress.get("status") != "PARTIAL_PROGRESS_SAVED":
        return False
    if progress.get("stage") != "H-003":
        return False
    if progress.get("release_id") != release_id:
        return False
    if progress.get("panel_sha256") != panel_sha256:
        return False
    if progress.get("script_sha256") != script_sha256:
        return False
    if progress.get("tested") != total_tasks:
        return False
    chunk_size = progress.get("chunk_size")
    cursor = progress.get("resume_cursor")
    completed = progress.get("completed_count")
    attempts = progress.get("resume_attempts")
    chunks = progress.get("chunks")
    if not all(type(x) is int for x in (chunk_size, cursor, completed, attempts)):
        return False
    if not (1 <= chunk_size <= total_tasks):
        return False
    if not (0 < completed < total_tasks):
        return False
    if not (0 <= attempts < max_resume_attempts):
        return False
    if not isinstance(chunks, list) or len(chunks) != cursor:
        return False
    if sum(int(c.get("total", 0)) for c in chunks if isinstance(c, dict)) != completed:
        return False
    return True


def new_progress_state(
    *,
    release_id: int,
    panel_sha256: str,
    script_sha256: str,
    chunk_size: int,
    total_tasks: int = TOTAL_PANEL_TASKS,
) -> Dict[str, Any]:
    return {
        "schema": PROGRESS_SCHEMA,
        "status": "PARTIAL_PROGRESS_SAVED",
        "stage": "H-003",
        "release_id": release_id,
        "panel_sha256": panel_sha256,
        "script_sha256": script_sha256,
        "chunk_size": int(chunk_size),
        "tested": int(total_tasks),
        "resume_cursor": 0,
        "completed_count": 0,
        "resume_attempts": 0,
        "parity_checks_completed": 0,
        "batch_sizes_used": [],
        "batch_parity_fallbacks": [],
        "chunks": [],
        "matched_restore_comparison": None,
        "inference_seconds_accumulated": 0.0,
        "cpu_seconds_accumulated": 0.0,
        "peak_rss_bytes": 0,
        "last_parent_run_id": "",
        "model_or_data_published": False,
        "checkpoint_writes": 0,
    }


def record_chunk_progress(
    progress: Dict[str, Any],
    *,
    chunk_index: int,
    chunk_diagnostics: Dict[str, Any],
    batch_size: int,
    parity_checks_added: int,
    elapsed_seconds: float,
    cpu_seconds: float,
    peak_rss_bytes: int,
) -> Dict[str, Any]:
    if chunk_index != progress["resume_cursor"]:
        raise ValueError("progress_chunk_order_mismatch")
    progress["chunks"].append(chunk_diagnostics)
    progress["resume_cursor"] = chunk_index + 1
    progress["completed_count"] = int(progress["completed_count"]) + int(chunk_diagnostics["total"])
    if batch_size not in progress["batch_sizes_used"]:
        progress["batch_sizes_used"].append(int(batch_size))
    progress["parity_checks_completed"] = int(progress["parity_checks_completed"]) + int(parity_checks_added)
    progress["inference_seconds_accumulated"] = round(
        float(progress["inference_seconds_accumulated"]) + float(elapsed_seconds), 4
    )
    progress["cpu_seconds_accumulated"] = round(
        float(progress["cpu_seconds_accumulated"]) + float(cpu_seconds), 4
    )
    progress["peak_rss_bytes"] = max(int(progress["peak_rss_bytes"]), int(peak_rss_bytes))
    return progress


def finalize_progress_state(progress: Dict[str, Any], *, parent_run_id: str) -> Dict[str, Any]:
    return {
        "schema": PROGRESS_SCHEMA,
        "status": "COMPLETED",
        "stage": "H-003",
        "release_id": progress["release_id"],
        "panel_sha256": progress["panel_sha256"],
        "script_sha256": progress["script_sha256"],
        "tested": progress["tested"],
        "resume_cursor": progress["resume_cursor"],
        "completed_count": progress["completed_count"],
        "resume_attempts": progress["resume_attempts"],
        "parity_checks_completed": progress["parity_checks_completed"],
        "batch_sizes_used": progress["batch_sizes_used"],
        "last_parent_run_id": str(parent_run_id),
        "model_or_data_published": False,
        "checkpoint_writes": 0,
    }


HYP_PROGRESS_SCHEMA = "vincent-native-v9b-hyp-progress-v1"
HYP_SEEDS = (261213, 261214, 261215)


def validate_hypothesis_progress(
    progress: Any,
    *,
    stage: str,
    release_id: int,
    script_sha256: str,
    max_resume_attempts: int = MAX_RESUME_ATTEMPTS,
) -> bool:
    if not isinstance(progress, dict):
        return False
    if progress.get("schema") != HYP_PROGRESS_SCHEMA:
        return False
    if progress.get("status") != "PARTIAL_PROGRESS_SAVED":
        return False
    if stage not in ("H-004", "H-004-FACTORED", "H-006") or progress.get("stage") != stage:
        return False
    if progress.get("release_id") != release_id:
        return False
    if progress.get("script_sha256") != script_sha256:
        return False
    attempts = progress.get("resume_attempts")
    results = progress.get("results")
    completed = progress.get("completed_count")
    if type(attempts) is not int or not (0 <= attempts < max_resume_attempts):
        return False
    if type(completed) is not int or not isinstance(results, list):
        return False
    if not (0 < len(results) < len(HYP_SEEDS)) or completed != len(results):
        return False
    if type(progress.get("tested")) is not int or progress.get("tested") != len(HYP_SEEDS):
        return False
    if type(progress.get("checkpoint_writes")) is not int or progress.get("checkpoint_writes") != 0:
        return False
    if progress.get("model_or_data_published") is not False:
        return False
    if not str(progress.get("last_parent_run_id", "")).isdigit():
        return False
    expected_seeds = list(HYP_SEEDS[: len(results)])
    if [r.get("seed") if isinstance(r, dict) else None for r in results] != expected_seeds:
        return False
    return True


def new_hypothesis_progress(
    *,
    stage: str,
    release_id: int,
    script_sha256: str,
) -> Dict[str, Any]:
    return {
        "schema": HYP_PROGRESS_SCHEMA,
        "status": "PARTIAL_PROGRESS_SAVED",
        "stage": stage,
        "release_id": release_id,
        "script_sha256": script_sha256,
        "tested": len(HYP_SEEDS),
        "completed_count": 0,
        "resume_attempts": 0,
        "results": [],
        "last_parent_run_id": "",
        "model_or_data_published": False,
        "checkpoint_writes": 0,
    }


def record_hypothesis_seed_progress(
    progress: Dict[str, Any],
    seed_result: Dict[str, Any],
) -> Dict[str, Any]:
    progress["results"].append(seed_result)
    progress["completed_count"] = len(progress["results"])
    return progress


def finalize_hypothesis_progress(
    progress: Dict[str, Any],
    *,
    parent_run_id: str,
) -> Dict[str, Any]:
    return {
        "schema": HYP_PROGRESS_SCHEMA,
        "status": "COMPLETED",
        "stage": progress["stage"],
        "release_id": progress["release_id"],
        "script_sha256": progress["script_sha256"],
        "tested": len(HYP_SEEDS),
        "completed_count": len(progress["results"]),
        "resume_attempts": progress["resume_attempts"],
        "last_parent_run_id": str(parent_run_id),
        "model_or_data_published": False,
        "checkpoint_writes": 0,
    }

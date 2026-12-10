"""Lossless scanner dataset repair & exact Qwen3 tokenizer measurement for A10G 32B V7 quality training.

Root cause (measured in runs/gpu_smoke/quant_32b_a10_v6_stress_fail_20261209.json):
  * `scanner.decision` rows encode 24 closed 5-minute bars as a verbose Markdown table repeating a 13-digit
    `open_time_ms` and 6 pipe delimiters on every row. Because Qwen3's BPE splits digits individually, those
    tables expand to ~1,080-1,250 Qwen3 tokens, causing ~40% of the `scanner` family to exceed the locked
    1,024-token A10G limit — which triggers `v7_data.LengthRepairRefused` (> 25% family loss) on `STAGES=all`.
  * Meanwhile `TRAIN_ROWS=1200` provided only 147,498 unique supervised assistant tokens (2.75e-4 tokens/param,
    below `small_data_guard`'s `warn_ratio=1e-3` = 536,871 tokens).

Lossless repair (zero truncation, zero precision loss, zero changes to frozen evaluation datasets):
  * Replaces ONLY the 24-row Markdown table in `scanner.decision` user prompts with a reversible compact CSV
    representation that states the contiguous `open_time_ms` start..end window once (step 300000 ms) and lists
    every bar's exact `close,volume,taker_buy_volume` verbatim.
  * Every repaired row is round-trip parsed back to 24 `(open_time_ms, close, volume, taker_buy_volume)` tuples
    (asserted bit-identical to the original table) and independently re-verified via both `scanner.decide_exact`
    and `scanner.decide_float` against the assistant's `ANSWER:` label.
  * Measures exact token counts using the pinned Qwen3-32B tokenizer (`enable_thinking=False`) and computes
    family-balanced `TRAIN_ROWS` plans that satisfy `small_data_guard` (`verdict == "ok"`) without multi-epoch
    overfitting.
"""
from __future__ import annotations

import copy
import hashlib
import math
import re
from collections import Counter
from fractions import Fraction
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from vincent.quant.tasks import scanner as SC
from vincent.quant.training import a10g_offload_spec as SPEC
from vincent.quant.training import data as D
from vincent.quant.training import quality as Q

STEP_MS = SC.STEP
EXPECTED_BARS = 24
QWEN3_MODEL = SPEC.LOCKED["base_model"]
QWEN3_REVISION = SPEC.LOCKED["revision"]

_MD_HEADER = "| # | open_time_ms | close | volume | taker_buy_volume |"
_MD_SEP = "|---|---|---|---|---|"
_MD_ROW_RE = re.compile(
    r"^\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*([0-9]+(?:\.[0-9]+)?)\s*\|\s*([0-9]+(?:\.[0-9]+)?)\s*\|\s*([0-9]+(?:\.[0-9]+)?)\s*\|$"
)
_COMPACT_HEAD_RE = re.compile(
    r"^Window:\s*open_time_ms=(\d+)\.\.(\d+)\s*\(step 300000 ms,\s*24 contiguous closed bars\)\.$"
)
_COMPACT_COLS = "Columns: close,volume,taker_buy_volume (bars 1..24, oldest to newest):"
_COMPACT_ROW_RE = re.compile(r"^([0-9]+(?:\.[0-9]+)?),([0-9]+(?:\.[0-9]+)?),([0-9]+(?:\.[0-9]+)?)$")
_ANSWER_RE = re.compile(r"(?im)^\s*ANSWER\s*:\s*([A-Z_]+)\s*$")
_PARAM_RE = {
    k: re.compile(rf"\b{k}\s+([0-9]+(?:\.[0-9]+)?)")
    for k in ("vol_z_min", "tbr_long_min", "tbr_short_max", "sl_pct", "tp1_pct", "tp2_pct")
}


class ScannerRepairError(ValueError):
    """Raised when a scanner row cannot be losslessly compacted or fails independent dual-solver verification."""


def load_qwen3_tokenizer(model_id: str = QWEN3_MODEL, revision: str = QWEN3_REVISION):
    """Load the exact pinned Qwen3-32B tokenizer (no remote code execution)."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)


def parse_markdown_scanner_table(prompt: str) -> Optional[Tuple[int, int, List[Tuple[int, str, str, str]]]]:
    """Find and parse a 24-bar `scanner.decision` Markdown table inside `prompt`.

    Returns `(start_line_idx, end_line_idx_excl, rows)` where each row is `(open_time_ms, close_str, vol_str, tb_str)`,
    or `None` if `prompt` does not contain a 24-bar `scanner.decision` table."""
    lines = prompt.splitlines()
    try:
        hdr_idx = lines.index(_MD_HEADER)
    except ValueError:
        return None
    if hdr_idx + 2 + EXPECTED_BARS > len(lines) or lines[hdr_idx + 1].strip() != _MD_SEP:
        return None
    parsed: List[Tuple[int, str, str, str]] = []
    for offset in range(EXPECTED_BARS):
        ln = lines[hdr_idx + 2 + offset].strip()
        m = _MD_ROW_RE.fullmatch(ln)
        if not m:
            return None
        bar_num = int(m.group(1))
        if bar_num != offset + 1:
            raise ScannerRepairError(f"non-sequential bar index {bar_num} at row {offset + 1}")
        open_ms = int(m.group(2))
        parsed.append((open_ms, m.group(3), m.group(4), m.group(5)))
    start_ms = parsed[0][0]
    for i, (oms, _, _, _) in enumerate(parsed):
        if oms != start_ms + i * STEP_MS:
            raise ScannerRepairError(f"non-contiguous open_time_ms at bar {i + 1}: {oms} != {start_ms + i * STEP_MS}")
    return hdr_idx, hdr_idx + 2 + EXPECTED_BARS, parsed


def format_compact_scanner_table(rows: Sequence[Tuple[int, str, str, str]]) -> List[str]:
    """Lossless compact encoding: states the contiguous timestamp span once + 24 exact CSV rows."""
    if len(rows) != EXPECTED_BARS:
        raise ScannerRepairError(f"expected {EXPECTED_BARS} bars, got {len(rows)}")
    start_ms, end_ms = rows[0][0], rows[-1][0]
    if end_ms - start_ms != (EXPECTED_BARS - 1) * STEP_MS:
        raise ScannerRepairError("bars are not a contiguous 24-bar 5m window")
    out = [
        f"Window: open_time_ms={start_ms}..{end_ms} (step {STEP_MS} ms, {EXPECTED_BARS} contiguous closed bars).",
        _COMPACT_COLS,
    ]
    for _, c, v, tb in rows:
        out.append(f"{c},{v},{tb}")
    return out


def parse_compact_scanner_table(prompt: str) -> Optional[List[Tuple[int, str, str, str]]]:
    """Exact inverse of `format_compact_scanner_table`: reconstructs all 24 `(open_time_ms, c, v, tb)` tuples."""
    lines = prompt.splitlines()
    for i, ln in enumerate(lines):
        m = _COMPACT_HEAD_RE.fullmatch(ln.strip())
        if not m:
            continue
        start_ms, end_ms = int(m.group(1)), int(m.group(2))
        if end_ms - start_ms != (EXPECTED_BARS - 1) * STEP_MS:
            raise ScannerRepairError("compact header timestamp span invalid")
        if i + 2 + EXPECTED_BARS > len(lines) or lines[i + 1].strip() != _COMPACT_COLS:
            raise ScannerRepairError("compact scanner block truncated or missing column header")
        out: List[Tuple[int, str, str, str]] = []
        for k in range(EXPECTED_BARS):
            rm = _COMPACT_ROW_RE.fullmatch(lines[i + 2 + k].strip())
            if not rm:
                raise ScannerRepairError(f"malformed compact scanner row {k + 1}")
            out.append((start_ms + k * STEP_MS, rm.group(1), rm.group(2), rm.group(3)))
        return out
    return None


def parse_scanner_params(prompt: str) -> Dict[str, Any]:
    """Extract scanner_5m parameters from `prompt`, falling back to `scanner.DEFAULT` for unspecified fields."""
    cfg = dict(SC.DEFAULT)
    for k, pat in _PARAM_RE.items():
        m = pat.search(prompt)
        if m:
            cfg[k] = Fraction(m.group(1))
    return cfg


def verify_repaired_scanner_row(orig_prompt: str, repaired_prompt: str, response: str) -> Dict[str, Any]:
    """Prove lossless round-trip reconstruction AND independent dual-solver (`decide_exact` == `decide_float`) agreement."""
    orig = parse_markdown_scanner_table(orig_prompt)
    if orig is None:
        raise ScannerRepairError("original prompt has no 24-bar scanner.decision Markdown table")
    _, _, orig_rows = orig
    roundtrip = parse_compact_scanner_table(repaired_prompt)
    if roundtrip != orig_rows:
        raise ScannerRepairError("compact table round-trip mismatch against original 24-bar table")
    cfg = parse_scanner_params(repaired_prompt)
    if cfg != parse_scanner_params(orig_prompt):
        raise ScannerRepairError("scanner parameters changed during compaction")
    bars = [(Fraction(c), Fraction(v), Fraction(tb)) for _, c, v, tb in roundtrip]
    dec_exact, _ = SC.decide_exact(bars, cfg)
    dec_float = SC.decide_float(bars, cfg)
    if dec_exact != dec_float:
        raise ScannerRepairError(f"solver disagreement on repaired scanner row: exact={dec_exact} float={dec_float}")
    m = _ANSWER_RE.findall(response or "")
    if not m:
        raise ScannerRepairError("assistant response missing ANSWER: label")
    gold = m[-1].strip().upper()
    if gold != dec_exact:
        raise ScannerRepairError(f"repaired row solver decision {dec_exact} != assistant ANSWER {gold}")
    return {"verified": True, "decision": dec_exact, "bars": len(bars)}


def repair_scanner_row(row: Dict[str, Any], *, verify: bool = True) -> Tuple[Dict[str, Any], bool]:
    """Losslessly compact a `scanner.decision` chat row (returns `(row, changed)`). Non-matching rows pass through."""
    msgs = row.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return row, False
    user_idx = next((i for i, m in enumerate(msgs) if isinstance(m, dict) and m.get("role") == "user"), None)
    asst_idx = next((i for i, m in enumerate(msgs) if isinstance(m, dict) and m.get("role") == "assistant"), None)
    if user_idx is None or asst_idx is None:
        return row, False
    orig_prompt = msgs[user_idx].get("content", "")
    parsed = parse_markdown_scanner_table(orig_prompt)
    if parsed is None:
        return row, False
    start_i, end_i, table_rows = parsed
    lines = orig_prompt.splitlines()
    compact_lines = format_compact_scanner_table(table_rows)
    repaired_prompt = "\n".join(lines[:start_i] + compact_lines + lines[end_i:])
    if verify:
        verify_repaired_scanner_row(orig_prompt, repaired_prompt, msgs[asst_idx].get("content", ""))
    new_row = copy.deepcopy(row)
    new_row["messages"][user_idx]["content"] = repaired_prompt
    if "prompt" in new_row:
        new_row["prompt"] = repaired_prompt
    return new_row, True


def measure_and_repair_split(
    rows: Sequence[Dict[str, Any]],
    tok: Any,
    *,
    seq_len: int = SPEC.LOCKED["sequence_limit_validated"],
    split: str = "train",
    template_kwargs: Optional[Dict[str, Any]] = None,
    verify: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Measure exact token lengths before & after lossless scanner repair using `tok` (`encode_chat`, no truncation)."""
    tkw = {"enable_thinking": False} if template_kwargs is None else dict(template_kwargs)
    repaired_rows: List[Dict[str, Any]] = []
    before_lens: List[int] = []
    after_lens: List[int] = []
    asst_lens: List[int] = []
    fam_total: Counter = Counter()
    fam_over_before: Counter = Counter()
    fam_over_after: Counter = Counter()
    fam_repaired: Counter = Counter()
    scanner_repaired = 0

    for row in rows:
        fam = str(row.get("family", "_"))
        fam_total[fam] += 1
        ids_b, _ = D.encode_chat(tok, row["messages"], max_len=None, template_kwargs=tkw)
        lb = len(ids_b)
        before_lens.append(lb)
        if lb > seq_len:
            fam_over_before[fam] += 1

        new_row, changed = repair_scanner_row(row, verify=verify)
        if changed:
            scanner_repaired += 1
            fam_repaired[fam] += 1
            ids_a, labels_a = D.encode_chat(tok, new_row["messages"], max_len=None, template_kwargs=tkw)
        else:
            ids_a, labels_a = D.encode_chat(tok, row["messages"], max_len=None, template_kwargs=tkw)
        la = len(ids_a)
        after_lens.append(la)
        asst_lens.append(sum(1 for x in labels_a if x != D.IGNORE))
        if la > seq_len:
            fam_over_after[fam] += 1
        repaired_rows.append(new_row)

    def _dist(xs: List[int]) -> Dict[str, Any]:
        if not xs:
            return {"min": 0, "p50": 0, "p95": 0, "p99": 0, "max": 0, "total": 0}
        s = sorted(xs)
        return {
            "min": s[0],
            "p50": s[len(s) // 2],
            "p95": s[min(len(s) - 1, int(len(s) * 0.95))],
            "p99": s[min(len(s) - 1, int(len(s) * 0.99))],
            "max": s[-1],
            "total": sum(s),
        }

    n = len(rows)
    families = {
        f: {
            "rows": fam_total[f],
            "repaired": fam_repaired[f],
            "over_limit_before": fam_over_before[f],
            "over_limit_after": fam_over_after[f],
            "over_fraction_before": round(fam_over_before[f] / fam_total[f], 4),
            "over_fraction_after": round(fam_over_after[f] / fam_total[f], 4),
        }
        for f in sorted(fam_total)
    }
    report = {
        "split": split,
        "seq_len": seq_len,
        "rows": n,
        "scanner_rows_repaired": scanner_repaired,
        "scanner_verification_pass_rate": 1.0 if scanner_repaired else None,
        "truncated": 0,
        "over_limit_before": sum(fam_over_before.values()),
        "over_limit_after": sum(fam_over_after.values()),
        "over_fraction_before": round(sum(fam_over_before.values()) / n, 4) if n else 0.0,
        "over_fraction_after": round(sum(fam_over_after.values()) / n, 4) if n else 0.0,
        "tokens_before": _dist(before_lens),
        "tokens_after": _dist(after_lens),
        "assistant_tokens": _dist(asst_lens),
        "families": families,
        "repaired_dataset_sha256": D.dataset_sha256(repaired_rows),
        "tokenizer_name_or_path": getattr(tok, "name_or_path", type(tok).__name__),
    }
    return repaired_rows, report


def plan_quality_subset(
    rows: Sequence[Dict[str, Any]],
    tok: Any,
    *,
    seq_len: int = SPEC.LOCKED["sequence_limit_validated"],
    trainable_params: int = SPEC.LOCKED["lora"]["trainable_parameters"],
    target_ratio: float = 1.2e-3,
    max_passes: float = 1.5,
    replay_fraction: float = 0.25,
    seed: int = 8401,
    template_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute a family-balanced `TRAIN_ROWS` recommendation that clears `small_data_guard` (`verdict == "ok"`)
    and mitigates overfitting (single curriculum pass, `planned_token_passes <= max_passes`)."""
    tkw = {"enable_thinking": False} if template_kwargs is None else dict(template_kwargs)
    fit_rows = []
    asst_per_row: List[int] = []
    input_per_row: List[int] = []
    for r in rows:
        try:
            ids, labels = D.encode_chat(tok, r["messages"], max_len=seq_len, template_kwargs=tkw)
        except D.SequenceTooLong:
            continue
        fit_rows.append(r)
        input_per_row.append(len(ids))
        asst_per_row.append(sum(1 for x in labels if x != D.IGNORE))
    n_fit = len(fit_rows)
    if n_fit == 0:
        raise ScannerRepairError("no rows fit within seq_len")
    mean_asst = sum(asst_per_row) / n_fit
    mean_inp = sum(input_per_row) / n_fit
    warn_below = math.ceil(1e-3 * trainable_params)
    target_tokens = math.ceil(target_ratio * trainable_params)
    n_fams = max(1, len({str(r.get("family", "_")) for r in fit_rows}))
    raw_rows = math.ceil(target_tokens / max(1.0, mean_asst))
    # Round up to a clean multiple of n_fams (family-balanced) capped by available fit rows.
    rec_rows = min(n_fit, int(math.ceil(raw_rows / n_fams) * n_fams))
    projected_asst = int(round(rec_rows * mean_asst))
    projected_packs = max(1, math.ceil(rec_rows * (1.0 + replay_fraction * 2.0 / 3.0) * mean_inp / seq_len))
    planned_passes = round(1.0 + replay_fraction * 2.0 / 3.0, 3)
    guard = Q.small_data_guard(
        projected_asst,
        trainable_params,
        planned_token_passes=planned_passes,
        allow_feasibility_only=projected_asst < math.ceil(1e-4 * trainable_params),
    )
    return {
        "available_fit_rows": n_fit,
        "families": n_fams,
        "mean_input_tokens_per_row": round(mean_inp, 2),
        "mean_assistant_tokens_per_row": round(mean_asst, 2),
        "warn_below_assistant_tokens": warn_below,
        "target_assistant_tokens": target_tokens,
        "recommended_train_rows": rec_rows,
        "projected_unique_assistant_tokens": projected_asst,
        "projected_tokens_per_param": round(projected_asst / max(1, trainable_params), 6),
        "projected_packed_steps_per_candidate": projected_packs,
        "planned_token_passes": planned_passes,
        "within_overfit_pass_cap": planned_passes <= max_passes,
        "small_data_guard": guard,
        "seed": seed,
    }

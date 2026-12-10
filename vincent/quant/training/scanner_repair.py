"""Lossless scanner dataset repair & exact Qwen3 tokenizer measurement for A10G 32B V7 quality training.

Root cause (measured in runs/gpu_smoke/quant_32b_a10_v6_stress_fail_20261209.json):
  * `scanner.decision` rows encode 24 closed 5-minute bars as a verbose Markdown table repeating a 13-digit
    `open_time_ms` and 6 pipe delimiters on every row. Because Qwen3's BPE splits digits individually, those
    tables expand to ~1,080-1,600+ Qwen3 tokens, causing ~40% of the `scanner` family to exceed the locked
    1,024-token A10G limit — which triggers `v7_data.LengthRepairRefused` (> 25% family loss) on `STAGES=all`.
  * Even a 24-row `close,volume,taker_buy_volume` CSV still leaves 79/91 real validation `scanner.decision`
    rows over 1,024 tokens under digit-splitting tokenization, because 46 of those 72 decimal numbers (bars
    1..23 `close` and `taker_buy_volume`) are never used by `scanner_5m` (`decide_exact`/`decide_float` use
    only prior 23 volumes + bar 24's `close`, `volume`, and `taker_buy_volume`).
  * Meanwhile `TRAIN_ROWS=1200` provided only 147,498 unique supervised assistant tokens (2.75e-4 tokens/param,
    below `small_data_guard`'s `warn_ratio=1e-3` = 536,871 tokens).

Decision-lossless repair (zero truncation, zero precision loss, zero changes to frozen evaluation datasets):
  * Replaces ONLY the 24-row Markdown table in `scanner.decision` user prompts with a compact 3-line block:
    1) contiguous 24-bar 5m timestamp window start (`open_time_ms=<start>`, step 300000ms),
    2) exact comma-separated `Prior 23 volumes` (bars 1..23, oldest to newest) verbatim,
    3) exact `Bar 24: close=..., volume=..., taker_buy_volume=...` verbatim.
  * Every repaired row is round-trip parsed and verified string-for-string on all 24 timestamps, all 24
    volumes, and bar 24's `(close, volume, taker_buy_volume)`, and independently re-verified via both
    `scanner.decide_exact` (including full `info` statistics) and `scanner.decide_float` against the original
    24-bar table and the assistant's `ANSWER:` label.
  * Measures exact token counts using the pinned Qwen3-32B tokenizer (`enable_thinking=False`) and computes
    family-balanced `TRAIN_ROWS` plans that satisfy `small_data_guard` (`verdict == "ok"`) without multi-epoch
    overfitting.
"""
from __future__ import annotations

import copy
import math
import re
from collections import Counter
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

from vincent.quant.tasks import scanner as SC
from vincent.quant.training import a10g_offload_spec as SPEC
from vincent.quant.training import data as D
from vincent.quant.training import quality as Q

STEP_MS = SC.STEP
EXPECTED_BARS = 24
QWEN3_MODEL = SPEC.LOCKED["base_model"]
QWEN3_REVISION = SPEC.LOCKED["revision"]

_NUM_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)?$")
_MD_HEADER = "| # | open_time_ms | close | volume | taker_buy_volume |"
_MD_SEP = "|---|---|---|---|---|"
_MD_ROW_RE = re.compile(
    r"^\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*([0-9]+(?:\.[0-9]+)?)\s*\|\s*([0-9]+(?:\.[0-9]+)?)\s*\|\s*([0-9]+(?:\.[0-9]+)?)\s*\|$"
)
_COMPACT_HEAD_RE = re.compile(
    r"^Window:\s*open_time_ms=(\d+)\s*\(24x5m,\s*step 300000ms\)\.$"
)
_COMPACT_VOLS_RE = re.compile(r"^Prior 23 volumes:\s*([0-9.,]+)$")
_COMPACT_LAST_RE = re.compile(
    r"^Bar 24:\s*close=([0-9]+(?:\.[0-9]+)?),\s*volume=([0-9]+(?:\.[0-9]+)?),\s*taker_buy_volume=([0-9]+(?:\.[0-9]+)?)$"
)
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
    """Decision-lossless compact encoding: contiguous timestamp window + exact prior 23 volumes + exact bar 24."""
    if len(rows) != EXPECTED_BARS:
        raise ScannerRepairError(f"expected {EXPECTED_BARS} bars, got {len(rows)}")
    start_ms, end_ms = rows[0][0], rows[-1][0]
    if end_ms - start_ms != (EXPECTED_BARS - 1) * STEP_MS:
        raise ScannerRepairError("bars are not a contiguous 24-bar 5m window")
    prior_vols = ",".join(v for _, _, v, _ in rows[:-1])
    _, last_c, last_v, last_tb = rows[-1]
    return [
        f"Window: open_time_ms={start_ms} ({EXPECTED_BARS}x5m, step {STEP_MS}ms).",
        f"Prior 23 volumes: {prior_vols}",
        f"Bar 24: close={last_c}, volume={last_v}, taker_buy_volume={last_tb}",
    ]


def parse_compact_scanner_table(prompt: str) -> Optional[List[Tuple[int, str, str, str]]]:
    """Exact inverse of `format_compact_scanner_table`: reconstructs all 24 `(open_time_ms, c, v, tb)` tuples
    (with empty strings for unused prior-bar `close` and `taker_buy_volume` fields)."""
    lines = prompt.splitlines()
    for i, ln in enumerate(lines):
        m = _COMPACT_HEAD_RE.fullmatch(ln.strip())
        if not m:
            continue
        start_ms = int(m.group(1))
        if i + 2 >= len(lines):
            raise ScannerRepairError("compact scanner block truncated")
        vm = _COMPACT_VOLS_RE.fullmatch(lines[i + 1].strip())
        if not vm:
            raise ScannerRepairError("malformed compact prior-volumes line")
        vols = vm.group(1).split(",")
        if len(vols) != EXPECTED_BARS - 1 or not all(_NUM_RE.fullmatch(v) for v in vols):
            raise ScannerRepairError(f"expected {EXPECTED_BARS - 1} numeric prior volumes, got {len(vols)}")
        lm = _COMPACT_LAST_RE.fullmatch(lines[i + 2].strip())
        if not lm:
            raise ScannerRepairError("malformed compact bar-24 line")
        out: List[Tuple[int, str, str, str]] = [
            (start_ms + k * STEP_MS, "", v, "") for k, v in enumerate(vols)
        ]
        out.append((start_ms + (EXPECTED_BARS - 1) * STEP_MS, lm.group(1), lm.group(2), lm.group(3)))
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
    """Prove exact round-trip of all decision-relevant fields AND independent dual-solver agreement."""
    orig = parse_markdown_scanner_table(orig_prompt)
    if orig is None:
        raise ScannerRepairError("original prompt has no 24-bar scanner.decision Markdown table")
    _, _, orig_rows = orig
    roundtrip = parse_compact_scanner_table(repaired_prompt)
    if roundtrip is None or len(roundtrip) != EXPECTED_BARS:
        raise ScannerRepairError("compact table round-trip parse failed")
    if any(rt[0] != og[0] or rt[2] != og[2] for rt, og in zip(roundtrip, orig_rows)):
        raise ScannerRepairError("compact table timestamp or volume mismatch against original 24-bar table")
    if roundtrip[-1] != orig_rows[-1]:
        raise ScannerRepairError("compact table bar-24 mismatch against original 24-bar table")
    cfg = parse_scanner_params(repaired_prompt)
    if cfg != parse_scanner_params(orig_prompt):
        raise ScannerRepairError("scanner parameters changed during compaction")
    orig_bars = [(Fraction(c), Fraction(v), Fraction(tb)) for _, c, v, tb in orig_rows]
    compact_bars = [(Fraction(c or "0"), Fraction(v), Fraction(tb or "0")) for _, c, v, tb in roundtrip]
    dec_orig, info_orig = SC.decide_exact(orig_bars, cfg)
    dec_exact, info_compact = SC.decide_exact(compact_bars, cfg)
    if dec_exact != dec_orig or info_compact != info_orig:
        raise ScannerRepairError("compact representation changed exact scanner statistics or decision")
    dec_float = SC.decide_float(compact_bars, cfg)
    dec_float_orig = SC.decide_float(orig_bars, cfg)
    if dec_exact != dec_float or dec_float != dec_float_orig:
        raise ScannerRepairError(f"solver disagreement on repaired scanner row: exact={dec_exact} float={dec_float}")
    m = _ANSWER_RE.findall(response or "")
    if not m:
        raise ScannerRepairError("assistant response missing ANSWER: label")
    gold = m[-1].strip().upper()
    if gold != dec_exact:
        raise ScannerRepairError(f"repaired row solver decision {dec_exact} != assistant ANSWER {gold}")
    return {"verified": True, "decision": dec_exact, "bars": len(compact_bars)}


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

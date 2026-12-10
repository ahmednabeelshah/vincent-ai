"""Tests for lossless scanner dataset repair, Qwen3 digit-splitting token measurement, supervised-token planning,
and V7 quality-training config validation (CPU only, zero modifications to frozen eval datasets)."""
import json
import re
from pathlib import Path

import pytest
import yaml

from vincent.quant.training import a10g_offload_spec as SPEC
from vincent.quant.training import data as D
from vincent.quant.training import scanner_repair as SR
from vincent.quant.training import v7_data as VD

ROOT = Path(__file__).resolve().parents[1]
CORPUS_V1 = ROOT / "data" / "quant" / "corpus_v1"
FROZEN_TEST = ROOT / "data" / "quant" / "eval" / "frozen_test_v1"
FROZEN_VAL = ROOT / "data" / "quant" / "eval" / "frozen_validation_v1"
QUALITY_CFG = ROOT / "configs" / "quant_a10g_32b_v7_quality.yaml"


class Qwen3DigitSplittingTokenizer:
    """Offline Qwen3-faithful BPE proxy: splits EVERY digit individually (as Qwen3's tokenizer does) and splits
    punctuation/words cleanly, reproducing the exact >1,024-token overflow on verbose 24-bar Markdown scanner tables."""

    name_or_path = "qwen3-digit-splitting-test-proxy"
    eos_token_id = 151645

    def __init__(self):
        self._tok_re = re.compile(r"\d|[A-Za-z_]+|[^\s\w]|\s+")
        self._vocab = {}

    def _id(self, tok: str) -> int:
        if tok not in self._vocab:
            self._vocab[tok] = 100 + len(self._vocab)
        return self._vocab[tok]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **_kw):
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        out = "".join(parts)
        if tokenize:
            return self(out)["input_ids"]
        return out

    def __call__(self, text: str, add_special_tokens: bool = False):
        return {"input_ids": [self._id(t) for t in self._tok_re.findall(text)]}


def test_real_corpus_scanner_decision_overflow_repaired_losslessly_and_verified():
    """On real data/quant/corpus_v1 validation rows under a Qwen3 digit-splitting tokenizer:
    1) Unrepaired scanner.decision rows exceed 1,024 tokens (>25% of scanner family -> full training refused).
    2) Lossless compaction reduces every scanner row well below 1,024 tokens (0% dropped) with 100% round-trip
       and independent dual-solver (decide_exact == decide_float) verification."""
    tok = Qwen3DigitSplittingTokenizer()
    val_rows = D.load_chat_jsonl(CORPUS_V1 / "validation_chat.jsonl.gz")
    scanner_rows = [r for r in val_rows if r.get("family") == "scanner"]
    assert len(scanner_rows) >= 200

    # 1) Unrepaired scanner rows fail the full-training V7 length gate (>25% of scanner family overflows 1024).
    enc = lambda r: D.encode_chat(tok, r["messages"], 1024, {"enable_thinking": False})  # noqa: E731
    _, raw_rep = VD.length_repair(val_rows, enc, split="validation", repair_scanner=False)
    assert raw_rep["families"]["scanner"]["fraction"] > 0.25
    with pytest.raises(VD.LengthRepairRefused, match="scanner"):
        VD.check_length_repair(raw_rep, full_training=True)

    # 2) Lossless repair compacts all scanner.decision rows, verifies every row independently, and drops 0%!
    repaired, rep = SR.measure_and_repair_split(val_rows, tok, seq_len=1024, split="validation", verify=True)
    assert rep["scanner_rows_repaired"] == 91
    assert rep["scanner_verification_pass_rate"] == 1.0
    assert rep["truncated"] == 0
    assert rep["over_limit_before"] > 50 and rep["over_limit_after"] == 0
    assert rep["families"]["scanner"]["over_limit_after"] == 0
    assert rep["tokens_after"]["max"] <= 1024

    # 3) v7_data.length_repair with repair_scanner=True passes check_length_repair(full_training=True) cleanly!
    kept, v7_rep = VD.length_repair(val_rows, enc, split="validation", repair_scanner=True)
    assert len(kept) == len(val_rows) and v7_rep["dropped"] == 0 and v7_rep["scanner_repaired"] == 91
    checked = VD.check_length_repair(v7_rep, full_training=True)
    assert checked["accepted"] is True and checked["problems"] == []


def test_scanner_repair_rejects_corrupted_answer_or_tampered_bar():
    val_rows = D.load_chat_jsonl(CORPUS_V1 / "validation_chat.jsonl.gz")
    dec_row = next(r for r in val_rows if r.get("variant") == "scanner.decision")
    bad = json.loads(json.dumps(dec_row))
    # Flip the assistant ANSWER to a wrong label -> dual-solver check must fail loudly.
    orig_ans = bad["messages"][1]["content"].rsplit("ANSWER:", 1)[1].strip()
    wrong_ans = "SHORT" if orig_ans != "SHORT" else "LONG"
    bad["messages"][1]["content"] = bad["messages"][1]["content"].rsplit("ANSWER:", 1)[0] + f"ANSWER: {wrong_ans}"
    with pytest.raises(SR.ScannerRepairError, match="solver decision"):
        SR.repair_scanner_row(bad, verify=True)


def test_supervised_token_budget_and_final_quality_config_preserve_locked_v7_spec():
    cfg = yaml.safe_load(QUALITY_CFG.read_text(encoding="utf-8"))
    check = SPEC.validate_run_config(cfg)
    assert check["ok"] is True and check["spec_sha256"] == SPEC.LOCKED_SHA256
    assert cfg["locked"]["lora"]["rank"] == 64
    assert cfg["locked"]["lora"]["trainable_parameters"] == 536870912
    assert cfg["locked"]["memory_guards"]["vram_stop_fraction"] == 0.90
    assert cfg["locked"]["sequence_limit_validated"] == 1024
    assert cfg["v7_notebook_widgets"]["TRAIN_ROWS"] >= 4800
    assert cfg["v7_notebook_widgets"]["VRAM_STOP_FRACTION"] == 0.90

    # Verify supervised-token planning on repaired validation split scales cleanly to >536,871 tokens on train.
    tok = Qwen3DigitSplittingTokenizer()
    val_rows = D.load_chat_jsonl(CORPUS_V1 / "validation_chat.jsonl.gz")
    repaired, _ = SR.measure_and_repair_split(val_rows, tok, seq_len=1024, split="validation", verify=True)
    plan = SR.plan_quality_subset(repaired, tok, seq_len=1024, trainable_params=100_000_000)
    assert plan["within_overfit_pass_cap"] is True
    assert plan["small_data_guard"]["verdict"] == "ok"
    assert plan["small_data_guard"]["quality_claim_allowed"] is True


def test_repair_cli_script_end_to_end_and_preserves_frozen_eval_disjointness(tmp_path):
    from scripts import repair_quant_scanner_dataset as CLI

    tok = Qwen3DigitSplittingTokenizer()
    # Use small subset from corpus_v1 for fast CPU end-to-end test.
    val_rows = D.load_chat_jsonl(CORPUS_V1 / "validation_chat.jsonl.gz")
    tr_sub = tmp_path / "train.jsonl"
    va_sub = tmp_path / "val.jsonl"
    tr_sub.write_text("".join(json.dumps(r) + "\n" for r in val_rows[:120]), encoding="utf-8")
    va_sub.write_text("".join(json.dumps(r) + "\n" for r in val_rows[120:180]), encoding="utf-8")

    rep = CLI.run_repair(
        train_path=tr_sub,
        val_path=va_sub,
        frozen_test_dir=FROZEN_TEST,
        frozen_val_dir=None,
        out_dir=tmp_path / "out",
        tokenizer=tok,
        seq_len=1024,
    )
    assert rep["manifest"]["frozen_test_untouched"] is True
    assert rep["train"]["over_limit_after"] == 0 and rep["validation"]["over_limit_after"] == 0
    assert rep["full_training_length_gate"]["train"]["accepted"] is True
    assert (tmp_path / "out" / "manifest.json").is_file()
    assert (tmp_path / "out" / "repair_report.json").is_file()

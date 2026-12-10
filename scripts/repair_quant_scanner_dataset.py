#!/usr/bin/env python3
"""Repair scanner.decision over-length rows in data/quant/corpus_v1 using exact Qwen3-32B tokenization.

Does NOT modify frozen evaluation sets (data/quant/eval/frozen_test_v1, frozen_validation_v1) or committed
corpus_v1 files; writes repaired train/validation chat splits, SHA-256 manifest, and exact Qwen3 measurement
report into `--out` (e.g. runs/quant_v7_repaired).

Usage (on Databricks or any host with cached Qwen/Qwen3-32B tokenizer):
    python scripts/repair_quant_scanner_dataset.py --out runs/quant_v7_repaired
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vincent.quant.tasks import corpus as C  # noqa: E402
from vincent.quant.training import a10g_offload_spec as SPEC  # noqa: E402
from vincent.quant.training import data as D  # noqa: E402
from vincent.quant.training import scanner_repair as SR  # noqa: E402
from vincent.quant.training import v7_data as VD  # noqa: E402


def run_repair(
    *,
    train_path: Path,
    val_path: Path,
    frozen_test_dir: Path,
    frozen_val_dir: Optional[Path],
    out_dir: Path,
    tokenizer: Any,
    seq_len: int = SPEC.LOCKED["sequence_limit_validated"],
) -> Dict[str, Any]:
    train_rows = D.load_chat_jsonl(train_path)
    val_rows = D.load_chat_jsonl(val_path)
    frozen_test = D.rows_from_eval_set(frozen_test_dir)
    frozen_val = D.rows_from_eval_set(frozen_val_dir) if (frozen_val_dir and frozen_val_dir.exists()) else []

    # Check disjointness BEFORE repair against frozen evaluation sets.
    D.assert_disjoint({"train": train_rows, "validation": val_rows, "frozen_test": frozen_test})

    rep_train, train_report = SR.measure_and_repair_split(train_rows, tokenizer, seq_len=seq_len, split="train", verify=True)
    rep_val, val_report = SR.measure_and_repair_split(val_rows, tokenizer, seq_len=seq_len, split="validation", verify=True)

    # Check disjointness AFTER repair as well.
    D.assert_disjoint({"train": rep_train, "validation": rep_val, "frozen_test": frozen_test})
    if frozen_val:
        D.assert_disjoint({"train": rep_train, "frozen_validation": frozen_val})

    # Verify strict full-training length gate passes after repair.
    enc_fn = lambda r: D.encode_chat(tokenizer, r["messages"], seq_len, {"enable_thinking": False})  # noqa: E731
    kept_train, lr_train = VD.length_repair(rep_train, enc_fn, split="train", repair_scanner=False)
    kept_val, lr_val = VD.length_repair(rep_val, enc_fn, split="validation", repair_scanner=False)
    gate_train = VD.check_length_repair(lr_train, full_training=True)
    gate_val = VD.check_length_repair(lr_val, full_training=True)

    subset_plan = SR.plan_quality_subset(kept_train, tokenizer, seq_len=seq_len)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p_train = C.write_jsonl(out_dir / "train_chat.jsonl", kept_train, compress=True)
    p_val = C.write_jsonl(out_dir / "validation_chat.jsonl", kept_val, compress=True)

    files = {
        "train_chat.jsonl.gz": {"rows": len(kept_train), "bytes": p_train.stat().st_size, "sha256": C.sha256_file(p_train)},
        "validation_chat.jsonl.gz": {"rows": len(kept_val), "bytes": p_val.stat().st_size, "sha256": C.sha256_file(p_val)},
    }
    manifest = {
        "schema": "vincent.quant.scanner_repaired_chat/v1",
        "source_train": str(train_path),
        "source_validation": str(val_path),
        "frozen_test_dir": str(frozen_test_dir),
        "frozen_test_untouched": True,
        "seq_len": seq_len,
        "tokenizer": getattr(tokenizer, "name_or_path", type(tokenizer).__name__),
        "files": files,
        "dataset_sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
    }
    report = {
        "manifest": manifest,
        "train": train_report,
        "validation": val_report,
        "full_training_length_gate": {"train": gate_train, "validation": gate_val},
        "quality_subset_plan": subset_plan,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out_dir / "repair_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default=str(ROOT / "data/quant/corpus_v1/train_chat.jsonl.gz"))
    ap.add_argument("--validation", default=str(ROOT / "data/quant/corpus_v1/validation_chat.jsonl.gz"))
    ap.add_argument("--frozen-test", default=str(ROOT / "data/quant/eval/frozen_test_v1"))
    ap.add_argument("--frozen-val", default=str(ROOT / "data/quant/eval/frozen_validation_v1"))
    ap.add_argument("--out", default=str(ROOT / "runs/quant_v7_repaired"))
    ap.add_argument("--tokenizer", default="", help="local tokenizer dir (blank = pinned Qwen/Qwen3-32B)")
    ap.add_argument("--seq-len", type=int, default=SPEC.LOCKED["sequence_limit_validated"])
    a = ap.parse_args(argv)
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=False)
    else:
        tok = SR.load_qwen3_tokenizer()
    rep = run_repair(
        train_path=Path(a.train),
        val_path=Path(a.validation),
        frozen_test_dir=Path(a.frozen_test),
        frozen_val_dir=Path(a.frozen_val) if a.frozen_val else None,
        out_dir=Path(a.out),
        tokenizer=tok,
        seq_len=a.seq_len,
    )
    print(json.dumps({
        "out": a.out,
        "train_over_before": rep["train"]["over_limit_before"],
        "train_over_after": rep["train"]["over_limit_after"],
        "train_scanner_repaired": rep["train"]["scanner_rows_repaired"],
        "val_over_before": rep["validation"]["over_limit_before"],
        "val_over_after": rep["validation"]["over_limit_after"],
        "recommended_train_rows": rep["quality_subset_plan"]["recommended_train_rows"],
        "small_data_verdict": rep["quality_subset_plan"]["small_data_guard"]["verdict"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

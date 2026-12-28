#!/usr/bin/env python3
"""
Convert Jarvis 1M frontier JSONL(.gz) shards into tokenized train/retention JSONL
strictly matching jarvis/trainers/sft_runner.py (_rows contract):
  - {"input_ids": [...], "labels": [...]}
  - 2 <= len(input_ids) <= max_seq_length
  - prompt tokens masked with -100; completion tokens match input_ids
  - disjoint train & retention sets with zero token-sequence overlap
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import random
from pathlib import Path


def iter_records(shards_glob: str):
    for path in sorted(glob.glob(shards_glob)):
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tokenize Jarvis 1M shards for sft_runner.py")
    parser.add_argument("--shards", default="data/frontier/jarvis_1m/shards/jarvis_1m_shard_*.jsonl.gz")
    parser.add_argument("--tokenizer", required=True, help="Local HF tokenizer directory (e.g. /Volumes/.../models/qwen)")
    parser.add_argument("--train-out", required=True, help="Output tokenized_train.jsonl path")
    parser.add_argument("--retention-out", required=True, help="Output tokenized_retention.jsonl path")
    parser.add_argument("--retention-count", type=int, default=2048)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=False)
    vocab_size = len(tok)
    eos = [tok.eos_token_id] if tok.eos_token_id is not None else []

    rng = random.Random(args.seed)
    seen: set[tuple[int, ...]] = set()
    retention_rows: list[dict] = []
    train_count = 0

    Path(args.train_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.retention_out).parent.mkdir(parents=True, exist_ok=True)

    with open(args.train_out, "w", encoding="utf-8") as f_train:
        for rec in iter_records(args.shards):
            prompt_text = f"Domain: {rec['domain']} ({rec['topic']})\nProblem: {rec['prompt']}\nSolution: "
            answer_text = f"{rec['solution']} Final Answer: {rec['answer']}"
            p_ids = tok.encode(prompt_text, add_special_tokens=True)
            a_ids = tok.encode(answer_text, add_special_tokens=False) + eos
            input_ids = (p_ids + a_ids)[: args.max_seq_length]
            labels = ([-100] * len(p_ids) + a_ids)[: args.max_seq_length]
            if not (2 <= len(input_ids) <= args.max_seq_length):
                continue
            if not any(j != -100 for j in labels[1:]):
                continue
            if any(not (0 <= i < vocab_size) for i in input_ids):
                continue
            key = tuple(input_ids)
            if key in seen:
                continue
            seen.add(key)
            row = {"input_ids": input_ids, "labels": labels}
            if len(retention_rows) < args.retention_count and rng.random() < 0.01:
                retention_rows.append(row)
            else:
                f_train.write(json.dumps(row, separators=(",", ":")) + "\n")
                train_count += 1

    with open(args.retention_out, "w", encoding="utf-8") as f_ret:
        for row in retention_rows:
            f_ret.write(json.dumps(row, separators=(",", ":")) + "\n")

    print(f"Wrote {train_count:,} train rows -> {args.train_out}")
    print(f"Wrote {len(retention_rows):,} disjoint retention rows -> {args.retention_out}")


if __name__ == "__main__":
    main()

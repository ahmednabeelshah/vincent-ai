"""Packing vs padding: padding waste on data/corpus/v1 and a MEASURED CPU tokens/s ratio on a tiny random Qwen3.

Two separate kinds of number, labelled in the output:
  corpus_padding   lengths of data/corpus/v1/train.jsonl (prompt + reference) from the repo's token ESTIMATE
                   (vincent.datafactory.corpus.export.estimate_tokens: max(chars/4, words*4/3) + 16 chat tokens); no Qwen
                   tokenizer is available offline, so these are estimated token counts, but the waste % is exact for them.
  cpu_throughput   MEASURED wall-clock of forward+backward (LoRA r8, SDPA) on a tiny random-init Qwen3 on this CPU, same
                   examples processed by padded micro-batches and by FFD-packed rows. Real (non-pad) tokens per second.
                   CPU attention cost and kernel mix differ from an A10G; the ratio indicates direction, not GPU speed-up.

    python scripts/packing_benchmark.py --out docs/results/packing_efficiency.json
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def corpus_lengths(path: Path):
    from vincent.datafactory.corpus.export import estimate_tokens
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return [estimate_tokens(r["prompt"] + "\n" + r["reference"])[0] for r in rows]


def corpus_padding(lengths, max_lens=(2048, 4096), micro=(1, 4, 8)):
    from vincent.training.efficiency import padding_stats
    out = {"lengths": {"n": len(lengths), "mean": round(statistics.mean(lengths), 1), "median": statistics.median(lengths),
                       "p95": sorted(lengths)[int(0.95 * len(lengths))], "max": max(lengths)}, "grid": []}
    for L in max_lens:
        for m in micro:
            s = padding_stats(lengths, L, m)
            out["grid"].append({"max_len": L, "micro_batch": m, **{k: s[k]["padding_waste_pct"] for k in
                                ("pad_to_max_len", "padded_random", "padded_sorted", "packed_ffd")},
                                "packed_rows": s["packed_rows"], "examples_per_packed_row": round(len(lengths) / s["packed_rows"], 2)})
    return out


def cpu_throughput(lengths, n=96, scale=0.25, max_len=512, micro=8, repeats=3, seed=0, threads=1):
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from vincent.training import efficiency as E
    torch.set_num_threads(threads)
    rng = random.Random(seed)
    sample = [max(4, min(max_len, int(rng.choice(lengths) * scale))) for _ in range(n)]
    torch.manual_seed(seed)
    cfg = transformers.Qwen3Config(vocab_size=512, hidden_size=128, intermediate_size=384, num_hidden_layers=4,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=32, max_position_embeddings=max_len,
                                   tie_word_embeddings=False, attn_implementation="sdpa")
    hf = transformers.Qwen3ForCausalLM(cfg)
    hf = get_peft_model(hf, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                                         "gate_proj", "up_proj", "down_proj"]))
    rows = [([rng.randrange(2, 512) for _ in range(L)], [0.0] * (L // 2) + [1.0] * (L - L // 2)) for L in sample]
    real = sum(sample)
    order = list(range(n))
    rng.shuffle(order)
    padded = [E.pad_rows([rows[i] for i in order[s:s + micro]], 0) for s in range(0, n, micro)]
    srt = sorted(range(n), key=lambda i: sample[i])
    padded_sorted = [E.pad_rows([rows[i] for i in srt[s:s + micro]], 0) for s in range(0, n, micro)]
    bins = E.plan_packs(sample, max_len)
    pk_rows_per_batch = 2                        # 2 x max_len slots per packed micro-batch
    packed = [E.pack_rows(rows, max_len, 0, bins=bins[s:s + pk_rows_per_batch]) for s in range(0, len(bins), pk_rows_per_batch)]

    def run(batches):
        best = float("inf")
        for _ in range(repeats):
            t = time.perf_counter()
            for b in batches:
                loss, _ = E.packed_sft_loss(hf, b)
                loss.backward()
                hf.zero_grad(set_to_none=True)
            best = min(best, time.perf_counter() - t)
        return best
    run(packed[:1])     # warm-up
    res = {}
    for name, batches in (("padded_random", padded), ("padded_sorted", padded_sorted), ("packed_ffd", packed)):
        sec = run(batches)
        slots = sum(b.input_ids.numel() for b in batches)
        res[name] = {"seconds_best_of": round(sec, 3), "real_tokens_per_s": round(real / sec, 1), "slots": slots,
                     "padding_waste_pct": round(100 * (1 - real / slots), 2), "batches": len(batches)}
    for k in ("padded_random", "padded_sorted"):
        res[f"packed_speedup_vs_{k}"] = round(res["packed_ffd"]["real_tokens_per_s"] / res[k]["real_tokens_per_s"], 2)
    res["setup"] = {"model": "random Qwen3 h128 L4 (LoRA r8, sdpa, fp32, CPU)", "examples": n, "real_tokens": real,
                    "length_source": f"corpus v1 estimated lengths x {scale}, capped at {max_len}", "max_len": max_len,
                    "micro_batch_padded": micro, "packed_rows_per_batch": pk_rows_per_batch, "threads": threads,
                    "repeats": repeats, "timing": "best of repeats, forward+backward"}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", default=str(ROOT / "data/corpus/v1/train.jsonl"))
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--skip-throughput", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    lengths = corpus_lengths(Path(a.corpus))
    out = {"label": "corpus_padding: ESTIMATED token lengths (exact waste % for those lengths); cpu_throughput: MEASURED on "
                    "this CPU with a tiny random model (ratio only, not a GPU speed-up)",
           "corpus_padding": corpus_padding(lengths)}
    if not a.skip_throughput:
        out["cpu_throughput"] = cpu_throughput(lengths, n=a.n, repeats=a.repeats)
    text = json.dumps(out, indent=1)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

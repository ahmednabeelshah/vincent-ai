#!/usr/bin/env python3
"""Emit docs/GPU_ESTIMATES.md from vincent.training.estimator (formula-based ESTIMATES; calibrate with notebooks/00_env_check)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vincent.training.estimator import SPECS, TrainPlan, estimate_memory, estimate_time, max_micro_batch  # noqa: E402

rows = ["# GPU memory & time estimates (96 GB, bf16)\n",
        "**These are formula-based ESTIMATES** (see `vincent/training/estimator.py` for the model and assumptions: activations with per-layer "
        "checkpointing, AdamW fp32 states, NF4 = 0.5625 B/param incl. scales, 6% framework overhead + 1.5 GB CUDA context). "
        "Time assumes 500 dense-bf16 peak TFLOPS × MFU; **MFU 30% is an assumption**, QLoRA uses a 1.15× dequant penalty. "
        "Calibrate with `notebooks/00_env_check.py` (measures matmul TFLOPS) and a 50-step smoke run before trusting hours.\n",
        "## Memory per plan (seq 4096, micro-batch 1, checkpointing on)\n",
        "| Model | Method | Params (B) | Trainable (M) | Weights GB | Grads GB | Optim GB | Act GB | **Total GB** | Fits 96 GB | Max micro-batch @2048 |",
        "|---|---|---|---|---|---|---|---|---|---|---|"]
for name in ["Qwen3-8B", "Qwen3-14B", "Qwen3-32B", "Qwen3-30B-A3B"]:
    for method in ["full", "lora", "qlora"]:
        p = TrainPlan(method=method, seq_len=4096, micro_batch=1, optimizer="adamw8bit" if method == "full" else "adamw")
        m = estimate_memory(SPECS[name], p)
        mb = max_micro_batch(SPECS[name], TrainPlan(method=method, seq_len=2048, optimizer=p.optimizer))
        g = m["gb"]
        rows.append(f"| {name} | {method}{' (8-bit Adam)' if method == 'full' else ''} | {m['params_B']} | {m['trainable_M']} | {g['weights']} | {g['grads']} | {g['optimizer']} | {g['activations']} | **{g['total']}** | {'yes' if m['fits'] else 'no'} | {mb} |")
rows += ["\n## Training-time estimates (Qwen3-32B QLoRA, r=64, seq 4096)\n", "| Tokens | MFU 20% | MFU 30% | MFU 40% |", "|---|---|---|---|"]
s, p = SPECS["Qwen3-32B"], TrainPlan(method="qlora")
for toks in [20e6, 50e6, 100e6, 200e6]:
    rows.append(f"| {toks/1e6:.0f}M | " + " | ".join(f"{estimate_time(s, p, toks, mfu=m)['hours']} h" for m in (0.2, 0.3, 0.4)) + " |")
rows += ["\n## Stage budget for a Vincent-1 run (MFU 30%)\n", "| Stage | Tokens processed | Est. GPU hours |", "|---|---|---|"]
st = [("SFT (verified + distilled)", 100e6, "qlora"), ("Rejection-sampling SFT", 30e6, "qlora"), ("DPO (2 fwd per policy, ref=adapter-off)", 40e6, "qlora"), ("GRPO/RLVR (rollout-dominated; HF generate)", 60e6, "qlora")]
tot = 0.0
for n, t, m in st:
    h = estimate_time(s, TrainPlan(method=m), t)["hours"] * (3 if "GRPO" in n else 1)   # rollouts ~2x extra forward-only cost + generation inefficiency
    tot += h
    rows.append(f"| {n} | {t/1e6:.0f}M | {h:.1f} |")
rows.append(f"| **Total (training)** | | **{tot:.1f}** |")
rows.append("\nGRPO is multiplied ×3 for generation overhead (HF `generate` is far below training MFU; vLLM rollouts reduce this). Add ~4–6 h for evals/serving smoke tests and ~20% contingency.")
Path(__file__).resolve().parent.parent.joinpath("docs", "GPU_ESTIMATES.md").write_text("\n".join(rows) + "\n")
print("\n".join(rows))

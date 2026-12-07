# GPU memory & time estimates (96 GB, bf16)

**These are formula-based ESTIMATES** (see `vincent/training/estimator.py` for the model and assumptions: activations with per-layer checkpointing, AdamW fp32 states, NF4 = 0.5625 B/param incl. scales, 6% framework overhead + 1.5 GB CUDA context). Time assumes 500 dense-bf16 peak TFLOPS × MFU; **MFU 30% is an assumption**, QLoRA uses a 1.15× dequant penalty. Calibrate with `notebooks/00_env_check.py` (measures matmul TFLOPS) and a 50-step smoke run before trusting hours.

## Memory per plan (seq 4096, micro-batch 1, checkpointing on)

| Model | Method | Params (B) | Trainable (M) | Weights GB | Grads GB | Optim GB | Act GB | **Total GB** | Fits 96 GB | Max micro-batch @2048 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | full (8-bit Adam) | 8.19 | 8190.7 | 15.3 | 15.3 | 45.8 | 7.4 | **90.2** | yes | 2 |
| Qwen3-8B | lora | 8.19 | 174.6 | 15.9 | 0.7 | 2.0 | 7.4 | **28.9** | yes | 17 |
| Qwen3-8B | qlora | 8.19 | 174.6 | 4.9 | 0.7 | 2.0 | 7.4 | **17.3** | yes | 20 |
| Qwen3-14B | full (8-bit Adam) | 14.77 | 14768.3 | 27.5 | 27.5 | 82.5 | 8.7 | **156.5** | no | 0 |
| Qwen3-14B | lora | 14.77 | 256.9 | 28.5 | 1.0 | 2.9 | 8.7 | **45.0** | yes | 11 |
| Qwen3-14B | qlora | 14.77 | 256.9 | 8.7 | 1.0 | 2.9 | 8.7 | **24.0** | yes | 16 |
| Qwen3-32B | full (8-bit Adam) | 32.76 | 32762.1 | 61.0 | 61.0 | 183.1 | 11.0 | **336.6** | no | 0 |
| Qwen3-32B | lora | 32.76 | 536.9 | 63.0 | 2.0 | 6.0 | 11.0 | **88.4** | yes | 2 |
| Qwen3-32B | qlora | 32.76 | 536.9 | 19.2 | 2.0 | 6.0 | 11.0 | **41.9** | yes | 10 |
| Qwen3-30B-A3B | full (8-bit Adam) | 30.53 | 30532.1 | 56.9 | 56.9 | 170.6 | 5.5 | **308.8** | no | 0 |
| Qwen3-30B-A3B | lora | 30.53 | 53.5 | 57.1 | 0.2 | 0.6 | 5.5 | **68.7** | yes | 9 |
| Qwen3-30B-A3B | qlora | 30.53 | 53.5 | 16.2 | 0.2 | 0.6 | 5.5 | **25.4** | yes | 24 |

## Training-time estimates (Qwen3-32B QLoRA, r=64, seq 4096)

| Tokens | MFU 20% | MFU 30% | MFU 40% |
|---|---|---|---|
| 20M | 12.56 h | 8.37 h | 6.28 h |
| 50M | 31.4 h | 20.93 h | 15.7 h |
| 100M | 62.79 h | 41.86 h | 31.4 h |
| 200M | 125.59 h | 83.73 h | 62.79 h |

## Stage budget for a Vincent-1 run (MFU 30%)

| Stage | Tokens processed | Est. GPU hours |
|---|---|---|
| SFT (verified + distilled) | 100M | 41.9 |
| Rejection-sampling SFT | 30M | 12.6 |
| DPO (2 fwd per policy, ref=adapter-off) | 40M | 16.8 |
| GRPO/RLVR (rollout-dominated; HF generate) | 60M | 75.4 |
| **Total (training)** | | **146.5** |

GRPO is multiplied ×3 for generation overhead (HF `generate` is far below training MFU; vLLM rollouts reduce this). Add ~4–6 h for evals/serving smoke tests and ~20% contingency.

# Qwen3-32B QLoRA on RTX PRO 6000 Blackwell: readiness, budget and approval request (2026-12-08)

Nothing on this page was run on a GPU, on Databricks or against a paid API. The labels are:

- **VERIFIED**: read from an official source during this session.
- **COMPUTED**: derived from verified inputs.
- **ASSUMED**: an operator input that has not been verified.

## 1. Licences (VERIFIED from Hugging Face; the gate stays closed until a human signs off)

| Model | License (card + tag) | Gated | Pinned revision | Evidence |
|---|---|---|---|---|
| Qwen/Qwen3-32B | apache-2.0 | no | `9216db5781bf…` | The LICENSE file is the Apache-2.0 text verbatim except `Copyright 2024 Alibaba Cloud` (sha256 `832dd9e0…`) |
| Qwen/Qwen3-0.6B (smoke) | apache-2.0 | no | `c1899de289a0…` | API card data |
| Qwen/Qwen3-8B, Qwen3-30B-A3B | apache-2.0 | no | pinned in `licenses.yaml` | API card data |
| openai/gpt-oss-120b / 20b | apache-2.0 + USAGE_POLICY | no | pinned | Policy text: "By using OpenAI gpt-oss-…, you agree to comply with all applicable law." |
| Llama 3.3, Gemma 3, Gemini API | not verified | — | — | The official pages redirect to hosts this environment blocks (developer.meta.com, gemma.ai, aistudio.google.com). They stay blocked; none of them is in the recipe. |

- `licenses.yaml` now records this evidence and the pinned `revision`.
- `verified_on` is still `null` by design: the licence gate (`vincent/licensing.py`, strict mode) requires a human to read the terms and set it.
- Until then, strict mode refuses training. That is the intended behaviour.

## 2. Software compatibility with sm_120 (VERIFIED from package metadata and binaries, 2026-12-08)

- **bitsandbytes 0.50.2:** I downloaded and inspected the Linux wheel without running it. Its CUDA libraries for 12.8, 13.0 and 13.2 contain `sm_120` kernels (the 12.8 and 13.0 libraries also contain `sm_100`), so the NF4 4-bit path has native Blackwell-workstation kernels.
- **torch 2.15.0** (PyPI, 2026-10-28): its Linux wheels depend on `nvidia-*-cu13` runtime libraries. Whether its arch list includes sm_120 is **not verified** here; smoke-test cell 1 checks `torch.cuda.get_arch_list()`.
- **vllm 0.34.0** pins `torch==2.14.0`. Keep serving and training in separate environments; training uses the new `requirements-gpu-train.txt`.
- **flash-attn 2.8.3.post2** ships only as source. Use PyTorch SDPA (the smoke notebook tests both the flash and efficient backends) unless an sm_120 build is verified.
- **Not verifiable without the card:** that kernels actually run, the real matmul throughput, and NF4 numerical accuracy on this card. All three are measured by `notebooks/11_gpu_smoke.py`.

## 3. VRAM (COMPUTED from the real config, `configs/models/qwen3_32b_config.json`)

The parameter count computed from the config is 32,762,123,264, which matches Hugging Face's reported count exactly. The KV cache is 256 KiB per token (bf16).

Two independent estimators are compared: `scripts/gpu_budget.py` (new) and `staged_qlora.memory_grid` (existing). They agree within 2.5 GiB without loss chunking. "Chunked" means the cross-entropy loss is computed in 8k-vocabulary chunks.

| LoRA r | seq | grad ckpt | GiB (chunked loss) | GiB (unchunked) | repo estimator | fits 96 GB |
|---|---|---|---|---|---|---|
| 64 | 2k | yes | 30.1 | 32.3 | 34.4 | yes |
| 64 | 4k | yes | 31.8 | 36.3 | 38.3 | yes |
| 64 | 8k | yes | 35.1 | 44.1 | 46.3 | yes |
| 64 | 16k | yes | 41.9 | 59.9 | 62.2 | yes |
| 64 | 4k | no | 102.3 | — | — | **no** |

Breakdown at r64, 8k tokens: NF4 base 15.0 + bf16 embeddings/lm_head 2.9 + adapters/optimizer 9.0 + activations 6.5 + logits 9.3 (unchunked) + CUDA context 1.5 GiB.

- Gradient checkpointing is mandatory above 2k tokens.
- GRPO with 4k-token rollouts: 8×8 samples need about 110 GiB, which does not fit; 4×8 fits at about 70 GiB (from `staged_qlora.grpo_memory`).

## 4. Duration and cost (COMPUTED from ASSUMED hardware throughput and price)

FLOPs per token with checkpointing are 6N = 1.97e11. The bf16 dense TFLOPS (500 assumed here) and the $/GPU-hour rate are **not verified**: the NVIDIA and Databricks pages were unreachable. The smoke test measures TFLOPS; the owner supplies the rate. To recompute:

```
python scripts/gpu_budget.py --tflops <measured> --mfu 0.25 0.40 --usd-per-gpu-hour <rate> --tokens <N>
```

| Run | GPUs | Estimate (MFU 25–40%) | Cost at $4/GPU-h | Cost at $8/GPU-h |
|---|---|---|---|---|
| GPU smoke (`11_gpu_smoke`, without 32B) | 1 | ~0.5 h | ~$2 | ~$4 |
| GPU smoke + 32B 4-bit load (`LOAD_32B=true`, ~65 GB download) | 1 | ~0.75 h | ~$3 | ~$6 |
| BEFORE baseline: Qwen3-32B bf16 on vLLM, realeval plan below | 1 | ~1–2 h (throughput unmeasured) | ~$4–8 | ~$8–16 |
| SFT stage, 80M tokens (e.g. 20k examples × 2k tokens × 2 epochs) | 1 | 22–35 h | $87–140 | $175–280 |
| same | 4 (data-parallel) | 5.5–8.7 h | $87–140 | $175–280 |
| AFTER evaluation (same plan as BEFORE) | 1 | ~1–2 h | ~$4–8 | ~$8–16 |

Hosted reference models in the baseline plan: worst case $16.89 (861 requests, 14.75M tokens), at **placeholder** prices of $1/$4 per million tokens. Replace them with the current Databricks list price.

## 5. Real-model benchmark plan (prepared, not run)

- **Models file:** `configs/realeval/baseline_models.yaml`. It covers Qwen3-32B via local vLLM (the BEFORE model) and two Databricks-hosted reference models. Keys come from `DATABRICKS_TOKEN` and `<WORKSPACE>` must be filled in.
- **Plan:** 6 suites (math, coding, logic, planning, selfcorrect, longctx), all items, 1 sample, seed 0.
- **Caps:** the harness refuses to run without `--allow-provider-calls --max-requests --max-tokens --max-usd`, and checks the caps before every call.
- **Caveat:** each suite has about 24 items, so per-suite confidence intervals are about ±0.2 wide. This is a first baseline, not a fine-grained ranking. Raise `--samples` or add operator suites (`--custom-suite`) for tighter intervals.

## 6. Before/after protocol

1. **Freeze:** commit the plan hash, suite hashes, model revision and decoding settings. Never change them between BEFORE and AFTER.
2. **BEFORE:** run realeval against the base Qwen3-32B.
3. **Train:** with all gates passed (licence `verified_on`, decontaminated data, regression evidence, human approval token), run `notebooks/10_staged_qlora.py`, SFT stage first.
4. **AFTER:** serve base + adapter (`scripts/vincent_standalone.py vllm-config`) and rerun the identical plan into a new `--out`.
5. **Compare** with `scripts/compare_before_after.py`. It pairs items, reports a bootstrap CI and an exact McNemar test, and returns `improved` only if the overall CI lower bound is above 0 and no suite regresses significantly.
6. **Contamination:** training data must pass `train_guard` decontamination against `data/reasoning_bench` and `data/coding_adversarial` (already enforced by `databricks_bench.py train-prep`).

## 7. Approval requested (nothing runs without it)

| # | Action | Cost exposure | Needs |
|---|---|---|---|
| A0 | A human reads the licences and sets `verified_on` for Qwen3-32B and Qwen3-0.6B | none | owner |
| A1 | GPU smoke `11_gpu_smoke` (`DRY_RUN=false`, optionally `LOAD_32B=true`) | ~0.5–0.75 GPU-h | owner approval + node + rate |
| A2 | BEFORE baseline: vLLM Qwen3-32B + hosted references, with caps such as `--max-usd 20` | ~1–2 GPU-h + ≤ $17 hosted | owner approval + verified prices |
| A3 | SFT stage of the staged QLoRA run | 22–35 GPU-h (1 GPU) | owner approval after A1/A2 + all gates |
| A4 | AFTER evaluation + comparison | ~1–2 GPU-h | after A3 |

## 8. A10G calibration and training-efficiency policy (Workstream 4)

**MEASURED (owner, A10G 24 GB):** Qwen3-0.6B NF4 QLoRA, r64, seq 1024, micro-batch 1, gradient checkpointing,
fp32 AdamW: **1,992 tok/s, 4.25 GiB peak reserved**. 8B and 32B A10G runs are still pending.

**DERIVED from that point (`python scripts/gpu_budget.py --a10g` -> `docs/results/gpu_budget_a10g.json`):**
- The formula (with peft's fp32 upcast of embeddings/norms) gives 2.6 GiB for the measured setting; the remaining
  1.65 GiB is applied as an additive allocator/workspace overhead to larger models.
- Achieved compute 7.1 TFLOPS (6N FLOPs/token), i.e. ~10% of the assumed 70 TFLOPS A10G peak.
- Qwen3-8B (`configs/a10g_qwen3_8b_qlora.yaml`): r32, seq 2048 packed, micro-batch 1 x accum 16, checkpointing, SDPA,
  bf16 autocast + fp32 LoRA master, paged 8-bit AdamW: est. ~13.6 GiB vs a 19.7 GiB stop limit; est. 145-360 tok/s.
- Qwen3-32B is **not feasible** on one A10G: NF4 base + bf16 embeddings ~17.9 GiB, smallest training config ~20.5 GiB.

**CPU-verified on tiny random Qwen3 (`tests/test_training_efficiency.py`, `vincent/training/efficiency.py`):**
packing with block-causal mask + reset position_ids gives per-example losses and gradients equal to unpacked training
(without the block mask, documents attend to each other on eager/SDPA); gradient checkpointing gives identical
gradients; bf16 autocast keeps LoRA params and Adam state fp32; token-weighted accumulation over packed micro-batches
equals the full batch; OOM-backoff search and runtime halving; packed resume is bit-identical; early stopping on
eval loss / verifier score restores the best adapter; merged export after packed training matches the adapter.

**Packing (`docs/results/packing_efficiency.json`):** on `data/corpus/v1` ESTIMATED token lengths (mean 152),
padding to 4096 wastes 96.3% of slots, random micro-batches of 8 waste 46.9%, FFD packing 0.46%. MEASURED on this CPU
(tiny model, fwd+bwd): packed 2.15x real tokens/s vs random padded batches, 1.25x vs length-sorted. CPU ratio only.

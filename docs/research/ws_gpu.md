# ws_gpu: GPU memory + throughput planning (RTX PRO 6000 Blackwell 96 GB, A10G 24 GB)

**Every GPU number here is an estimate. Nothing was measured on a GPU.** Only two things were verified, on CPU: parameter counts (HF meta-device models from hand-built configs, exact match for all 9 specs) and per-layer activation scaling (tiny HF Qwen3, autograd saved tensors). Code: `vincent/training/gpu/` (extends, never edits, `vincent/training/estimator.py`); generator: `experiments/ws_gpu.py` -> `docs/results/ws_gpu.json` and `configs/gpu/<gpu>__<model>.yaml` (18 files); it also regenerates the tables below. This supersedes the LoRA rows of `docs/GPU_ESTIMATES.md` (written before the optimizer double-count fix, ~2 GB pessimistic); the old file is untouched.

## Formulas (bytes per GPU; n = GPUs)
- **Weights**: body params x {bf16 2, fp8 1, int8 1.02, nf4 0.5625 incl. block scales}; embeddings/lm_head stay bf16. Full-FT fp8 = bf16 master + fp8 copy (3 B). ZeRO-3/FSDP: /n plus 2 gathered layers.
- **Grads**: full 2 B/param (/n for ZeRO>=2); LoRA fp32 adapters 4 B. **Optimizer**: AdamW 8 B/param, 8-bit 2 B/param, plus fp32 master 4 B/param for full-FT AdamW (8-bit variants assume pure-bf16 update, no master: quality risk). `paged_*`: state lives in host RAM, GPU term 0, step pays 2x state/PCIe. LoRA adapter weights counted once (estimator fix kept).
- **Activations** (bf16, per token per layer, Qwen3 graph, CPU-calibrated): elems = attention `2h+4nq+4nkv` + HF extras `(2h+nq+nkv)+(nq+nkv)` (fp32 RMSNorm upcasts, rotate_half copies) + MLP `2h+4f` (MoE: `1.4*top_k*(h+4f)+E`); eager attention adds `3*heads*S`. Korthikanti et al. 2022 `34h + 5*heads*S` bytes/token/layer (MHA, ffn=4h) is kept as `korthikanti_act_bytes`; for Qwen3 (GQA, SwiGLU, qk-norm) it underestimates the measured value (about 0.8x for tiny models). **Selective ckpt** recomputes only the S^2 attention core, i.e. removes the `5*heads*S` term, so with flash attention it saves nothing. **Full ckpt**: `2h` per layer + one-layer working set. Logits `tokens*V*6 B` (7.3 GB at 8k tokens, V=152k) unless `chunked_loss`.
- **Total** = sum x 1.06 + 1.5 GiB CUDA context; fits if <= 0.95 x VRAM (and host RAM for offload).
- **Time**: flops/token = 6N (full) or 4N (LoRA, frozen weight grads skipped) over matmul-active params, +2N for full-ckpt recompute, plus attention `2*L*nq*S` x3; rate = peak_bf16 x MFU x precision speed (fp8 = `fp8_speedup` 1.3 on Blackwell; int8 0.6; nf4 0.85) x small-batch factor. Offload/FSDP: `t = max(compute, transfer) + 0.2*min` (80% overlap assumed). Activation offload traffic = 2x parked bytes per micro-batch over PCIe; weight streaming = weights x 2 (3 with full ckpt) per micro-batch; ZeRO-3 comm = 3 x weights x (n-1)/n over the PCIe-P2P link (no NVLink).
- **Packing**: useful-token fraction 0.98 packed vs `mean_len/seq_len` padded. **Grad accumulation**: accum = ceil(global_tokens / (mb x seq x n)); only optimizer/allreduce terms amortise.
- **Inference**: weights + GQA KV `2*L*kv_heads*head_dim*bytes` per token; max concurrent = (0.9 VRAM - 1.5 GiB - weights)/(KV/token x ctx); decode tok/s = B / ((weights read + B*KV*ctx/2)/(0.7 BW)); MoE expert read fraction `1-(1-k/E)^B`.

## Assumptions and confidence
| Item | Value | Confidence |
|---|---|---|
| Parameter counts / weight bytes | exact vs HF meta | high |
| Optimizer/grad bytes | closed form | high |
| Activations | CPU measured/formula 0.98-1.04 dense SDPA, 1.01-1.06 eager, 1.13 tiny MoE | medium (CPU PyTorch eager; fused/Liger kernels and allocator fragmentation differ on GPU) |
| MFU | Blackwell 0.35, A10G 0.30 | **low** |
| BF16 peak | Blackwell ~500 TFLOPS dense (recalled), A10G 70 dense (125 is sparse) | medium |
| FP8 | Blackwell 2x peak, 1.3x end-to-end; **A10G (Ampere sm86) has no FP8 tensor cores: fp8 plans rejected, fp8 inference n/a** | peak medium, speedup low |
| INT8 / NF4 speed | 0.6x / 0.85x of bf16 (bitsandbytes) | low |
| PCIe | 50 GB/s Blackwell (Gen5), 22 GB/s A10G (Gen4 cloud VM), per direction | medium-low |
| Host RAM | 256 GiB Blackwell box, 64 GiB A10G (a g5.xlarge has 16 GiB: offload plans would then be invalid) | assumption |
| Flash attention, A10G | SDPA flash and flash-attn 2 work; FA3 is Hopper-only | high |
| Flash attention, Blackwell sm_120 | SDPA flash likely with PyTorch built for CUDA >= 12.8; flash-attn 2 wheels may lack sm_120 kernels (source build); FA3 no; FA4/CuTe targets sm_100 datacenter, workstation support **unverified**; mem-efficient SDPA is a safe O(S) fallback | **low** |

Findings (from the estimates, not measurements):
1. A10G training is compute-bound even with weight offload (Qwen3-32B QLoRA: ~72 tok/s with or without PCIe offload at mb1, seq 2048), so offload buys memory nearly for free there, but every A10G number is slow; 32B+ on A10G is smoke-test class.
2. The recommender never picked selective checkpointing: with flash it saves nothing over `none`. It picks `ck=none` when it fits, `full` otherwise. It picks fp8 wherever allowed on Blackwell purely because of the assumed 1.3x, the number most worth calibrating.
3. Full FT beyond ~8B on one 96 GB card needs 8-bit/paged optimizer without fp32 master and, from 14B, weight streaming; not recommended.
4. 235B-A22B on one Blackwell card only "fits" by streaming 130-220 GiB of weights from host RAM (low confidence, ~0.9-1.3k tok/s); realistic path is 4-8 cards.

## Day-1 GPU calibration checklist
1. `nvidia-smi`; `torch.cuda.get_arch_list()` must contain `sm_120` on Blackwell; record usable VRAM.
2. Matmul microbenchmark bf16/fp8 (`notebooks/00_env_check`) -> `bf16_tflops`, `fp8_tflops`; pinned host<->device copy -> `pcie_gbs`; P2P copy -> `link_gbs`.
3. Attention backends: force each SDPA backend, try `pip install flash-attn`; record what works (resolves the low-confidence rows).
4. 20-step LoRA on Qwen3-0.6B and 8B at the recommended plan: compare `torch.cuda.max_memory_allocated()` to the table (target within 10%) and tok/s -> back out real MFU per precision; update `GPUS[..].mfu`, `PREC_SPEED`.
5. Check fp8 (torchao / TransformerEngine) gives >= 1.2x and loss parity over 200 steps; else set `fp8_speedup=1`.
6. NF4 and int8 vs bf16 LoRA tok/s ratios -> `PREC_SPEED`.
7. Offload: measure act-offload and weight-streaming step time at 32B -> check the 80% overlap assumption.
8. Inference: vLLM/SGLang max concurrent seqs and decode tok/s at ctx 8192 for 8B/32B vs the inference table.
9. Re-run `experiments/ws_gpu.py` after editing presets; commit the diff.

## Limitations
CPU calibration used tiny models (ratio may drift at real scale and with GPU kernels); MoE activation is the least calibrated (tiny 4-expert model, 1.13x); no fragmentation model beyond 6% + 1.5 GiB; throughput is a roofline-style estimate, not a simulator; multi-GPU interconnect numbers are guesses.

### Calibration results (CPU, this run)

Parameter counts, meta-device HF vs closed form (max rel. err 0.00e+00):

| Model | HF meta params | formula | rel err |
|---|---|---|---|
| Qwen3-0.6B | 596,049,920 | 596,049,920 | 0.0e+00 |
| Qwen3-1.7B | 1,720,574,976 | 1,720,574,976 | 0.0e+00 |
| Qwen3-4B | 4,022,468,096 | 4,022,468,096 | 0.0e+00 |
| Qwen3-8B | 8,190,735,360 | 8,190,735,360 | 0.0e+00 |
| Qwen3-14B | 14,768,307,200 | 14,768,307,200 | 0.0e+00 |
| Qwen3-32B | 32,762,123,264 | 32,762,123,264 | 0.0e+00 |
| Qwen3-30B-A3B | 30,532,122,624 | 30,532,122,624 | 0.0e+00 |
| Qwen3-235B-A22B | 235,093,634,560 | 235,093,634,560 | 0.0e+00 |
| Generic-70B | 70,553,726,976 | 70,553,726,976 | 0.0e+00 |

Activation bytes/token/layer, measured (autograd saved tensors, tiny HF Qwen3, bf16) / formula: 

| config | SDPA ratio | eager ratio | S-doubling (expect 2.0) |
|---|---|---|---|
| t1 | 1.038 | 1.055 | 2.000 |
| t2 | 1.033 | 1.057 | 2.000 |
| t3 | 0.979 | 1.030 | 2.000 |
| t4 | 1.020 | 1.010 | 2.000 |
| tiny_moe | 1.126 | 1.118 | 2.000 |

Legacy cross-check, Qwen3-8B LoRA bf16 seq4096 mb1: estimator.py 28.2 GB vs ws_gpu 26.2 GiB (differences: embeddings counted bf16 in body, HF activation extras, 4096-token logits identical).

### Calibration results (CPU, this run)

Parameter counts, meta-device HF vs closed form (max rel. err 0.00e+00):

| Model | HF meta params | formula | rel err |
|---|---|---|---|
| Qwen3-0.6B | 596,049,920 | 596,049,920 | 0.0e+00 |
| Qwen3-1.7B | 1,720,574,976 | 1,720,574,976 | 0.0e+00 |
| Qwen3-4B | 4,022,468,096 | 4,022,468,096 | 0.0e+00 |
| Qwen3-8B | 8,190,735,360 | 8,190,735,360 | 0.0e+00 |
| Qwen3-14B | 14,768,307,200 | 14,768,307,200 | 0.0e+00 |
| Qwen3-32B | 32,762,123,264 | 32,762,123,264 | 0.0e+00 |
| Qwen3-30B-A3B | 30,532,122,624 | 30,532,122,624 | 0.0e+00 |
| Qwen3-235B-A22B | 235,093,634,560 | 235,093,634,560 | 0.0e+00 |
| Generic-70B | 70,553,726,976 | 70,553,726,976 | 0.0e+00 |

Activation bytes/token/layer, measured (autograd saved tensors, tiny HF Qwen3, bf16) / formula: 

| config | SDPA ratio | eager ratio | S-doubling (expect 2.0) |
|---|---|---|---|
| t1 | 1.038 | 1.055 | 2.000 |
| t2 | 1.033 | 1.057 | 2.000 |
| t3 | 0.979 | 1.030 | 2.000 |
| t4 | 1.020 | 1.010 | 2.000 |
| tiny_moe | 1.126 | 1.118 | 2.000 |

Legacy cross-check, Qwen3-8B LoRA bf16 seq4096 mb1: estimator.py 28.2 GB vs ws_gpu 26.2 GiB (differences: embeddings counted bf16 in body, HF activation extras, 4096-token logits identical).

<!-- BEGIN GENERATED TABLES (experiments/ws_gpu.py) -->

### Training: fastest fitting plan, rtx_pro_6000_blackwell (seq 4096, global batch 262144 tok, 1 GPU, host RAM 256 GiB assumed)

| Model | full FT | LoRA | QLoRA |
|---|---|---|---|
| Qwen3-0.6B | 23 GiB, 55021 tok/s (fp8, ck=none, adam, mb1x64) | 15 GiB, 70306 tok/s (fp8, ck=none, adam, mb1x64) | 15 GiB, 45969 tok/s (nf4, ck=none, adam, mb1x64) |
| Qwen3-1.7B | 46 GiB, 22598 tok/s (fp8, ck=none, adam, mb1x64) | 21 GiB, 31638 tok/s (fp8, ck=none, adam, mb1x64) | 20 GiB, 20686 tok/s (nf4, ck=none, adam, mb1x64) |
| Qwen3-4B | 57 GiB, 8769 tok/s (fp8, ck=none, adam8bit, mb1x64) | 36 GiB, 12278 tok/s (fp8, ck=none, adam, mb1x64) | 35 GiB, 8028 tok/s (nf4, ck=none, adam, mb1x64) |
| Qwen3-8B | 91 GiB, 4547 tok/s (fp8, ck=none, adam8bit, mb1x64) | 48 GiB, 6577 tok/s (fp8, ck=none, adam, mb1x64) | 45 GiB, 4300 tok/s (nf4, ck=none, adam, mb1x64) |
| Qwen3-14B | 82 GiB, 2326 tok/s (fp8, ck=none, paged_adam8bit, mb1x64, w-off) | 70 GiB, 3655 tok/s (fp8, ck=none, adam, mb1x64) | 64 GiB, 2390 tok/s (nf4, ck=none, adam, mb1x64) |
| Qwen3-32B | 86 GiB, 780 tok/s (fp8, ck=full, paged_adam8bit, mb2x32, w-off) | 52 GiB, 1066 tok/s (fp8, ck=full, adam, mb1x64) | 39 GiB, 849 tok/s (nf4, ck=none, adam, mb1x64, act-off) |
| Qwen3-30B-A3B | 86 GiB, 5886 tok/s (fp8, ck=full, paged_adam8bit, mb4x16, w-off) | 75 GiB, 13115 tok/s (fp8, ck=none, adam, mb1x64) | 62 GiB, 8575 tok/s (nf4, ck=none, adam, mb1x64) |
| Qwen3-235B-A22B | no fit | 79 GiB, 1280 tok/s (fp8, ck=full, adam, mb8x8, w-off) | 76 GiB, 901 tok/s (nf4, ck=full, adam, mb8x8, w-off) |
| Generic-70B | no fit | 90 GiB, 590 tok/s (fp8, ck=none, adam8bit, mb1x64, act-off) | 65 GiB, 434 tok/s (nf4, ck=none, adam, mb1x64, act-off) |

### Training: fastest fitting plan, a10g (seq 2048, global batch 262144 tok, 1 GPU, host RAM 64 GiB assumed)

| Model | full FT | LoRA | QLoRA |
|---|---|---|---|
| Qwen3-0.6B | 17 GiB, 6148 tok/s (bf16, ck=none, adam8bit, mb2x64) | 15 GiB, 8344 tok/s (bf16, ck=none, adam, mb2x64) | 15 GiB, 7092 tok/s (nf4, ck=none, adam, mb2x64) |
| Qwen3-1.7B | 17 GiB, 1990 tok/s (bf16, ck=none, adam8bit, mb2x64, act-off) | 19 GiB, 3116 tok/s (bf16, ck=none, adam, mb2x64, w-off) | 20 GiB, 2758 tok/s (nf4, ck=none, adam, mb2x64) |
| Qwen3-4B | 16 GiB, 771 tok/s (bf16, ck=none, paged_adam8bit, mb2x64, act-off, w-off) | 17 GiB, 1102 tok/s (bf16, ck=none, adam, mb2x64, act-off) | 12 GiB, 954 tok/s (nf4, ck=none, adam, mb2x64, act-off) |
| Qwen3-8B | no fit | 13 GiB, 568 tok/s (bf16, ck=none, adam, mb2x64, act-off, w-off) | 17 GiB, 507 tok/s (nf4, ck=none, adam, mb2x64, act-off) |
| Qwen3-14B | no fit | 12 GiB, 260 tok/s (bf16, ck=none, adam, mb1x128, act-off, w-off) | 15 GiB, 279 tok/s (nf4, ck=none, adam, mb2x64, act-off, w-off) |
| Qwen3-32B | no fit | 21 GiB, 98 tok/s (bf16, ck=full, adam, mb2x64, w-off) | 19 GiB, 87 tok/s (nf4, ck=full, adam8bit, mb4x32, act-off, w-off) |
| Qwen3-30B-A3B | no fit | 16 GiB, 802 tok/s (bf16, ck=full, adam, mb4x32, w-off) | 15 GiB, 778 tok/s (nf4, ck=full, adam, mb4x32, w-off) |
| Qwen3-235B-A22B | no fit | no fit | no fit |
| Generic-70B | no fit | no fit | 17 GiB, 40 tok/s (nf4, ck=full, adam8bit, mb2x64, act-off, w-off) |

### Inference (ctx 8192, 1 GPU): max concurrent sequences / decode tok/s at that concurrency (bandwidth-bound upper-ish bound)

| GPU | Model | bf16 w+bf16 KV | fp8 w+fp8 KV | int8 w+bf16 KV | nf4 w+bf16 KV |
|---|---|---|---|---|---|
| rtx_pro_6000_blackwell | Qwen3-0.6B | 1 GiB w, 95 seq, 2619 t/s | 1 GiB w, 192 seq, 5289 t/s | 1 GiB w, 96 seq, 2644 t/s | 1 GiB w, 96 seq, 2656 t/s |
| rtx_pro_6000_blackwell | Qwen3-1.7B | 3 GiB w, 93 seq, 2508 t/s | 2 GiB w, 189 seq, 5176 t/s | 2 GiB w, 94 seq, 2586 t/s | 1 GiB w, 95 seq, 2624 t/s |
| rtx_pro_6000_blackwell | Qwen3-4B | 7 GiB w, 68 seq, 1765 t/s | 4 GiB w, 143 seq, 3831 t/s | 4 GiB w, 71 seq, 1912 t/s | 3 GiB w, 73 seq, 1985 t/s |
| rtx_pro_6000_blackwell | Qwen3-8B | 15 GiB w, 61 seq, 1508 t/s | 9 GiB w, 135 seq, 3549 t/s | 9 GiB w, 67 seq, 1767 t/s | 6 GiB w, 70 seq, 1901 t/s |
| rtx_pro_6000_blackwell | Qwen3-14B | 28 GiB w, 45 seq, 997 t/s | 15 GiB w, 111 seq, 2759 t/s | 15 GiB w, 55 seq, 1369 t/s | 10 GiB w, 60 seq, 1578 t/s |
| rtx_pro_6000_blackwell | Qwen3-32B | 61 GiB w, 11 seq, 186 t/s | 32 GiB w, 52 seq, 1103 t/s | 33 GiB w, 26 seq, 546 t/s | 19 GiB w, 32 seq, 773 t/s |
| rtx_pro_6000_blackwell | Qwen3-30B-A3B | 57 GiB w, 37 seq, 669 t/s | 29 GiB w, 149 seq, 3120 t/s | 30 GiB w, 73 seq, 1536 t/s | 17 GiB w, 90 seq, 2130 t/s |
| rtx_pro_6000_blackwell | Qwen3-235B-A22B | 438 GiB w, 0 seq | 220 GiB w, 0 seq | 224 GiB w, 0 seq | 125 GiB w, 0 seq |
| rtx_pro_6000_blackwell | Generic-70B | 131 GiB w, 0 seq | 68 GiB w, 13 seq, 211 t/s | 69 GiB w, 6 seq, 97 t/s | 40 GiB w, 18 seq, 360 t/s |
| a10g | Qwen3-0.6B | 1 GiB w, 20 seq, 817 t/s | n/a | 1 GiB w, 20 seq, 853 t/s | 1 GiB w, 20 seq, 871 t/s |
| a10g | Qwen3-1.7B | 3 GiB w, 17 seq, 661 t/s | n/a | 2 GiB w, 19 seq, 770 t/s | 1 GiB w, 19 seq, 821 t/s |
| a10g | Qwen3-4B | 7 GiB w, 10 seq, 316 t/s | n/a | 4 GiB w, 12 seq, 460 t/s | 3 GiB w, 14 seq, 560 t/s |
| a10g | Qwen3-8B | 15 GiB w, 3 seq, 80 t/s | n/a | 9 GiB w, 8 seq, 282 t/s | 6 GiB w, 11 seq, 438 t/s |
| a10g | Qwen3-14B | 28 GiB w, 0 seq | n/a | 15 GiB w, 2 seq, 57 t/s | 10 GiB w, 7 seq, 242 t/s |
| a10g | Qwen3-32B | 61 GiB w, 0 seq | n/a | 33 GiB w, 0 seq | 19 GiB w, 0 seq |
| a10g | Qwen3-30B-A3B | 57 GiB w, 0 seq | n/a | 30 GiB w, 0 seq | 17 GiB w, 2 seq, 255 t/s |
| a10g | Qwen3-235B-A22B | 438 GiB w, 0 seq | n/a | 224 GiB w, 0 seq | 125 GiB w, 0 seq |
| a10g | Generic-70B | 131 GiB w, 0 seq | n/a | 69 GiB w, 0 seq | 40 GiB w, 0 seq |

### Multi-GPU (FSDP/ZeRO-3 or DDP, PCIe link assumed)

| Model | GPU x n | method | best plan |
|---|---|---|---|
| Generic-70B | rtx_pro_6000_blackwell x2 | lora | 90 GiB, 1180 tok/s (fp8, ck=none, adam8bit, mb1x32, act-off) |
| Generic-70B | rtx_pro_6000_blackwell x2 | qlora | 65 GiB, 868 tok/s (nf4, ck=none, adam, mb1x32, act-off) |
| Generic-70B | rtx_pro_6000_blackwell x4 | lora | 90 GiB, 2357 tok/s (fp8, ck=none, adam8bit, mb1x16, act-off) |
| Generic-70B | rtx_pro_6000_blackwell x4 | qlora | 65 GiB, 1735 tok/s (nf4, ck=none, adam, mb1x16, act-off) |
| Generic-70B | rtx_pro_6000_blackwell x8 | lora | 90 GiB, 4707 tok/s (fp8, ck=none, adam8bit, mb1x8, act-off) |
| Generic-70B | rtx_pro_6000_blackwell x8 | qlora | 65 GiB, 3466 tok/s (nf4, ck=none, adam, mb1x8, act-off) |
| Generic-70B | a10g x8 | lora | 19 GiB, 344 tok/s (bf16, ck=full, adam8bit, mb2x8, act-off, w-off) |
| Generic-70B | a10g x8 | qlora | 17 GiB, 323 tok/s (nf4, ck=full, adam8bit, mb2x8, act-off, w-off) |
| Qwen3-235B-A22B | rtx_pro_6000_blackwell x2 | lora | 79 GiB, 2560 tok/s (fp8, ck=full, adam, mb8x4, w-off) |
| Qwen3-235B-A22B | rtx_pro_6000_blackwell x2 | qlora | 76 GiB, 1802 tok/s (nf4, ck=full, adam, mb8x4, w-off) |
| Qwen3-235B-A22B | rtx_pro_6000_blackwell x4 | lora | 79 GiB, 5118 tok/s (fp8, ck=full, adam, mb8x2, w-off) |
| Qwen3-235B-A22B | rtx_pro_6000_blackwell x4 | qlora | 76 GiB, 3602 tok/s (nf4, ck=full, adam, mb8x2, w-off) |
| Qwen3-235B-A22B | rtx_pro_6000_blackwell x8 | lora | 79 GiB, 10229 tok/s (fp8, ck=full, adam, mb8x1, w-off) |
| Qwen3-235B-A22B | rtx_pro_6000_blackwell x8 | qlora | 76 GiB, 7200 tok/s (nf4, ck=full, adam, mb8x1, w-off) |
| Qwen3-235B-A22B | a10g x8 | lora | 21 GiB, 587 tok/s (int8, ck=full, adam8bit, mb4x4, act-off, w-off) |
| Qwen3-235B-A22B | a10g x8 | qlora | 20 GiB, 860 tok/s (nf4, ck=full, adam, mb4x4, act-off, w-off) |

### Offload throughput demo (Qwen3-32B QLoRA, A10G, PCIe 22 GB/s)

| act offload | weight offload | GiB | tok/s | bound |
|---|---|---|---|---|
| False | False | 31.2 | 72.7 | compute |
| True | False | 29.9 | 72.6 | compute |
| False | True | 12.3 | 71.5 | compute |
| True | True | 11.0 | 71.4 | compute |

<!-- END GENERATED TABLES -->



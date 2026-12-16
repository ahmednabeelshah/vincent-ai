# Vincent CPU runtime acceleration (2026-12-16)

Branch `claude/cpu-runtime-acceleration-20261216`, created from
`research/v9b-r3-intelligence-20261216` at 26f39372915d46656550e86443de00e6ba9481a6.
Local CPU only. No GPU, Databricks, Vercel, paid resource, production change or
private checkpoint access. Active run 1079540832992874 was not touched. No
routing, intelligence or knowledge-transfer research (Codex scope) was changed;
all 27 models, 56 functional blocks and 29 datasets are untouched.

## Workload and method

* `experiments/v9b_r3/cpu_inference_bench.py` builds the real classes
  (`VincentNativeLM`, `HeterogeneousPeerMoELayer`, `PeerBlockBank`, the V9B
  `kimi_situ_expansion.branch_factory`) in the actual V9B inventory shape:
  3 layers, d_model 128, 4 heads, kv latent 64, max_seq_len 512, vocab 777,
  27 peers and 56 blocks (6 kimi_situ_expert, 40 linear_projection_slice,
  10 swiglu_expert, as in `r2/evidence/history.json`), int8 peer weights with
  per-row float32 scales. 518,578,176 int8 elements and 72,460,693 float32
  elements (2.07 GB if dequantized, 808 MB resident). Weights are random:
  timings, memory and exactness are meaningful, answer accuracy is not.
* Prompts are the real panels rendered with the real chat template:
  historical 176 (legacy 32, structured 72, fresh 72) and development 36,
  64 new tokens each, batch size 4, exactly as `batch_greedy` runs them.
* Machine: 4 vCPU (AVX512), 16.9 GB RAM, Python 3.13.18, torch 2.11.0+cpu,
  numpy 2.2.6, numba 0.61.2, llvmlite 0.44.0, safetensors 0.7.0 (the pins of
  `notebooks/research/cpu_v9b_full_acceleration.py`).
* `experiments/v9b_r3/cpu_runtime_benchmark.py` runs every stage in a fresh
  process (peak RSS per stage) on an otherwise idle machine, reference and
  optimized path in the same process with the same thread count.
* Exactness means identical generated token ids, identical ablation
  measurements (`mean_logp`, ranks, top-1 flags) and bitwise identical
  restored state, never a tolerance on the outputs.

## Profile: where the time goes

* Every forward dequantizes all int8 peer weights (518.6M elements, 0.5 GB
  read and 2.07 GB written): about 0.35 s at 4 threads, independent of batch
  size, and bound by memory bandwidth, so it barely improves beyond 2
  threads. Compute-heavy forwards scale well: the 9x117 probe forward takes
  9.51 s at 1 thread, 5.33 s at 2 and 3.03 s at 4; a 9x1 forward 1.18, 0.74
  and 0.37 s.
* `batch_greedy` recomputes the whole padded prefix for every new token and
  pays the dequantization once per 4-row group per step: 44 groups x 64 steps
  = 2,816 full forwards for the historical panel.
* The frozen-parent ablation sweep is 86 full forwards of the 9x117 probe
  (baseline, swap check, 27 omissions, 56 mutes, restoration).
* Checkpoint restore (808 MB synthetic checkpoint, warm page cache): SHA-256
  about 0.59 s on one core, model construction 0.57 s of which about 0.35 s
  is random initialization that the strict state load overwrites,
  memory-mapped load plus state copy 0.11 s.
* Logits are not bitwise equal across torch thread counts (1, 2, 4), so the
  unchanged reference is itself thread-dependent at the last bits. Every
  comparison below is thread-matched unless stated.

## Accepted techniques (all in `experiments/v9b_r3/cpu_inference_acceleration.py`)

1. **`exact_batch_greedy`**: drop-in for `batch_greedy`. Each prompt is
   prefilled once; then every unfinished prompt of the panel advances one
   token per step with per-row attention K/V caches (stored after QK-RMSNorm
   and RoPE), Mamba2 recurrent states and MLA latent caches, so the
   dequantization of each step is shared by all rows instead of one 4-row
   group. CPU GEMM results depend on matrix shape (about 1e-6 here), so a
   margin guard decides every token: a row whose top-1/top-2 logit margin is
   not above 1e-3 + 1e-4 x max|logit| is recomputed exactly as the reference
   computes it (same length-sorted group, same right-padded batch, same full
   forward) and the reference argmax is used. Only allowlisted module
   forwards are executed incrementally; any other graph falls back to the
   unchanged `batch_greedy` (reported). `audit="all"` recomputes every
   reference step and raises on any mismatch.
2. **`weight_cache`**: dequantizes each int8 weight once and reuses the float32
   result. Budget is half of measured free memory (cgroup headroom or
   MemAvailable) minus a 2 GiB reserve; weights beyond it use the original
   path. Entries are tied to the tensor `_version` of the int8 weight and
   scale, so an in-place edit is recomputed, never served stale. Optional
   bitwise logit probe on entry. Costs 2.07 GB at V9B size.
3. **`fused_dequant`**: Numba `prange` kernel computing `float32(q) * scale`
   in one pass into a PyTorch-allocated (64-byte aligned) buffer; bitwise
   identical to `dequantize_int8_per_channel`, verified on entry. Only with
   Numba's `workqueue` threading layer (see the warning below); otherwise a
   no-op. Never used when autograd needs the scale. Also used for cache
   misses by `weight_cache`.
4. **`AblationCache`**: one real forward with hooks captures layer inputs,
   attention outputs, norms, router logits, every peer output and every
   bank base/block output; each omission or mute recomputes only the changed
   mixture (same operands, same order) and the later layers with their real
   modules. Gains are never edited. Bitwise equal to full forwards.
5. **`fast_restore`**: `restore_expanded_checkpoint` with the same checks
   (identity, symlinks, size cap, SHA-256 of every file before any
   deserialization, inventory, index, strict load), bounded parallel hashing
   through the existing `cpu_acceleration.verified_hashes`, memory-mapped
   `load_file` as in the reference, and no discarded random initialization.
6. **`cpu_runtime.preflight`** now sets `NUMBA_THREADING_LAYER=workqueue`
   (also on an already imported Numba before any parallel region).

## Consolidated comparison (unchanged reference vs accelerated, exact outputs)

| Workload | Threads | Reference s | Accelerated s | Speedup | Exact | Peak RSS |
|---|---|---|---|---|---|---|
| Generation, 12 prompts x 64 tokens (3 whole groups) | 2 | 322.3 | 54.2 exact path | 5.95x | tokens equal, full audit | 1.56 GB |
| same, + fused dequant | 2 | 322.3 | 42.3 | 7.61x | tokens equal | 1.56 GB |
| same, unchanged algorithm + fused dequant only | 2 | 322.3 | 293.2 | 1.10x | tokens equal | 1.56 GB |
| Generation, 12 prompts x 64 tokens | 4 | 214.4 | 53.7 exact path | 3.99x | tokens equal, full audit | 1.54 GB |
| same, + fused dequant | 4 | 214.4 | 37.0 | 5.80x | tokens equal | 1.54 GB |
| same, + weight cache | 4 | 214.4 | 14.8 | 14.5x | tokens equal | 3.50 GB |
| same, unchanged algorithm + weight cache only | 4 | 214.4 | 143.0 | 1.50x | tokens equal | 3.50 GB |
| Full workload, 212 prompts x 64 tokens (7,446 tokens) | 2 | 6,911 (see note) | 311.2 exact path | 22.2x | all 212 prompts equal | 1.55 GB |
| Full workload, exact path | 4 | not run at 4 | 165.8 | n/a | all 212 equal to the 2-thread reference | 1.53 GB |
| Full workload, exact path + weight cache | 4 | not run at 4 | 105.7 | n/a | all 212 equal to the 2-thread reference | 3.50 GB |
| Ablation sweep: baseline, 27 omissions, 56 mutes, restoration (9x117 probe) | 4 | 272.2 | 84.9 | 3.20x | all 83 measurements equal, restoration verified | 1.51 GB |
| Checkpoint restore, fresh process, warm page cache (median of 3) | 4 | 1.05 | 0.46 | 2.29x | state, RoPE, module types, tokenizer hashes equal | 1.86 GB both |
| Cold start: process launch to first token (median of 3) | 4 | 3.76 | 3.72 | 1.01x | first tokens equal | 1.97 vs 1.89 GB |
| Training step, forward + backward of 72.2M parameters (9x117) | 4 | 5.94 | 5.59 fused dequant | 1.06x | loss and every gradient bitwise equal | 5.83 GB |

Note: the full-workload reference (unchanged `batch_greedy`, 2 threads) took
5,647 s (historical) + 1,264 s (development) and ran partly while other
local benchmarks shared the machine, so 22.2x is an upper-side estimate; the
clean thread-matched subset rows are the conservative figures. The full
workload gains more than the subset because all 176 historical rows share
one dequantization per decode step instead of 44 groups paying it separately.

Exactness evidence for the guarded decode: the full audit of the subset
recomputed all 430 decoded row-steps against the reference at both thread
counts; maximum logit deviation 1.07e-6 (relative 6.1e-7), smallest top-1
margin 8.8e-5, guard threshold at least 1e-3 (about 1,000x headroom). On the
full workload 41 of 7,446 row-steps (0.55%) were routed to the exact
reference computation. Generated ids SHA-256: historical 259b0f6b...,
development 5ac97bd3..., identical for the reference and every accelerated
run (`experiments/v9b_r3/results/cpu_runtime_acceleration_20261216/`).

## Rejected or not adopted (evidence kept)

| Technique | Result | Reason |
|---|---|---|
| Numba default `omp` threading layer next to PyTorch | after one parallel Numba call, PyTorch forwards ran 2.6x to 97x slower (V9B-size probe 4.76 s to 12.44 s, generation 4x8 12.5 s to 54.2 s at 2 threads); small-model logits changed | rejected; `workqueue` showed neither effect |
| Dequant output allocated by NumPy | values equal, but the following MKL GEMM results changed (alignment) | rejected; outputs are allocated by PyTorch |
| PyTorch Inductor (`torch.compile`), one Kimi block / one layer | not bitwise (1.5e-7 / 4.8e-7); cold compile 13.0 s / 2.4 s | rejected under exact parity |
| NumPy matmul for GEMM | 15.1 vs 26.5 ms but differs by 3.8e-6 | rejected, not exact |
| `torch._weight_int8pack_mm` | 1.21 s vs 26.5 ms, differs by 1.6e-5 | rejected, slower and not exact |
| oneDNN (mkldnn) disabled | 27.1 vs 26.5 ms, equal | no change; PyTorch defaults kept |
| NumPy dequantization | 23.4 vs 23.2 ms, exact | no gain |
| PyTorch `mul(out=)` dequantization | 15.8 vs 23.2 ms, exact | superseded by the fused kernel (4.0 ms) |
| TorchScript trace + freeze of a block | exact; decode 9.0 vs 92.5 ms, prefill 86 vs 173 ms; cold 0.28 s | its speed comes from constant-folding the dequantized weights (same memory as `weight_cache`); freezing the whole model would bake weights and control flow and break omissions/mutes, so the effect is taken through `weight_cache` instead |
| `single_read_restore` (read each file once into memory) | 1.88 vs 1.05 s, exact | rejected, slower with a warm page cache; kept only to reproduce the measurement |
| 2 independent processes x 2 threads (historical and development panels) vs 1 process x 4 threads | 199.4 vs 169.1 s, exact | rejected, slower and twice the memory |
| `weight_cache` for the ablation sweep | 82.7 vs 84.9 s | no meaningful gain: the 9x117 probe is compute-bound |
| glibc `mallopt` (no mmap, large trim threshold) | decode 16 tokens 0.79 to 0.97 s | rejected, slower or noise |
| Cold start | restore saves 0.6 s, but the first exact prefill in a fresh process is about 0.3 s slower than the first reference forward | no net gain; cause not isolated |

## Warning for the active run (not touched)

`notebooks/research/cpu_v9b_full_acceleration.py` (the notebook of run
1079540832992874) imports Numba and calls `rank_kernels(threads)`, which
launches a Numba `prange` kernel, before the diagnostic generation, and the
`preflight` on that commit does not select a threading layer. Where Numba
resolves to its OpenMP layer, the later PyTorch generation and ablation
forwards may run several times slower (2.6x to 97x measured here). Logits
stayed bitwise equal at V9B size here, but changed on a small model. The run
was not interrupted or inspected. The fix is on this branch
(`preflight` sets `workqueue`); a future submission must still pass the
exact-commit dual CI gate.

## How to use (after actual-model verification)

```python
from experiments.v9b_r3.cpu_inference_acceleration import (
    AblationCache, exact_batch_greedy, fast_restore, weight_cache)
model, tok, manifest, _ = fast_restore(checkpoint, threads=threads)
with weight_cache(model, probe=probe) as cache_report:   # no-op without memory headroom
    outputs = exact_batch_greedy(model, tok, prompts, max_new_tokens=64, batch_size=4,
                                 audit=8)                 # audit every 8th step; "all" for full
    cache = AblationCache(model, probe)
    baseline = cache.run()["logits"]
    omitted = cache.run(omit_peer=peer_id)["logits"]
    muted = cache.run(mute=(bank_repo, block_index))["logits"]
```

## Limits

* Weights are synthetic. Speed and the guard statistics on the actual V9B
  checkpoint are not measured here (no private checkpoint access). Token
  exactness of the guarded decode rests on the cached-vs-reference logit
  deviation (measured 1.07e-6) staying below the guard threshold (at least
  1e-3); rows near a tie are recomputed exactly, and `audit` re-verifies
  tokens on the actual model before promotion. Smaller real margins would
  only add fallbacks (slower, still exact).
* Nothing was integrated into `frozen_parent_diagnostic.py` or a notebook,
  and nothing was submitted; promotion needs the actual-model bounded probe
  and the dual CI gate required by AGENTS.md.
* Training: only the fused dequantization inside a training step was
  measured (1.06x, bitwise gradients). Optimizer, data and full-model
  training acceleration were not part of this pass.
* The 4 errors of `unittest discover -s experiments/v9b_r3` (graph_study,
  recovery, replication, study: "dependency changed") predate this branch:
  `r2/evidence/git_pins.json` pins `vincent/neural_fusion/paired_checkpoint_eval.py`
  before commit 7c76923 changed it.

## Reproduce

```bash
python -m unittest -v experiments.v9b_r3.test_cpu_inference_acceleration
python -m experiments.v9b_r3.cpu_runtime_benchmark generation_subset --threads 4
python -m experiments.v9b_r3.cpu_runtime_benchmark summarize --results experiments/v9b_r3/results/cpu_runtime_acceleration_20261216
```

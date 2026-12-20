# Qwen3-Coder-480B-A35B-Instruct lossless streaming inference: measured results

Branch `research/qwen3-coder-480b-streaming-20261219` (isolated; main and production untouched). All compute ran on free public GitHub-hosted Linux runners (4 vCPU, 16 GB RAM, no GPU). Weights were read from Hugging Face at the pinned revision `9d90cf8fca1bf7b7acca42d3fc9ae694a2194069` with HTTP Range requests. Total cost: $0. No Databricks, GPU, paid API or paid runner was used.

Receipts: `docs/qwen480/receipts/*.json` (committed by the workflow bot) and comments by github-actions[bot] on receipt issue #19. Code: `experiments/qwen480/`.

## What is preserved

All 62 layers, 160 experts per layer with top-8 routing (norm_topk_prob), GQA attention (96 heads, 8 KV heads, head_dim 128) with q/k RMSNorm, RoPE theta 1e7, the official tokenizer and a real KV cache. All 30,321 tensors stay in original BF16 on Hugging Face; nothing is quantized, pruned, distilled or removed, and nothing is substituted by a smaller model.

## Evidence by stage (run ids are real; bot comments on issue #19)

| Stage | Run | Result |
|---|---|---|
| Unit tests (tiny Qwen3-Moe, range server with corruption hook) | 50533280021 and earlier | 12 passed |
| 1 Retrieval and integrity | 50531151827 | 241 headers validated, 30,321 tensor names equal the index, 960,309,750,784 data bytes equal the index total, all shard commits equal the pinned revision, targeted tensors fetched twice with fresh CDN resolution, one whole 3,987,218,640 byte shard streamed and its SHA-256 equals the LFS SHA-256 |
| 2 Router parity | 50531877235 (step 002a) | 124 of 124 (layer x input) rows bit-identical to the official `Qwen3MoeSparseMoeBlock`: logits, routing weights, expert sets |
| 3 Expert parity | step 002b | 6 real experts (layers 0, 31, 61) bit-identical to official `Qwen3MoeMLP` |
| 4 Layer parity | steps 002c and 004a | eager mode bit-identical to official eager layers 0 and 61; sdpa mode bit-identical to official sdpa layers 0 and 31 (run 50533951985) |
| 5 Full 62-layer first token | 50531877235 (002e) | prompt `def`, token id 1887, 62 of 62 layers bit-identical to official eager modules |
| 6 Ten-token generation | 50533951985 (004b) | see below |

## Ten-token benchmark (run 50533951985, attn=sdpa, receipt `004b-ten-tokens-sdpa`)

Prompt `def fib(n):` (4 tokens). Generated 10 tokens (greedy): a newline, then `    if n <= 1:`, a newline, then `        return` (reads as "if n <= 1: return" on two indented lines).

- Official-module comparison: 620 of 620 layer-steps (62 layers x 10 steps) bit-identical (max_abs 0.0), router logits identical 620 of 620, expert order identical 620 of 620. The comparison runs the official transformers 4.57.1 `Qwen3MoeDecoderLayer` (sdpa) on the identical streamed weights with its own KV cache, per layer, per step.
- Time to first token (4-token prefill): 520.8 s, 162,991,309,704 bytes fetched.
- Decode (steps 2 to 10): 181.3 to 203.4 s per token, mean 190.3 s, 69,082,553,344 bytes per token (identical every step). Decode rate 0.00525 tokens/s (about 0.32 tokens/min). Whole run: 10 tokens in 2,238 s (0.00447 tokens/s).
- Network: 784,748,530,558 bytes total, 8,816 requests, 0 retries, 351 MB/s effective average. Storage written: 21.8 MB work dir.
- Peak RSS 8,222 MB of 16.76 GB; average CPU 1.11 of 4 cores (process CPU 2,471 s over 2,234 s wall). The job is network bound, not compute bound.
- Cost: $0.

First-token run (run 50531877235, prompt `def`, eager, 8 workers): 395.7 s, 69.1 GB, peak RSS 2,828 MB. Raising workers to 16 and prefetching the next layer's attention weights lifted effective throughput from about 175 to about 363 MB/s during decode.

## What is and is not claimed

Claimed with evidence: for the measured layers, tokens and prompts, this streaming engine produces results bit-identical (zero difference in BF16) to the official transformers modules when both consume the same original BF16 weights, in both eager and sdpa attention modes, and per-tensor integrity is verified against pinned headers, LFS hashes and double fetches.

Not claimed:
- No end-to-end comparison against a single official full-model forward pass: the official class cannot instantiate 960 GB on available hardware. Equivalence is established per layer with identical inputs (each layer's output is compared, then our output is carried forward).
- Eager and sdpa differ at BF16 level and can flip routing, so there is no single canonical official output; both modes are separately validated.
- Official digests exist only per shard (LFS SHA-256). One whole shard was hashed and matched; every tensor actually used is recorded in a SHA-256 ledger and structurally validated against the pinned header, and targeted tensors were fetched twice, but the other 240 shards were not hash-compared in full (that would transfer the entire 960 GB).
- No coding benchmark (HumanEval and similar) was run. One 10-token completion is a sanity sample only. At 69 GB per token a 164 problem x 100 token evaluation needs about 1.1 PB of transfer.
- The 100-token benchmark was not run; see extrapolation below.

## Extrapolations (computed from measured values, not measured)

- 100 tokens: about 520 s + 99 x 190 s = 19,300 s (5.4 h) and about 6.9 TB of transfer. This fits one 6 h job limit only barely and is not a bounded workload for free public runners under the repository policy, so it was not run without owner authorization. Resumable checkpointing exists (`--checkpoint`, `--deadline-minutes`, artifact resume).
- Realistic prompts: prefill with N tokens touches up to all 160 experts per layer (about 936 GB of experts plus attention), roughly the whole 960 GB model. At the measured 363 MB/s that is at least 44 minutes of transfer before the first token.

## Vincent integration verdict (measured, no downgrade)

The 15 minute cycle is infeasible for Qwen3-Coder-480B on free GitHub CPU runners, and a 30 minute cycle is infeasible for any realistic prompt: one decode token costs about 190 s and any non-trivial prompt costs at least tens of minutes of prefill, all bounded by about 363 MB/s runner network throughput and 69 GB of expert and attention weights per token. No smaller model was substituted. Closing the gap needs about 30x to 100x more effective bandwidth or resident weights; options are listed in `HANDOFF.md`.

## Distributed execution (analysis only, not implemented or run)

Per-token cost is dominated by bytes moved, not by compute, so layer-pipeline sharding of one sequence does not reduce per-token transfer or latency. Expert-parallel execution (each of K runners streams a disjoint subset of a layer's selected experts and returns partial sums, about 12 KB per token per layer) could in principle cut decode time roughly by K, but needs a low-latency relay between runners (Cloudflare Worker or similar) for 62 synchronizations per token, and a pool of concurrently running public jobs. That pattern is a sustained multi-runner cluster, which repository policy and GitHub terms discourage (not an entitlement to unlimited sustained compute; no unrestricted cluster use). It was therefore not built or run. It requires explicit owner authorization and a policy review first. The measured single-runner scaling of range streams is 4 streams 249 MB/s, 8 streams 417 MB/s, 16 streams 453 MB/s (run 50531877235 step 002d).

## 2026-12-20 lossless-cache derivative update

- Original full-model baseline remains the ten-token receipt above: 190.3 s/decode token, 69.08 GB/token, ~363 MB/s effective. No new full Qwen480 forward or coding benchmark has been run.
- Existing real-weight one-layer disk-cache probe 50566334113: B saved ~329 MB network bytes (1.084 GB to 755 MB) but warm B elapsed time was 4.634 s versus 4.078 s uncached (+13.6% slower). Fewer bytes alone did not improve elapsed time in this probe.
- Existing distinct one-layer shared-RAM probe 50568129111: warm B elapsed 5.2904 s versus uncached 6.2238 s (15.0% faster; 1.176x), with exact within-run layer output/KV/router/used-weight parity, ~329 MB saved and zero disk writes. This is layer-only, synthetic hidden input, not full-model acceleration.
- Adaptive/speculative block regression run 50570014483 passed: 12 cache contracts and 64 pytest tests / 7 subtests. It exercises synthetic tiny-model eager/SDPA only. Block sizes 1–8 reduced *logical tensor reads* by 0%–82.08% with exact logits/KV. No 480B weights or HTTP reads were involved. See `BLOCK_DECODE.md` and the JSON receipt.
- Cross-run re-check of the two layer-31 receipts confirms all 33 used weight digests, router logits, selected experts and K-cache hashes match, while V-cache and output hashes differ. Inputs have the same deterministic seeds in source but receipts omit hidden-input and V-projection digests; cause remains unproven. No rerun is authorized or needed to repeat the known discrepancy.
- The original 617,426,443 native semantic coefficients, native checkpoints and architecture are unchanged. Qwen480 remains isolated from native research and production; no full-model speed or controller admission claim is made.

## Supplemental synthetic expert-union verification — 2026-12-20

Commit `98a6621f3ca3b824c442eb5c640ef180ce04f0c4`, Actions `50570450533`: SUCCESS, 12 cache contracts and 67 pytest / 7 subtests. A diverse eight-token tiny fixture verified exact eager/SDPA logits and KV; the union loaded each selected layer/expert gate/up/down triplet once. Logical reads 1,377,792 -> 234,560 and expert-tensor reads 144 -> 33. This does not measure network bytes, real Qwen480 routing or full-model speed; see `BLOCK_DECODE.md` and the JSON receipt.

## 2026-12-20 async prefetch integration receipt

Block decoding now schedules next-layer and selected-expert range reads using the existing bounded `TensorStore` worker pool. Actions `50571059607` passes the local synthetic HTTP Range integration against real `TensorStore`/`RangeClient` classes: exact serial logits/KV for eight distinct IDs, caller prefix unchanged, pending futures zero. CI: 12 contract tests, 69 pytest tests, 7 subtests. No Qwen480 weight source was accessed. See `BLOCK_DECODE.md` and `OPTIMIZATION_STATUS.md`.

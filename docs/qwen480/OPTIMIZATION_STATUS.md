# Qwen480 lossless-cache optimization status — 2026-12-20 IST

Repository: `ahmednabeelshah/vincent-ai`  
Branch: `research/qwen480-lossless-cache-20261220`  
Latest code commit: `331e3db498d30254c8d90bbf0864b298b478af30`  
No main merge or production deployment.

## Executive status

The CPU research branch now has exact speculative block parity, adaptive proposal sizing, cross-token expert-union reuse, and next-layer/next-expert asynchronous prefetch. The new prefetch path is exercised through the real `TensorStore` and `RangeClient` classes against a local synthetic range server. No Qwen480 full-model improvement has been measured; the BF16 streaming bottleneck remains.

## Verified changes and evidence

| Mechanism | State | Evidence / limitation |
|---|---|---|
| Original BF16 weights / pinned revision | Preserved | No real-weight files or model checkpoint changed; revision `9d90cf8fca1bf7b7acca42d3fc9ae694a2194069`. |
| Parallel HTTP range reads | Existing | `TensorStore` uses a bounded `ThreadPoolExecutor`, coalesced shard ranges and pending-future deduplication; prior throughput measurements are recorded in `RESULTS.md`. |
| Next-layer shared-weight prefetch | Extended in block prototype | `decode_block` now schedules next-layer attention weights and final norm/head through `store.prefetch`. |
| Expert-union prefetch | Extended in block prototype | It derives the exact union from router-selected experts, schedules the configured window and one look-ahead expert; expert arithmetic remains the original ordered per-token path. |
| Actual prefetch API integration | Synthetic CI verified | Run `50571059607`: local HTTP fixture, `TensorStore` with four workers, window two; exact serial/block logits and KV, unchanged caller prefix, all pending futures resolved. Marker: `tiny TensorStore speculative block: exact serial logits/KV; thread-pool prefetch futures resolved; pending=0`. This is not remote-model throughput evidence. |
| Speculative decode correctness | Synthetic CI verified | Eager and SDPA block inputs 1–8 exact logits/KV; all-accept, first/later reject, resume, EOS and immutable-prefix checks. |
| Adaptive block sizing | Prototype implemented | Uses only verified accepted/proposed/stopped receipts; grows after full acceptance, shrinks after rejection, does not tune on EOS. Maximum seven guesses plus pending token. Not wired to the Qwen480 stage runner. |
| Expert union with distinct token IDs | Synthetic CI verified | Eight unique token IDs: serial 144 expert tensor reads versus 33 in block mode (11 layer/expert pairs × gate/up/down); exact logits/KV. Tiny model only. |
| Prefix computation reuse | Existing + tested | KV is carried across decode calls; block verification clones tentative KV and preserves caller prefix. Checkpoint identity validation remains in force. No separate persistent cross-request prefix cache added. |
| Disk/shared RAM cache | Existing real-layer measurements | One-layer probe 50566334113 saved transfer bytes but was slower; one-layer RAM probe 50568129111 improved elapsed time by 15.0% within that paired run. Neither is full-model evidence. |
| Lossless weight compression | Not implemented | The range client explicitly requests `Accept-Encoding: identity`, rejects non-identity `Content-Encoding`, and validates exact `Content-Range` byte offsets. Client-side compression after range retrieval cannot reduce transferred bytes. Useful compression would require a new precompressed original-BF16 artifact plus a range index and exact decompression/hash verification. No full original-weight transformation/materialization or compressibility measurement is allowed/available under the present restrictions, so no compression ratio is claimed. |
| End-to-end Qwen480 performance | Not verified | No full-model run after cache/block work; no quality/throughput or coding-task uplift claim. |

## Exact latest CI receipts

- Prior block decode baseline `50569461841`: SUCCESS; 12 cache contracts, 48 pytest tests, 7 subtests. Synthetic tiny model only.
- Adaptive sizing `50570014483`: SUCCESS; 12 cache contracts, 64 pytest tests, 7 subtests.
- Diverse token/expert union `50570450533`: SUCCESS; 12 cache contracts, 67 pytest tests, 7 subtests.
- Bounded look-ahead prefetch `50570692434`: SUCCESS; 12 cache contracts, 68 pytest tests, 7 subtests. Scheduling assertion only; local prefetch integration had not yet been collected in this run.
- Local HTTP + actual TensorStore prefetch integration `50571059607`: SUCCESS; 12 cache contracts, **69 pytest tests, 7 subtests**. Exact test log marker and clean zero-pending-futures receipt are recorded in `docs/qwen480/receipts/cache-contract-tensorstore-prefetch-50571059607.json`.

All use GitHub-hosted free CPU runners, pinned CPU PyTorch, `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. Test fixtures generate tiny weights locally; they do not access the Qwen480 checkpoint.

## Real-weight evidence — preserve limitations

The original complete-model baseline is still approximately 190.3 seconds per decode token and 69.08 GB of source bytes per token at roughly 363 MB/s; realistic prompt prefill is at least 44 minutes. No new full-model execution has occurred.

- Disk cache, layer 31 (run `50566334113`): cached B saved approximately 329 MB of network transfer (about 1.084 GB to 755 MB) but warm cached elapsed time was 4.634 s versus 4.078 s uncached (+13.6% slower).
- Shared-RAM cache, layer 31 (run `50568129111`): warm B was 5.2904 s versus 6.2238 s uncached (15.0% faster; 1.176×) within the paired run; around 329 MB saved, no disk writes, exact within-run layer/router/KV/used-weight hashes.
- Cross-run reproducibility: all 33 B used-weight digests, router-logit digest, expert IDs and K-cache digest match between those receipts, but V-cache and output digests differ. Hidden-input/V-projection digests and CPU backend metadata were not recorded; root cause remains unknown. Both one-off probes are consumed. Do not rerun.

The layer cache measurements cannot be multiplied into a full-model speed claim. 15-minute and 30-minute execution feasibility remains unproven and inconsistent with the current transfer/pre-fill evidence.

## Hard stop / next permissible work

Continue only with offline/synthetic GitHub CPU tests and code review. Do not download/stream more Qwen480 weights, repeat either consumed layer probe, run a 100-token or full-model benchmark, or submit additional real-weight work without a fresh explicit authorization and a bounded reviewed plan. No GPU, paid compute, Databricks, local heavy computation, quantization, pruning, model/checkpoint modification, Qwen-to-native integration, autonomous controller activation, production deployment or main merge.

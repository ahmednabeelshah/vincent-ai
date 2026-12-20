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


## Additional execution cycle — 2026-12-20

### Exact benchmark and independent prefetch isolation

- Run [50571855787](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50571855787), exact commit 5bddb99d3218e13b3f791a2805666234e3cfb8ea: 12 contract tests, 71 pytest and 7 subtests passed. Combined tiny local-HTTP serial/block benchmark: eager median 0.156719 s vs 0.047127 s and SDPA 0.154443 s vs 0.045907 s. Bytes including prefix: 1,868,728 serial vs 532,984 block. Exact logits/KV. This combines block weight reuse/expert union with prefetch; not an isolated prefetch claim. Receipt: receipts/synthetic-combined-block-benchmark-50571855787.json.
- Run [50573037490](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50573037490), exact commit 7de9b48ab85b424c9a6e75d93ab3081e015e7ada: 12 contracts, 87 pytest, 7 subtests. Same eight-token block decoder, only speculative look-ahead scheduling toggled, 4 workers, window 2, 2 ms injected local HTTP GET delay. Eager 0.097663 s disabled vs 0.070430 s enabled (1.3867x); SDPA 0.099617 s vs 0.071343 s (1.3963x). Bytes exactly 304,192 in both modes; requests 40 -> 39; exact logits/KV, unchanged prefix, zero outstanding futures. Synthetic injected-latency fixture only. Receipt: receipts/synthetic-isolated-prefetch-50573037490.json.

### Synthetic generation and exact prefix reuse

- Adaptive block sizing is now integrated into generate_greedy_adaptive for the synthetic workflow. It drafts from non-overlapping prompt lookup, target-verifies every proposal, updates size only from verified acceptance, and resumes after rejection using the true token and committed KV. No real-model acceptance rate is inferred.
- PrefixKVCache is an in-process bounded LRU. Its key binds model revision, config/tokenizer digests, attention mode and full prompt IDs. It clones tensors on put/get; changed prompt/attention cannot reuse an entry. It is not persistent across process restarts.
- Block decode now uses one batched embedding-row lookup with token views and selected expert slot indices instead of temporary one-hot route masks. It retains serial per-token attention/expert arithmetic and ascending expert accumulation order.

### CPU, reproducibility, and lossless codec

- Run [50573416960](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50573416960), exact commit f52bf1439e59e954cba56fcece81d749dece0705: 12 contract tests, 90 pytest, 7 subtests passed.
- CPU thread sweep at Torch 1/2/4 threads had repeat-exact and cross-thread-exact output/KV digests for both eager and SDPA on the tiny in-memory fixture. Runtime metadata captures CPU count, PyTorch version, Torch thread/interop counts, OMP/MKL/OpenBLAS, MKLDNN, deterministic flag and FP32 matmul precision. Micro-timings are fixture-scale and do not measure 480B utilization.
- q480.repro.ActivationDigestTrace can hash hidden input, V projection, V cache, attention context and layer outputs and records runtime metadata. Historical actual-layer V-cache/output mismatch remains undiagnosable from the existing receipts; no consumed probe was repeated.
- Experimental q480.lossless adds independently compressed zlib blocks, original/compressed SHA-256, length/framing checks and block-level decode. The 50573416960 fixture transformed only 8,192 generated random BF16 bytes into 6,586 bytes and restored them exactly. This is not pretrained-weight compressibility evidence and is not integrated into RangeClient.
- CPU compute/memory changes: one block embedding retrieval rather than per-token calls; no one-hot masks; expert work remains ordered per token for exactness. No full-model CPU speedup claim.

### Agent, integration, and controller contracts

- q480.agentic: bounded allowlisted repository context reads with traversal/symlink/budget checks; task decomposition; callback-driven test/repair/independent verification with rollback; atomic bounded JSON research memory. These are offline orchestration primitives, not Qwen-generated code.
- q480.integration: isolated task/result envelopes, operation and branch allowlists, result acceptance and knowledge-transfer review gates, checkpoint identity/cursor continuity. No native interface or production link is activated.
- q480.controller: durable flock-locked JSON queue, duplicate task ID protection, priority, expiring worker leases, retry/recovery, CPU/$0/memory admission and evidence promotion gates. Production/main/native/controller targets always remain blocked by code.
- Transfer-only 100-token estimate using 960,309,750,784 prompt bytes + 69,082,553,344 bytes/token x 100 at 363,020,000 bytes/s: about 21,675 s (6.02 h). Rough required throughput is 8.74 GB/s for 15 minutes or 4.37 GB/s for 30 minutes, before computation and overhead. This is calculated from historical receipts, not a new full-model benchmark; 15/30-minute controller admission remains blocked.

### External resource check

See INFRASTRUCTURE_LIMITS.md. Checked always-free storage ceilings (Google Cloud 5 GB-months; RunPod Global Volume first 100 GB; GitHub Actions cache 10 GB/repository) do not fit a 960.3 GB checkpoint. QwenCloud lists the Qwen3-Coder-480B model but its published quota is temporary, region-limited, payment-information-dependent and chargeable after depletion/expiry; it is not an approved GitHub-CPU research route.

### Verified boundaries

No original Qwen480 weights were read or modified in these cycles. No new actual-layer probe, full-model forward, token benchmark, hosted inference request or full-weight transformation was run. No native checkpoint/architecture or production/Vercel/main change. Full-model latency, coding accuracy and realistic 15/30-minute feasibility remain unverified and blocked.


## Follow-up transport architecture decision — 2026-12-20

The next quality-preserving research direction is **reduce avoidable transfers and overlap required transfers with compute**, not alter BF16 values:

1. **Route-aware exact-range planning:** build the next decode step's shared-weight and likely expert byte-range plan from the pinned router receipt; coalesce adjacent ranges only when the resulting exact tensor spans are unchanged. Retain stable expert boundaries and exact per-tensor SHA-256 verification.
2. **Bounded multi-stage prefetch:** prioritize mandatory shared tensors, then route-selected expert ranges, then one-step lookahead. Dynamically reduce prefetch depth when the in-flight queue, cache pressure or bandwidth contention grows. Prefetch is advisory; missing data falls back to the exact demand read.
3. **Transfer/compute overlap:** use a bounded producer-consumer pipeline with backpressure and cancellation of stale lookahead, while keeping each token's original arithmetic order and waiting for every required tensor before execution.
4. **Cross-token reuse:** keep only exact model-revision-bound shared/expert ranges and prefix KV; persist only if the backing store is private, capacity-verified and hash-verified. Process-local RAM and ephemeral GitHub runner disk are not a durable cross-run cache.
5. **Transport telemetry:** separate wire bytes, unique tensor bytes, duplicate bytes, cache hits, request count, queue wait, transfer time, decode time, and hash verification time. Report cold and warm results separately.

**Rejected as unproven/unauthorized:** zlib/BF16 weight compression (only random synthetic bytes were tested); reduced precision, quantization, pruning, distillation, speculative execution as a real-model acceleration claim, multi-account storage, or hosted APIs with unverified zero-cost/precision guarantees.

**Execution boundary:** no new Qwen weight download/stream or full-model benchmark is authorized by this design note. Continue only synthetic fixtures and offline free GitHub CPU contract tests until a fresh explicit bounded real-weight authorization. No full-model acceleration, numerical parity or 15/30-minute cadence claim is made.


## Bounded prefetch and transport accounting — 2026-12-20

Implemented on the full-cache branch after the route-stable range work:

- `TensorStore(..., prefetch_window=2)` bounds active speculative shard jobs; values must be integers from zero through worker count. Excess lookahead is skipped, not queued.
- Completed futures release their prefetch slots even if never consumed. Name-to-future references remain available so a later demand can reuse a completed speculative result.
- New lookahead cancels queued stale jobs that cannot serve the current demand set. Running jobs are not force-killed; cancellation is best-effort and never invalidates a required tensor.
- `get_many` is demand-first: when the prefetch window is full, missing demanded tensors load directly and synchronously rather than being dropped or blocked behind speculative capacity.
- `transport_snapshot()` separates measured wire bytes from unique tensor payload bytes and exposes request/retry/resolution counts and queue counters. `wire_minus_unique_tensor_bytes` includes headers, coalescing gaps, retries and other overhead; it is not an exact duplicate-byte counter.
- New offline tests cover the window cap, demand fallback, zero-window behavior and stale queued cancellation: `experiments/qwen480/tests/test_prefetch_window.py`.

Code commits: `5edce81a11050e92a5f962ae7e308d65fba8b6da`, `6a5c9fb94a00332e2cb1387ce053ec5d715eeb2e`, `a01369be4375137762e8448ae905838540fa5bf5`, `25ff6b4ac56cbb5f62a975c7402a6f1397561268`.

**Verification status:** no GitHub Actions run is associated with the new head yet; the tests are committed but not executed/verified. This is code-level transport engineering only, not full-model acceleration or real-weight parity. No real-weight reads or benchmark were started. Fresh explicit owner approval is still required before any bounded real-model benchmark.


## Bounded benchmark proposal — owner approval only

See `docs/qwen480/OWNER_APPROVAL_BENCHMARK_PLAN_20261220.md` (commit `86ca7e24e89d223022c1aada0ca30e685a73fa1b`). Proposed one-shot diagnostic: pinned BF16 revision, new deterministic prompt, max 4 tokens, 1,800-second wall limit, 320 GiB wire ceiling, 4 GiB shared + 2 GiB expert cache, free CPU only, exact per-layer/KV parity and no retry. This is explicitly not a coding-quality or controller benchmark. No approval signature or prompt digest exists; no run was submitted.

The new bounded-prefetch test workflow is committed but has no returned Actions run ID. Tests are therefore **not verified**. Do not treat the implementation as benchmark-ready until the synthetic tests pass on the exact code head. No real model bytes were read.

## Verified bounded-prefetch CI and benchmark authorization — 2026-12-20

The bounded-prefetch completion callback now admits completed speculative tensors to the bounded LRU and clears pending references, including immediate future completion. Pending mappings are populated before callback registration. Five synthetic contract tests pass in GitHub Actions run 50649479051 at commit 673401ab7456f734df740b77021f860e2535d19d (CPU-only PyTorch 2.10.0+cpu; 0.002 seconds test execution). Earlier failures were fixed: unsupported torch 2.6 wheel, then string-valued test fixtures in callback tests.

Verified tests cover bounded admission/demand fallback, zero-window demand reads, queued stale cancellation, completed result cache reuse and pending cleanup, and fast completion cleanup. This validates scheduler correctness and synthetic cache reuse only. No real-model throughput or end-to-end transport acceleration has been measured.

The owner explicitly authorized the proposed four-token BF16 diagnostic in chat on 2026-12-20. Exact prompt and digest are in OWNER_APPROVAL_BENCHMARK_PLAN_20261220.md. Do not submit until independent signing and Databricks provider PREPARE/lease controls validate. No real model bytes have been read.

## Owner-authorized Qwen run 004 — pending receipt

Free CPU preflight passed on code head f72ef406ff56e7df8f57a4606857920cff5de103: full suite run 50651228113 (126 tests + 29 subtests), plus bounded prefetch/byte-budget contracts and route-stable parity. Owner authorized one four-token BF16 diagnostic in chat; request 004 was submitted once in experiments/qwen480/requests/004.json, workflow run 50651448167. The real job is still in progress at this update; no final receipt or measured result is available yet.

Run caps: free ubuntu-24.04 CPU; 30-minute real-job timeout; 25-minute step/deadline; 4 tokens; 319 GiB response-body cap with 1 GiB protocol overhead reserve; 4 CPU threads; 4 GiB tensor LRU; 2 GiB temporary repeat-admission disk cache; 4 workers; prefetch window 2; one range attempt; no checkpoint/resume/artifact. Do not rerun or retry. A partial result must remain INCOMPLETE and is not a coding-quality benchmark.


## Qwen run 004 outcome — 2026-12-20

The single owner-authorized four-token BF16 run (GitHub Actions 50651448167) ended INCOMPLETE_TIMEOUT: stage step exited 124 after 1,500 seconds. Ten of 62 layer comparisons completed; all ten were bit-identical against official eager reference (max_abs=0, n_diff=0, router logits and expert order identical). No output token was generated and no complete forward pass finished.

No standard stage receipt was emitted, so response-body bytes, cache counters and prefetch savings are unavailable. The workflow found no checkpoint files; no checkpoint/artifact was uploaded. A sanitized manual timeout-evidence record is committed at receipts/004-owner-approved-four-token-bf16-timeout.json.

This is partial numerical parity evidence only. It does not validate end-to-end transport acceleration, full-model parity or coding quality. Run 004 is consumed; do not retry or resume. Further real-weight reads require fresh explicit owner authorization and a new resource/time envelope.

## Timeout fallback hardening and final test status

The CI driver now creates a sanitized partial receipt after a stage timeout, extracting only literal per-layer rows with ast.literal_eval, hashing the log, recording known limits and leaving unavailable response-body/cache counters null. It clears stale output before running to avoid stale receipt reuse. Offline tests: run 50654662387, 6 byte-budget + 2 timeout-receipt tests passed. Full Qwen test suite: run 50654662414, 128 tests + 29 subtests passed in 29.59s; py_compile and deployment-isolation checks passed. No further real model run was started after run 004 was consumed.

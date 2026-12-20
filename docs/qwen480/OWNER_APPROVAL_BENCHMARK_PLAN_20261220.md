# Qwen480 bounded real-model benchmark — owner approval packet

**State: OWNER-AUTHORIZED IN CHAT / NOT SUBMITTED.** The owner explicitly authorized this four-token BF16 diagnostic on 2026-12-20 within the limits below. No weight read, network request, model execution or benchmark reservation has been initiated.

## Why a new approval is required

The prior full-cache request 003 is consumed and must not be repeated. Its real-weight receipt completed one full 62-layer BF16 forward with exact layer parity, but the second token stopped at 53/62 layers after the 660-second cooperative deadline. It transferred 121,963,573,950 wire bytes, reached 184.51 MB/s effective throughput and peaked at 4,126.9 MiB RSS. It is not a successful multi-token or coding-quality benchmark. No result from that run authorizes another read.

The bounded-prefetch implementation passed the free CPU GitHub Actions synthetic suite: run 50649479051, commit 673401ab7456f734df740b77021f860e2535d19d; all five tests passed. This authorizes proceeding to the provider's PREPARE stage only; it does not override independent signing, custody or Databricks submission controls.

## Proposed one-shot run

| Parameter | Proposed bound |
|---|---|
| Model | Existing official Qwen3-Coder-480B-A35B-Instruct BF16 checkpoint |
| Revision | Exact pinned revision 9d90cf8fca1bf7b7acca42d3fc9ae694a2194069 |
| Execution | GitHub Actions public free CPU runner (`ubuntu-24.04`), 4 logical CPU threads; no GPU, paid compute, hosted inference or local heavy execution |
| Prompt | A new, short deterministic coding prompt (not the consumed def probe); pin exact UTF-8 bytes and SHA-256 in the approval |
| Prompt SHA-256 | `3cfab23506323df5315887e33a2cf54d70d0f4ff408e472620f149152d084be5` (201 UTF-8 bytes) |
| Generation | Maximum 4 new tokens; greedy decode; official tokenizer; no sampling |
| Time ceiling | 1,800 seconds job wall clock including setup/finalization; real job timeout 30 min, stage step timeout 25 min and model forward deadline 25 min |
| Network ceiling | 320 GiB total envelope; hard cap 319 GiB (342,523,641,856 bytes) on cumulative HTTP response-body bytes, reserving 1 GiB for headers/control/TLS overhead. Body bytes are metered exactly; protocol overhead is not individually metered. |
| CPU/RAM | Free CPU runner, OMP_NUM_THREADS=4; 4 GiB TensorStore LRU RAM cache + 2 GiB temporary disk range cache with repeat admission; record actual cgroup and RSS; no cache outside ephemeral runner |
| Concurrency | One process, one request, no duplicate retry; bounded range workers and prefetch_window=2 |
| Precision | Original BF16 only; no quantization, compression, pruning, distillation or model rewrite |
| Output | Sanitized token IDs/count, per-layer comparison-row SHA-256 and rows, response-body/cache/prefetch telemetry, timings, CPU/RSS, exact code SHA and prompt digest |
| Cleanup | Remove ephemeral runner cache/work directory at job end; do not persist private weights or signed URLs in public artifacts/logs |

The 319 GiB response-body ceiling is enforced before each HTTP read using concurrent byte reservations; one range attempt is permitted and retries are disabled. The remaining 1 GiB is a conservative protocol-overhead margin, not a separately measured wire counter. Historical two-token traffic was about 122 GB and did not complete the second token; four tokens are intended only as a bounded transport/forward correctness probe. This cannot demonstrate useful coding-task completion, model quality, sustained token throughput or 15/30-minute service readiness.

## Mandatory acceptance and abort rules

1. Exact bounded-prefetch/byte-budget code head f72ef406ff56e7df8f57a4606857920cff5de103 passed verified free-CPU CI on 2026-12-20: full suite run 50651228113 (126 tests + 29 subtests), bounded prefetch/byte-budget run 50651228135 (5 + 6 tests), route-stable parity run 50650606204 (1 passed), and shard metadata dedup run 50650606269 (success). Any code change requires a new pass.
2. Owner authorization was explicitly provided in chat on 2026-12-20. It binds the exact code SHA, model revision, prompt SHA-256, token limit, byte limit, deadline, cache budgets and expected output schema. This is a public, read-only diagnostic on a free runner with no checkpoint write; the independent signer remains mandatory for native custody/adaptation, not this one-shot Qwen read.
3. Verify the source resolves to the pinned revision over HTTPS; verify every required tensor's exact byte range and SHA-256; retain official BF16 arithmetic and route order.
4. Abort immediately on revision mismatch, non-HTTPS redirect, content-range/hash mismatch, cache corruption, parity divergence, memory/CPU admission failure, timeout or 320 GiB ceiling. Do not retry or resume with a different prompt.
5. Compare exact per-layer outputs/logits and KV digests against the official eager reference for every completed layer/token. Incomplete token or layer means INCOMPLETE, not success.
6. Record cold-cache and warm-cache metrics separately. Report wire bytes, unique tensor bytes, range requests/retries, cache hits, prefetch skipped/cancelled, transfer time, compute time, queue wait and RSS. Do not infer duplicate bytes from wire-minus-tensor difference.
7. Do not enable the Qwen controller or claim coding quality from this four-token run. A separate, materially longer coding evaluation would require a new budget and approval; current historical transfer rates make that unsuitable for a short free CPU job.

## Approval record (must be completed outside this repository)

- Approver identity and authority:
- Exact code commit SHA:
- Owner authorization: explicit in chat, 2026-12-20 (this does not substitute for provider-side external signature)
- Exact prompt bytes SHA-256: 3cfab23506323df5315887e33a2cf54d70d0f4ff408e472620f149152d084be5
- Model revision:
- Maximum new tokens: 4
- Maximum wall time: 1,800 seconds
- Maximum wire bytes: 343,597,383,680
- CPU-only/free execution confirmed: GitHub public ubuntu-24.04 runner; 4 CPU threads; no GPU or paid runner
- Request arguments: --workers 4 --cache-gb 4 --disk-cache-gb 2 --disk-cache-admission repeat --window 2 --new-tokens 4 --compare --attn eager --keep-layer-rows --deadline-minutes 25 --max-response-bytes 342523641856 --max-range-attempts 1
- Checkpoint/resume: disabled; no artifact upload expected
- Date/time and expiry: one-shot push on 2026-12-20; no retries/resume

The owner's in-chat authorization is present. The exact code head has passing full-suite, prefetch/byte-budget, route-stable parity and shard metadata CI receipts. The run uses only the existing public free GitHub Actions CPU runner, performs no checkpoint writes, has no retries/resume and enforces a 319 GiB response-body cap. The one-shot request may now be submitted.


## Execution outcome

Owner authorization was used exactly once in GitHub Actions run 50651448167. The free CPU job ran 1,500 seconds and exited 124 on the configured step timeout. Ten of 62 layer comparisons completed with exact eager-reference parity (max_abs 0, n_diff 0, router logits and expert order identical); zero output tokens were generated. No full four-token benchmark completed. Response-body bytes and cache telemetry are unavailable because the normal stage receipt was not written. No checkpoint/artifact was produced. See sanitized evidence at `docs/qwen480/receipts/004-owner-approved-four-token-bf16-timeout.json`.

**Final status: INCOMPLETE; request 004 is consumed.** No retry/resume is authorized. This does not establish end-to-end transport acceleration or coding quality. A further real-model run requires fresh explicit owner authorization and a revised, independently bounded resource/time envelope.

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
| Execution | Existing authorized free public CPU route only; no GPU, paid compute, hosted inference or local heavy execution |
| Prompt | A new, short deterministic coding prompt (not the consumed def probe); pin exact UTF-8 bytes and SHA-256 in the approval |
| Prompt SHA-256 | `3cfab23506323df5315887e33a2cf54d70d0f4ff408e472620f149152d084be5` (201 UTF-8 bytes) |
| Generation | Maximum 4 new tokens; greedy decode; official tokenizer; no sampling |
| Time ceiling | 1,800 seconds wall clock, including setup and finalization |
| Network ceiling | 320 GiB total wire bytes, including metadata, retries and range overhead |
| CPU/RAM | Standard free CPU runner; no more than 4 logical CPUs; record actual cgroup and RSS; no more than 4 GiB shared cache + 2 GiB expert disk cache; no cache outside ephemeral runner |
| Concurrency | One process, one request, no duplicate retry; bounded range workers and prefetch_window=2 |
| Precision | Original BF16 only; no quantization, compression, pruning, distillation or model rewrite |
| Output | Sanitized token IDs/count, per-layer parity digest, source-byte and cache telemetry, timings, CPU/RSS, exact code SHA and prompt digest |
| Cleanup | Remove ephemeral runner cache/work directory at job end; do not persist private weights or signed URLs in public artifacts/logs |

The 320 GiB ceiling is a hard abort threshold, not a throughput target. Historical two-token traffic was about 122 GB and did not complete the second token; four tokens are intended only as a bounded transport/forward correctness probe. This cannot demonstrate useful coding-task completion, model quality, sustained token throughput or 15/30-minute service readiness.

## Mandatory acceptance and abort rules

1. Exact current branch code head 673401ab7456f734df740b77021f860e2535d19d has passing verified free-CPU CI (run 50649479051). Any code change requires a new pass.
2. Approval must bind the exact code SHA, model revision, prompt SHA-256, token limit, byte limit, deadline, cache budgets and expected output schema.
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
- CPU-only/free execution confirmed:
- Date/time and expiry:
- Signature validated against the independently provisioned owner key:

The owner's in-chat authorization is present and the synthetic test receipt is successful. The independent owner signature and Databricks provider-side approval/lease are still absent. Do not submit or fetch weights until those mandatory controls validate.

# Qwen480 bounded real-model benchmark — owner approval packet

**State: NOT AUTHORIZED / NOT SUBMITTED.** This is a proposal only. No weight read, network request, model execution or benchmark reservation is initiated by this document.

## Why a new approval is required

The prior full-cache request 003 is consumed and must not be repeated. Its real-weight receipt completed one full 62-layer BF16 forward with exact layer parity, but the second token stopped at 53/62 layers after the 660-second cooperative deadline. It transferred 121,963,573,950 wire bytes, reached 184.51 MB/s effective throughput and peaked at 4,126.9 MiB RSS. It is not a successful multi-token or coding-quality benchmark. No result from that run authorizes another read.

The newly committed prefetch-window implementation has only code-level/synthetic tests; it has no verified CI receipt yet. Run those tests first. Owner approval should be based on the exact tested code head, not this plan alone.

## Proposed one-shot run

| Parameter | Proposed bound |
|---|---|
| Model | Existing official Qwen3-Coder-480B-A35B-Instruct BF16 checkpoint |
| Revision | Exact pinned revision 9d90cf8fca1bf7b7acca42d3fc9ae694a2194069 |
| Execution | Existing authorized free public CPU route only; no GPU, paid compute, hosted inference or local heavy execution |
| Prompt | A new, short deterministic coding prompt (not the consumed def probe); pin exact UTF-8 bytes and SHA-256 in the approval |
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

1. Exact current branch code head and all synthetic transport tests must have passing, verified free-CPU CI before owner approval.
2. Approval must bind the exact code SHA, model revision, prompt SHA-256, token limit, byte limit, deadline, cache budgets and expected output schema.
3. Verify the source resolves to the pinned revision over HTTPS; verify every required tensor's exact byte range and SHA-256; retain official BF16 arithmetic and route order.
4. Abort immediately on revision mismatch, non-HTTPS redirect, content-range/hash mismatch, cache corruption, parity divergence, memory/CPU admission failure, timeout or 320 GiB ceiling. Do not retry or resume with a different prompt.
5. Compare exact per-layer outputs/logits and KV digests against the official eager reference for every completed layer/token. Incomplete token or layer means INCOMPLETE, not success.
6. Record cold-cache and warm-cache metrics separately. Report wire bytes, unique tensor bytes, range requests/retries, cache hits, prefetch skipped/cancelled, transfer time, compute time, queue wait and RSS. Do not infer duplicate bytes from wire-minus-tensor difference.
7. Do not enable the Qwen controller or claim coding quality from this four-token run. A separate, materially longer coding evaluation would require a new budget and approval; current historical transfer rates make that unsuitable for a short free CPU job.

## Approval record (must be completed outside this repository)

- Approver identity and authority:
- Exact code commit SHA:
- Exact prompt bytes SHA-256:
- Model revision:
- Maximum new tokens: 4
- Maximum wall time: 1,800 seconds
- Maximum wire bytes: 343,597,383,680
- CPU-only/free execution confirmed:
- Date/time and expiry:
- Signature validated against the independently provisioned owner key:

No approval signature is present. Do not submit until the approval is complete and the branch's test workflow has a verified success receipt.

# Qwen480 measured feasibility — 2026-12-20

Real layer 31 (synthetic hidden inputs) RAM-only test [50568129111](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50568129111) passed 37 offline tests and 7 subtests, budget and exact cached/uncached output, KV, router and used-weight parity. Warm B 5.2904 s vs uncached B 6.2238 s (15.0% elapsed reduction, 1.1764x speedup). RAM hits 3, 329,146,880 bytes saved, zero cache disk writes, peak RSS 2021.1 MiB. Total source bytes 2,926,147,873, zero retries, $0. [Sanitized receipt](receipts/real-layer-shared-ram-50568129111.json). No full-model speed claim.

Compared with previous real disk probe 50566334113: selected experts, router hashes and used tensor digests for B match across the two runs, but the uncached B output hash and V-cache hash differ across runs. Cause/magnitude not established; do not claim cross-run bitwise determinism. Cache parity is exact within each run.

## Optimistic scenario, not a new model benchmark

Historical complete ten-token BF16 run 50533951985 had a four-token prompt,
162,991,309,704 prefill network bytes and 69,082,553,344 bytes for each decode
step at ~363.02 MB/s effective decode throughput. Offline evaluator
`q480.cadence` reads that receipt, credits full resident-cache capacity every
decode (optimistic), omits computation, disk/IO, setup and scheduling, and
uses the short cold prompt even though real coding prompts are longer.
Output-token target of 100 is an illustrative coding task, not a fixed owner
requirement.

| Target | Assumed resident cache | Transfer-only projected time | Required effective bandwidth | Optimistic generated tokens within target |
|---|---:|---:|---:|---:|
| 15 min | 512 MiB RAM | 5.32 h | 7.72 GB/s | 3 |
| 30 min | 512 MiB RAM | 5.32 h | 3.86 GB/s | 8 |
| 15 min | hypothetical 8 GiB disk + 512 MiB RAM | 4.67 h | 6.78 GB/s | 3 |
| 30 min | hypothetical 8 GiB disk + 512 MiB RAM | 4.67 h | 3.39 GB/s | 9 |

Capacity credit is theoretical, not measured full-model reuse. Effective
rate is observed, not an absolute provider limit. None qualifies a coding
controller; actual full-model inference under the new policy remains
unmeasured. A feasible same-precision service needs materially more resident
storage/compute or a relaxed cycle; no such zero-cost resource has been
verified. Both bounded probes are consumed. No recurring or large public
runner experiment is admitted on this evidence.

After checkout, offline calculation (no model files, no network):

```sh
cd experiments/qwen480
python3 -m q480.cadence ../../docs/qwen480/receipts/004b-ten-tokens-sdpa.json --output-tokens 100 --deadline-minutes 15 --resident-mib 512
```

The estimator always returns BLOCKED_NO_REALISTIC_CODING_CYCLE_EVIDENCE,
including when a mathematical scenario fits; it is not an authorization
service or controller. No production changes.

## Cross-run BF16 reproducibility investigation — 2026-12-20

The two already-consumed layer-31 receipts were re-opened and compared without rerunning or fetching weights:
- Disk-cache probe [50566334113](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50566334113), uncached B: output SHA-256 `6f89ee938929d58e0b2a1a7c7df725157221aecebf4df0af8e5f9927c9ea059b`; K-cache `65e1988c033fe311d9ebfe0931ece9878988e66e4c6c7ad2c80bc3c8925db2a4`; V-cache `2494efacee865a732e7055cf8304d243370d3fa9e750e9bf28978f0540e78f6b`.
- Shared-RAM probe [50568129111](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50568129111), uncached B: output SHA-256 `d0bfc825a0861f5b2c313a697d2a9bd1c8ae3f92d46a01a983e8997ff6165ede`; K-cache is exactly the same as above; V-cache `9beb1d398815c78cb5b5741ab6d21ab8916b810e17433efadc4b66e872ecc169`.

**Verified across those receipts:** all 33 used model-tensor names and SHA-256 digests for B match; router-logit digest and selected expert IDs match; K-cache digest matches. **Unresolved:** V-cache and final output digests differ. Both probe requests use the same pinned revision, layer, SDPA mode, worker count, window, and deterministic synthetic input seeds. Neither receipt records a hidden-input digest, V-projection intermediate, CPU model, or numerical backend/dispatch details, so the exact point/cause of divergence is not proven. Candidate areas include the V projection or a downstream value-path operation, but this is not a diagnosis.

Both probes are consumed under their one-run authorization; do not repeat them. The discrepancy remains an explicit reproducibility limitation. Within each run, warm-B and uncached-B outputs and K/V hashes match exactly. The measured RAM-only 15.0% improvement is therefore a within-run paired result only, not evidence of cross-run bitwise determinism.


## Recalculated full-checkpoint transfer bound — 2026-12-20

Using the pinned checkpoint's 960,309,750,784 prompt-prefill bytes, 69,082,553,344 source bytes per decode token, 100 output tokens and historical 363,020,000 bytes/s:

- Total modeled transfer: 7,868,565,085,184 bytes.
- Transfer-only time: approximately 21,675 s (6.02 hours).
- Required effective throughput: approximately 8.74 GB/s for 15 minutes or 4.37 GB/s for 30 minutes.
- Computation, queueing, decompression, cache misses, retries and scheduling are excluded.

This is a calculation over historical receipts, not a new full-model run or evidence that any cache achieves these bandwidths. Both 15-minute and 30-minute production controller gates remain BLOCKED.

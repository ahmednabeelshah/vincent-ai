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

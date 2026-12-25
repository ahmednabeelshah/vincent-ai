# CPU benchmark preparation — 2026-12-25

Status: reusable harness implemented and offline-tested; no actual V9B benchmark executed.

## Implementation

- Library: `vincent/frontier_autonomy/cpu_benchmark.py`
- Tests: `tests/test_cpu_benchmark.py`
- Exactly 50 measured prompts, with a separately repeated warm-up subset.
- CPU-only admission: model device must be independently observable and every observed parameter/device must be CPU. No CUDA/MPS fallback.
- Matched-run identity: SHA-256 fingerprints for the model, tokenizer, rendered prompt corpus (including expected-answer hashes), and generation configuration.
- Metrics: per-prompt and aggregate latency, p50/p95 latency, output tokens/s, optional streaming TTFT/decode tokens/s, token-output hashes, optional quality callback, and optional isolated peak RSS. An optional first-token logits callback computes stable softmax distributions and matched forward/reverse KL, symmetric KL and total variation; raw logits/probabilities are never serialized.
- RSS is accepted only when the caller declares `rss_scope="ISOLATED_ARM"`; process-wide high-water RSS is rejected as a per-arm memory claim.
- Reference/candidate comparison checks the same 50-prompt corpus, tokenizer, generation config, warm-up count and token budget; computes exact output matches, in-memory token edit similarity, latency speedup, throughput ratio and (when both callbacks are supplied) first-token KL/TV.
- Receipts contain hashes and aggregate/per-prompt metrics only. Raw prompts, expected answers, outputs and token IDs are not serialized. Token IDs remain only in the returned in-memory comparison object.
- No model loader, checkpoint I/O, writes, scheduler, provider, GPU, or external package was added. The harness is adapter-injected and can be wired into the protected native V9B workflow only after owner approval.
- KL/TV is not yet wired into this harness. The existing native V9B snapshot captures first-token logits, but no matched distribution comparator is integrated; do not report KL/TV until that adapter and its tests exist.

## Verification

Native adaptive validation [run 51730677637](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51730677637) succeeded:
- 86 Python tests passed, including 18 CPU benchmark tests.
- 16 Node tests passed, including checkpoint OAuth, bounded read-only adapter and Worker patch tests.
- 16 JARVIS tests passed from pinned isolated commit `239ad14` (13 kernel plus 3 integration-contract tests).

## Execution gates

- The existing native V9B state branch currently records H-004 as `INCONCLUSIVE` after all three seeds; H-006 is not accepted. The actual 50-prompt FPOC/reference V9B run, native-generator TTFT/decode measurement and FP32/BF16/INT8 quality comparison remain gated. The KL/TV comparator is implemented in the generic harness, but no actual V9B distribution values have been measured. Do not bypass the native H-004/H-006 continuation or single-lane admission.
- The exact immutable V9B release (release ID `484448688`) has an owner-authorized read exception only through the existing native workflow on standard GitHub-hosted `ubuntu-24.04` CPU runners, read-only and ephemeral, expiring 2027-01-01 00:00 IST. No direct ChatGPT/local download, cache, artifact, log or re-publication. Repository visibility remains unchanged.
- Existing native baseline receipt [run 51597202535](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51597202535) verified 645/645 exact restored tensors and a six-prompt matched restore comparison; it is a restore/baseline receipt, not the missing 50-prompt optimization benchmark.
- The existing native snapshot captures first-token logits, but its adapter is not yet wired to the generic KL/TV callback. Integration into `scripts/vincent_native_v9b.py` or execution on the actual checkpoint requires the existing stage gates and separate owner authorization. No protected native script was changed.

## Batch 3 is separate

The owner-pushed Batch 3 controller notebook is `notebooks/research/cpu_research_controller_v1.py`, commit `525ce9a7c35aecff22395fc5ea21b6ee1f9ce230`. Its file SHA-256 is `05c80dfc91685681ae9a0946404c21e96a06b0f8d3b1f84fd10d930fc43251dd`; the exact review bundle digest is `4b390336817b8900d3ef74c5c121029895e7159e5ef8d1f8cdf4d421c88fae01`. Reviewed-research CI run `51576855342` succeeded, and read-only `vincent_general_cpu_prepare` returned `READY` (`CPU`, paid compute false, `compute_submitted=false`). No Databricks job was submitted.

The separate probe notebook in PR #107 is not owner-reviewed or submitted. Latest reviewed-research run [51730677633](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51730677633) stopped at the exact-one `Vincent-Review` trailer gate because the latest PR commit has no owner-pushed review trailer. Earlier run [51729424595](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51729424595) passed that trailer gate but failed frozen archive integrity because the PR branch lacks the 56 KB source bundle. Neither gate was bypassed; the owner-pushed Batch 3 notebook is the admitted source.

# Qwen3-Coder-480B-A35B-Instruct lossless streaming inference (research)

Branch: `research/qwen3-coder-480b-streaming-20261219`. No production, no main merge, no GPU, no paid services.

## What this is

A byte-range streaming executor for the original BF16 weights of `Qwen/Qwen3-Coder-480B-A35B-Instruct`,
pinned to revision `9d90cf8fca1bf7b7acca42d3fc9ae694a2194069` (HF API sha and `x-repo-commit` header agree).
The model is never downloaded as whole shards and never instantiated: each tensor is fetched by HTTP `Range`
from the signed CDN URL, executed, and dropped.

* `q480/rangeio.py`: pinned-revision resolver, safetensors header parser with coverage/size validation,
  coalesced range reads, LRU RAM cache, background prefetch, SHA-256 ledger, optional double-fetch verification.
* `q480/engine.py`: native Qwen3-MoE forward (RMSNorm, GQA with q/k norm, RoPE theta 1e7, KV cache,
  softmax-then-top-8 routing with renormalisation, SwiGLU experts executed one at a time in ascending expert order,
  `index_add_` accumulation in BF16, final norm, lm_head), per-layer resumable checkpoints.
* `q480/official_ref.py`: drives the official `transformers` 4.57.1 `Qwen3Moe*` modules (meta device plus
  `load_state_dict(assign=True)`, lazy experts) with the same streamed tensors to prove numerical parity per layer.
* `q480/tinyfix.py`, `tests/`: tiny-config model written by `save_pretrained`, served by a local range server;
  bit-exactness against the official `Qwen3MoeForCausalLM` (logits, 6-token greedy generation with KV cache,
  checkpoint resume), router and expert and layer parity, stage-runner smoke tests.
* `run_stage.py`: real-weight stages `retrieval`, `router`, `expert`, `layer`, `full`.
* `ci_run.py` + `requests/*.json`: a committed request file triggers one stage on a free GitHub Actions runner
  (workflow `qwen480-streaming.yml`); results are posted to receipt issue 19 and committed under `docs/qwen480/receipts/`.

## Integrity model

Hugging Face publishes only whole-file LFS SHA-256 values, not per-tensor hashes. Evidence used:
header structure validation for all 241 shards (offsets contiguous, sizes equal shape x dtype, header coverage equals
`x-linked-size`), union of tensor names equals the index, sum of bytes equals `metadata.total_size`,
double independent fetch with fresh CDN resolution for sampled tensors, recorded per-tensor SHA-256, and one full shard
streamed through the same range client and compared with its LFS SHA-256.

## Claims policy

"Lossless" is claimed only as: bit-identical to the official BF16 `transformers` modules on identical weights and
inputs, for the layers and tokens actually measured (receipts). The full 480B model cannot be instantiated in the
official implementation on a 16 GB runner, so end-to-end official logits are not available for comparison.

## Optional byte cache (isolated lossless-cache branch)

The opt-in `--disk-cache-gb` option defaults to zero. When explicitly enabled
for the pinned public model, it creates a temporary process-local cache beneath
the work directory, capped by available disk with 1 GiB reserved. Exact original
byte ranges are SHA-256 checked on every hit; corrupt entries are discarded and
retrieved from the original source. Shared (attention, normalization, router and
head) ranges stay resident once admitted, while expert ranges may occupy spare
capacity without evicting shared weights. Independent double verification always
bypasses the cache and forces fresh source resolution. Cache metrics are included
in the stage receipt. No new weight downloads are triggered on this branch.

This is an engineering optimization, not a solved 480B inference service.
Even an ideal 8 GiB cache could save at most 8.59 GB of the observed 69.08 GB
streamed per decode token (assuming each range is requested once in that step).
At the previous observed throughput, the remaining network traffic alone is
about 167 seconds per token. Actual savings and throughput depend on cache
admission, repeat frequency, transfer patterns, and disk speed, and have NOT
been measured on the 480B model with this cache. No autonomous-controller
activation, deployment, paid service, or native training is authorized.

Synthetic regression workflow: `.github/workflows/qwen480-cache-contract.yml`.
The first prototype passed run 50564518881. Subsequent tests exercise the
cache contract and a tiny synthetic model, not the full 480B checkpoint.

## Verified cache and further safety hardening

Run [50564944425](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50564944425)
passed all 21 pytest regressions and a separate 8-test cache contract (overlapping
tests, not 29 unique tests). Tiny fixture cached/uncached logits and KV were
bit-identical; first-step logits matched official Transformers. Fixture network
bytes were 891,976 uncached and 310,280 cached (65.21% lower, measured with a
1 MiB cache). Receipt: docs/qwen480/receipts/cache-contract-50564944425.json.
This is not a measured 480B speedup.

Follow-up hardening verifies pinned response metadata, rejects malformed/oversized
range responses, retries resolution failures, revalidates prior-run header JSON,
avoids batch re-fetches when the RAM cache is smaller than a batch, and binds
checkpoint resumes to prompt, configuration metadata, revision, and attention mode.
Inconsistent KV lengths fail closed; legacy checkpoint artifacts without identity
metadata are not deleted or silently migrated. This detects torn checkpoint
state; it is not a guarantee of automatic recovery from every interrupted write.
Check the latest exact-commit CI before relying on these follow-up changes.

## Cache admission after actual layer 31 measurement

Run [50566334113](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50566334113):
actual pinned BF16 weights, synthetic hidden inputs, cached B and uncached B
identical (layer output, KV, router and used weight digests). Warm B network
754,974,720 bytes vs uncached B 1,084,200,448 bytes (-30.4%); warm B elapsed
4.634 s vs 4.078 s (+13.6%). Both inputs selected eight disjoint experts.
All three cache hits were shared-range hits (329,146,880 bytes); nine evictions.
Total successful source bytes 2,926,131,865, no retries, $0. This one-layer
experiment is not evidence of full inference throughput or coding accuracy.
Receipt: docs/qwen480/receipts/real-layer-cache-50566334113.json.

New `--disk-cache-admission shared-only` is the default when optional disk
caching is enabled for a new stage, admits only shared-weight ranges. Choose
`repeat` to admit a non-shared exact range on its second observed request
with bounded probation metadata, or `all` for legacy admission. The cache
still checks exact bytes/digests; the router and weights are unchanged.
Disk read/write time, bytes written, and admission bypasses are now recorded.
Existing async prefetch remains unchanged; no expert prediction or speculative
downloads are introduced. Synthetic replay uses scaled shared/expert sizes
and the real probe's disjoint routing pattern; model output is separately
tested on the tiny fixture. Do not claim actual 480B wall-time improvement
until another separately admitted measurement proves it.

The 4 GiB one-time real probe is consumed. This change triggers only offline
synthetic CPU tests. No new actual-weight experiment or controller launch.

## Shared-weight RAM tier

Optional `--shared-ram-cache-mib 512` keeps stable ranges in immutable checked
RAM with copies on read, eliminating disk operations for resident ranges.
Default zero. Admission is capped at 512 MiB for this reviewed experiment
profile and checks Linux available memory / cgroup v2 headroom. RAM budget
is resident bytes, not peak process memory. Non-shared ranges use the chosen
disk policy if disk is enabled; otherwise they stream uncached.

Run 50567345338 passed synthetic selective-admission parity, 34 tests and 7
subtests; scaled disjoint trace wrote 329 vs 1833 bytes with identical network,
0 vs 3 cache evictions. This does not establish actual wall-time improvement.

The distinct 002 probe compares real pinned layer 31 and the same two synthetic
hidden inputs under RAM-only shared admission versus uncached B. It is bounded
to 4 GiB charged source reads and requires all offline tests before starting.
No full model throughput or coding quality claim. Full model remains network
bound: using the prior measured 69.08 GB/token and 363 MB/s, even perfect
reuse of the entire 512 MiB resident cache on every token leaves roughly
68.55 GB and ~189 seconds of transfer alone (illustrative, not measured).
To produce 100 tokens in 15 minutes, the earlier active-byte volume would
require roughly 7.7 GB/s effective source bandwidth before prompt prefill and
compute. A layer-level optimization cannot clear this deployment gate.

Verified RAM-only probe and quantitative capacity/activation limitations: see `docs/qwen480/CADENCE.md`. The offline `q480.cadence` evaluator never grants execution admission.


## Model-verified block decoding (synthetic only)

See [block decode experiment](../../docs/qwen480/BLOCK_DECODE.md). The standalone draft verification prototype preserves single-token arithmetic and loads each selected expert once per block, rejects real-sized configurations, and is not wired into the actual stage runner. No claims before offline tests complete.

## Adaptive block decoding regression (2026-12-20)

Commit `6ad1805d7d4f17c511d60f3ad6033e635ba40cf3` added an acceptance-driven `AdaptiveBlockSizer` to the synthetic speculative verifier. It grows after a fully accepted block, shrinks to the first unaccepted proposal after rejection, does not tune on EOS, and caps at seven guesses plus one pending input. It is not wired into the 480B streaming stage runner.

Exact CI: [50570014483](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50570014483), SUCCESS; 12 range-cache contract tests and 64 pytest tests / 7 subtests. All input block sizes 1–8 matched serial logits and KV in eager and SDPA. Synthetic logical tensor-read reduction was 39.26%–82.08% for input blocks 2–8; this is not a network-byte or real-model speed claim. The machine-readable receipt is `docs/qwen480/receipts/cache-contract-adaptive-50570014483.json`.

## Diverse-token expert-union regression (2026-12-20)

The follow-up distinct-token tiny-model test at commit `98a6621f3ca3b824c442eb5c640ef180ce04f0c4` passed in Actions `50570450533`: 12 contract tests, 67 pytest tests, 7 subtests. Eager and SDPA logits/KV were exact for eight distinct input IDs. Serial ran 144 expert tensor reads versus 33 block-union reads (11 distinct layer/expert pairs, three tensors each); logical reads fell 82.98%. Synthetic only; not a real Qwen480 transfer or throughput measurement. Receipt: `docs/qwen480/receipts/cache-contract-diverse-union-50570450533.json`.

## Bounded asynchronous prefetch in speculative blocks (2026-12-20)

`decode_block` now schedules next-layer attention, a bounded initial window of selected experts, one-expert look-ahead, and final norm/head reads through the existing `TensorStore.prefetch` pool. It does not change per-token arithmetic or KV handling.

Actions `50571059607` SUCCESS: local synthetic checkpoint over the local HTTP Range server, actual `RangeClient`/`TensorStore` workers, exact serial/block logits and KV, prefix unchanged, pending futures zero; 69 pytest tests and 7 subtests plus 12 cache contract tests. This verifies the prefetch path, not real Qwen480 latency.

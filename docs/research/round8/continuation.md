# Round 8 continuation from 76a8262

## Decisions for the coordinator

Keep native reentrant FP32 training as the default. All measurements in this file are public CPU runs on random weights. No actual-weight Round 8 execution, new private storage or changed evaluation protocol. The prior V9B recovery applies to the original native Journal. See [issue 7](https://github.com/ahmednabeelshah/vincent-ai/issues/7) for cross-round coordination. No approximate sparse dispatch, pruning, zero-gain bypass, changed attention boundary or reduced token limit was used.

**First-pass evaluation.** The first candidate to compare on a newly authorized private workload is the native decoder with an admitted read-only frozen matrix cache. The original arithmetic, attention, dense bank order, model output head, stop conditions and grading are unchanged. No precomputed answer, native token certificate or KV path participates. Keep full-panel identity checks and private output handling.

**Training.** The strongest memory-saving training candidate on the tested four-step workload was the compiler-free streaming path without activation replay. It keeps every bank and expansion active, uses a reusable aligned FP32 matrix for the frozen int8 operator, and reconstructs that matrix for the transpose product. It omits the redundant replay of the forward graph during backward. This changes autograd scheduling and is only available for experimental validation. A match on fixtures cannot authorize switching the active optimizer, parent or training protocol.

## Measurements

[Parallel GitHub run 49989659996](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49989659996) · [review 49989660149](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49989660149) · [raw receipt](49989659996.json)

The first-pass test used a previously unseen one-prompt synthetic task with a 64-token limit, seed 728 and 518,578,176 random int8 peer elements. Each arm used a fresh worker and model. It includes cache setup and the cost of hashing every complete logit tensor, but excludes worker and model creation. Both returned 64 tokens. All logits, generated IDs, text and grades matched.

| Path | Time | Tokens/s | Peak RSS |
|---|---:|---:|---:|
| Full prefix, native | 87.762 s | 0.73 | 1.43 GB |
| Full prefix, frozen FP32 cache | 39.219 s | 1.63 | 3.64 GB |

This is **2.24×** in one matched fixture with an additional 2.21 GB peak RSS. No extrapolation to qualification, a new machine or the actual V9B parent. Retain the earlier two reduced-width first-panel results of 1.10× and 1.15× alongside it.

The separate training job used seed 8128 and widths 80, 192, 288 and 128. Raw and clipped gradients, loss and clipping bits, weights, frozen state, optimizer moments, counts, order and RNG matched on every step. Totals below exclude other stages such as clipping and audit hashing. Each worker measured its own peak.

| Path | Forward | Backward | Peak RSS |
|---|---:|---:|---:|
| Reentrant control | 7.072 s | 13.118 s | 3.18 GB |
| Reentrant streaming | 6.500 s | 13.006 s | 2.35 GB |
| Streaming without replay | 6.875 s | 7.273 s | 2.55 GB |

**Follow-up.** [Run 49990033374](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49990033374) · [review 49990033343](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49990033343) · [raw receipt](49990033374.json)

The second seed, 4841, used four width-128 steps and then one separately audited width-256 step. The table includes engine session setup, optimizer setup and initial matrix checks. It excludes model creation and the final audit. The four timed losses and norms matched and all fields matched on the subsequent audited step. Peak RSS was sampled before that final audit. Do not infer per-step gradient proofs for the four timed updates.

| Arm | Four steps | Forward | Backward | Updates/s | Peak RSS |
|---|---:|---:|---:|---:|---:|
| Native | 14.418 s | 5.063 s | 8.465 s | 0.277 | 3.20 GB |
| Streaming without replay | 10.115 s | 4.850 s | 4.398 s | 0.395 | 2.40 GB |
| Streaming without replay plus 192 MiB cap | 9.953 s | 4.782 s | 4.325 s | 0.402 | 2.61 GB |

The no-cache candidate achieved 1.43× throughput and 24.8% less peak RAM together. The hybrid achieved 1.45× and 18.4% less RAM. The extra 0.16 seconds saved by the hybrid is too small to justify its higher memory as a default on one observation. Forward GEMMs remain expensive. The largest measured gain came from avoiding backward replay. Neither result establishes 3× training or 40% memory reduction.

## Native checkpoint compatibility

The new [native adapter](../../../experiments/v9b_round8/native.py) wraps an already open, explicitly admitted DurableJournal. The unchanged native reader can load its original safetensor shard layout and verify metadata, moments, counters and Torch RNG. The metadata adds the Python and NumPy RNG, objective binding, pinned predecessor and training progress. Both native paged Adam and the stock single-tensor AdamW view use parameter names. Round 6 Lineage remains separate. Do not change a tag or directory to convert formats.

The owner of an authorized notebook supplies a single writer, confirmed free storage and transfer quota, source revision, original parent, protocol and trusted head. Bind the protocol to the verified training source and environment, complete dataset identity and order, tokenizer, seed, architecture, optimizer, objective and schedule. New logs use their verified journal identity for the first expected pin. Subsequent runs use the latest independently retained custody SHA-256. Never choose a local head as its own trust anchor.

```python
from experiments.v9b_round8.native import Native
from experiments.v9b_round8.notebook import execute

with approved_durable_journal as log:
    adapter = Native(log, protocol=verified_protocol_sha256)
    result = execute(student, tokenizer, rows=ordered_train_prefix,
                     journal=adapter, expected=trusted_head, guard=deadline,
                     expected_threads=approved_threads, save_interval=interval)
    new_head = result["checkpoint"]["sha256"]
```

Retain the exact code review and custody gates in the [integration guide](integration.md). The adapter disables rolling deletion for its journal. Budget retained generations up front. A stale head, foreign input, draft, corrupted generation, incompatible progress or changed thread count blocks continuation. Reconcile interrupted transfers through the original custody procedure. Legacy states with unknown data-order metadata must resume through their original trainer. This adapter makes no claim of being able to infer a missing learning cursor.

The public harness uses synthetic student copies, the native file format and real native journal save and restore logic with in-memory substitutes for GitHub and volume transport. No secret reader is used. It verifies RAM to paged continuation, generation retention, empty-directory recovery, stock native reading, stale pins, protocol drift and corrupt bytes. The test does not establish provider ACLs, a transfer grant or real storage durability.

## Adaptive admission and private comparison

Use adaptive_cap in bytes as a ceiling for an approved frozen cache. A separate expected_threads pin rejects drift. Admission considers affinity, cgroup quotas, memory.high and memory.max, address-space headroom, required FP32 bytes, a working reserve and a half-headroom cap. No thread or reduction policy changes during a training trajectory. Startup reuses an initialized interpreter only within the same admitted worker. Never bypass environment checks or use this to share state across private jobs.

The [paired validator](../../../experiments/v9b_round8/validation.py) takes a factory for fresh, independently verified disposable student copies. It has no submission or publication authority. On a separately reviewed private CPU job, use only approved training rows, complete matched development tasks and the original batch and token limits. The reference and candidate receive the same RNG and data. It compares full logit traces and grades after training, reports discrepancies and returns no text or model bytes. A failed match disqualifies that configuration. A passing result still requires coordinator review. No reference certificate or sparse route is involved.

## Coordination boundary

The [Round 7 compatibility study](https://github.com/ahmednabeelshah/vincent-ai/blob/93c19ac21170cadd95d55fc19962d28b0f726580/docs/research/round7/foundation-next-round8.md) uses only the pinned weights context from 76a8262, with the existing native optimizer and journal. Keep that source pin and its separate review. This continuation does not update any of those imports on the coordinator's branch. Its [companion public workflow](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49990032870) passed. No evidence from these fixtures permits automatically enabling a cache during a live training job.

## Reproduction and limits

Read the exact public CPU workflow and ci.py at each receipt's source. Use only bounded Actions on this isolated branch. Each trial group runs in a separate matrix job. Compare arms within the same job only. The machine-readable files include source, review job, matrix job, installation seconds, admission limits, training and generation traces, and end-to-end counters where collected. Startup and packaging data on hosted runners do not predict Databricks queue latency. No local tests or private assets belong in these workflows.

| Source | Public CPU jobs | Receipt |
|---|---|---|
| [3cd30321](https://github.com/ahmednabeelshah/vincent-ai/commit/3cd30321837733c8c3cb261d056983b3fb6e1418) | 154089958833 and 154089959290 | [Propagation and first-pass logits](49989659996.json) |
| [102e7916](https://github.com/ahmednabeelshah/vincent-ai/commit/102e7916d656cc83bb13521281a16fbd18bd15ab) | 154091316520 and 154091316858 | [Throughput and native storage](49990033374.json) |
| [28d1fab2](https://github.com/ahmednabeelshah/vincent-ai/commit/28d1fab21aaf0386e7ab4e59a54b3d54d464f8f4) | 154092339257 and 154092339713 | [Limited RAM, CPU admission](49990385685.json) |
| [e4aca956](https://github.com/ahmednabeelshah/vincent-ai/commit/e4aca956b5b5a7ea7e496289f9ba7c19c283e720) | 154094721357 and 154094721946 | [Worker lifecycle and journal](49990730240.json) |

## Limited-memory first pass

[CPU run 49990385685](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49990385685) · [review 49990385841](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49990385841)

For a separate full-size fixture with seed 824, all three arms had the same digest across 64 complete sets of logits, generated records and parsed answers. A fresh worker in each arm used the unmodified full-prefix decoder, with no previous output. This timer includes installation of the workspace and digest collection. It excludes model construction and the full notebook panel identity check. The two streaming arms replace the frozen branch method and remain experimental.

| Rank | Path | Seconds | Tokens/s | Peak RSS |
|---:|---|---:|---:|---:|
| 1 | Stream plus 192 MiB cap | 71.339 | 0.90 | 1.61 GB |
| 2 | Stream with zero persistent cache | 72.488 | 0.88 | 1.40 GB |
| 3 | Native | 105.358 | 0.61 | 1.43 GB |

The zero-cache variant used one reusable FP32 matrix and finished 1.45× faster than its own native control. Adding 200,278,016 bytes of cached matrices saved 1.15 seconds in this observation. The difference between these two candidates needs replication. A separate seed, host or different timing boundary cannot serve as a shared baseline for ranking the 2.24× result against these arms.

## Three-panel worker reuse

[CPU run 49990730240](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49990730240) · [review 49990730131](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49990730131)

For three distinct synthetic prompts, call notebook.evaluate_panels with the same admitted frozen model, tokenizer, ordered panels, guard, adaptive_cap, expected_threads and original generation options. It checks model identity and scores every panel. The control rebuilt the same model three times. Reuse kept a single verified parent and cache within one interpreter. At scale 0.18, seed 817, the two arms had identical scores, tokens, text and certificates. Model construction fell from 0.945 to 0.282 seconds in aggregate, with total elapsed time falling from 4.081 to 3.245 seconds (20.5%). The reuse arm ran second. Treat this as a single order-sensitive observation. Installation, interpreter creation, network and provider queue time were outside this comparison.

The same lifecycle job exercised both disposable comparisons at scale 0.04, seed 511. Two updates per arm matched every audited field followed by identical logits, generated records, grades and RNG. The contracts job passed 41 tests including restore from a simulated volume and refusal to republish on a mismatched protocol. Both jobs passed four scope checks. The earlier admission run passed 40 contracts.

## Native graph without compiler startup

[Source 152077ae](https://github.com/ahmednabeelshah/vincent-ai/commit/152077ae3d460bab841011d1635c78d2fcd8cc6f) · [CPU run 49991564691](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49991564691) · [review 49991564617](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49991564617) · [receipt](49991564691.json)

A separate kernel asks Torch to multiply the int8 row and FP32 scale directly. Each output has its own storage. The native autograd graph, reentrant checkpoint boundaries and optimizer remain in place. On first access the engine compares every eligible matrix with its native getter as raw 32-bit words. A mismatch rejects that kernel for the matrix. A change to the frozen input aborts the session. An injected error test checked native fallback. The exact notebook can request direct=True for an explicitly admitted workload. This is off by default and mutually exclusive with tuning.

The matrix jobs used three seeds (901, 902, 903) and fresh processes. The candidate ran first for seed 902. Ratios are paired native time divided by candidate time. SD is population deviation across those three ratios. The process measurements exclude imports and initial model construction.

[Panel job 154096205576](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49991564691/job/154096205576) used three prompts per seed at scale 0.28 in a single batch and no certificate. Both arms generated 192, 54 and 192 tokens respectively under the same 64-token cap per prompt. The smaller count came from native stopping. All full logits, generated outputs and grades matched. Speed ratios were 1.080, 0.987 and 1.018 (median 1.018, SD 0.039). The median benefit is smaller than the observed variability and one arm slowed down. Do not enable by default on these panels. All 42 contracts and four scope checks passed.

[Training job 154096205882](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49991564691/job/154096205882) used full-size matrices. Three timed updates at width 128, including session setup, matched on losses and norms. One following audited update at width 192 matched on all fields, including raw and clipped gradients, moments, weights, counts, order and RNG. Peak RSS was sampled before that audit.

| Arm | Median time | Median forward | Median backward | Median peak RSS |
|---|---:|---:|---:|---:|
| Native | 11.019 s | 3.886 s | 6.458 s | 3.187 GB |
| Direct scaling | 11.873 s | 4.928 s | 6.401 s | 3.187 GB |

Speed ratios were 0.901, 0.942 and 0.928 (median 0.928, SD 0.017). Forward time includes validation of 119 matrices and increased on all seeds. Backward savings were insufficient. Reject this configuration for short training jobs. The low-memory stream has a different implementation and schedule. This trial does not establish performance of the stream over these seeds.

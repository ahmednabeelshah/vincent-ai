# Round 8 CPU engineering

Normal ChatGPT High coordinates scientific research. Codex maintains this isolated engineering branch. All Round 8 measurements here use bounded public GitHub Actions CPU workers with synthetic inputs. No trained weights, private examples, checkpoint credentials, deployments or main changes. Nothing here demonstrates a change to reasoning or learning quality.

[Performance leaderboard](leaderboard.md) · [Next notebook integration](integration.md) · [Machine decisions](ledger.json) · [Prior Databricks results](actual.json) · [Source](../../../experiments/v9b_round8)

## Recovery map

| Input | Reviewed revision | Decision |
|---|---|---|
| main | aaa53f0541c8e9f90d3ac19bffa67ba574a8436b | Preserve GitHub-first execution and adaptive admission. |
| Claude runtime | f90f59518325ba5f8a9e665aeb4d98dbf84b4264 | Reuse exact_batch_greedy and Numba workqueue. See [backend rejections](../CPU_RUNTIME_ACCELERATION.md). |
| Gemini fusion research | e1eb10ca1e7ed9083c4509e0c8ff0d3425776b78 | Retain existing heterogeneous adapters and content-addressing work. Do not introduce lossy compression, new data or branch swaps. |
| Integrated Round 4/5 | a841ad8baaff8dc9a1608b7a8298ad13d69d36dc | Original reentrant FP32 control and native order. Keep workspace and paging evidence separate. |
| Round 6 | cbd85b42780516a0a85d28be1201f4493a051853 | Preserve format-1 AdamW Lineage and interference probes. |
| Checkpoint sync | c2445fd636f63a55d782df1243ee628bc58e1b97 | Native adapter inherited through Round 7. Native recovery passed, independent immutable release metadata confirmed. |
| Round 7 base | 15df97bbd703bed270d2ccb6d5cbb1a578d571dd | Isolated snapshot. Keep learning screens separate. Later planner handoff 665d286d8724c5dfd0ed197c90d2a41e435c8847 remains on the coordinator branch. |

## Actual-weight evidence predating this implementation

The previous 9 and 27 development cases matched the native output. The two subsets took 75.638 and 218.705 seconds with reference decoding and 15.838 and 56.166 seconds with incremental decoding. One token needed fallback. The later job failed during row selection. Neither receipt gives a universal decoder certificate. Original fused dequantization matched three steps. Its 38.524 seconds plus 1.665 seconds setup essentially tied 40.198 seconds native. Paged storage matched but took 41.796 seconds.

Native Journal recovery restored step 1, 395 optimizer tensors, RNG and the subsequent update exactly. Transfer accounting charged 3,532,801,065 bytes for an 883,193,490-byte snapshot. Multiple integrity passes contribute to total cost. No historical release was replaced. The Round 8 Lineage transport only has simulated GitHub service evidence.

## Execution and compatibility

| Feature | Reference | Exact | Experimental or held |
|---|---|---|---|
| Training | Original single-row CE plus router loss, three reentrant boundaries | Same forward, backward, gradient clip and AdamW order | Different loss, routing or replay requires a separate disposable student |
| Frozen matrices | Native PyTorch | Read-only cache or static FP32 row scale. Check accelerated pairs against native bits on first use. Reject version changes. | No automatic BF16, AMX, mixed precision or approximate pruning |
| Optimizer | AdamW, foreach and fused off | Same AdamW. Paged Adam available for low-level capacity studies with dedicated scratch. | Paged state cannot enter the Round 6 AdamW journal |
| Generation | Right-padded length groups | Incremental KV, active row compaction, original group fallback and complete native output digest. Regrade every case. | Uncertified incremental results require experimental mode. New exact panels run native first |
| Diagnostics | Off | Explicit train-only probes on a clean model | Sparse token routing, confidence exits and gain thresholds are experimental only |
| Recovery | Native immutable Journal or original Lineage | Separate namespaces and pinned heads, same-format resume only | No automatic cross-format conversion or publication grant |

The engine is single-owner. C++ compilation uses a temporary shared object, no fast math, runtime CPU dispatch and PyTorch output storage. The scalar loop is compiler-vectorizable. No unsupported ISA is forced. K/V logits may differ. Exact generation means equality of the returned sequence and decoded text under the measured conditions. A native output commitment is trusted private evidence, never an authorization token. Epoch order, batch, clipping and sampling stay fixed. Any unexpected model mutation, bad update or custody failure stops the session.

The tuner compares a bounded list of disposable matched candidates and the native result, including cold setup and warm medians. It requires the same audited training proof and a projected improvement above 3%. Horizon estimates are selection inputs only. Cached plans include hardware, revision, workload and scope. Available headroom is rechecked. An absent or uneconomic fast path leaves native math enabled. The tuner does not search arbitrary schedules, automatically change threads mid-session or reuse public winners on private weights.

The diagnostic pass combines conditional bank omissions, expansion mutes, pairwise interactions, gradient alignment, router entropy, teacher-forced errors and per-module wall timers. Module timers overlap, so never sum them. In ordinary execution the timeline records disjoint stage wall times, CPU seconds per wall second, address/RSS peaks and OS counters. Operator and Python profiles require an explicit second pass. The optional experimental optimizer uses caller-selected groups and replay gradient projection. It cannot guarantee preservation of the nonlinear replay objective.

## Deferred and rejected

Retain the prior numerical rejections for selective replay, Inductor, NumPy GEMM and packed int8 matrix multiplication. TorchScript freezing duplicated the memory tradeoff of caching. CPU flags alone do not establish AMX availability for a workload. ONNX Runtime, alternative BLAS, hand-tiled GEMM, cache-miss hardware counters, prefetch tuning, independent fused backward kernels and vectorized grading remain unvalidated. No claim of exact shared-prefix branching, speculative decoding, sequence packing, interleaved admission, parallel bank execution or automated microbatch changes. Existing full panels and evaluation limits remain required. Startup reductions, private network savings and private RAM reductions remain unestablished.

## Reproduction

Inspect the workflow and source at the receipt's exact commit. Use only the isolated Actions branch and public random fixture entry. Do not execute these benchmarks on an agent machine. Revisions retain test-specific entry points in ci.py. Routine regression runs omit the expensive screens. Full-width means 518,578,176 random int8 peer elements, 27 banks and 56 blocks. Byte tokenizer, synthetic vocabulary, prompt lengths, machine and model state differ from Databricks. Comparing results across different workflows as paired timings is invalid. Public logs use R8_JSON. Receipts preserve raw per-arm metrics, observed admission and output/state commitments. Timings include only the described region. Peak RSS is cumulative per process.

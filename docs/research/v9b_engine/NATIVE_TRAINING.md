# Native CPU training and memory results

16 December 2026 · Isolated branch `cpu/v9b-native-engine-20261216`

**Whole-graph training fit the four-core, 4 GiB process budget on a full-size engineering fixture.** All 395 FP32 trainable tensors showed nonzero gradients and changed on an audited full update. Every bank and expansion was represented. The strongest repeatable result on short sequences was close to 2× against an all-layer replay control. Against a faster one-layer control on its successful seeds, the gain was 1.38×. There is no verified general 2× result.

**Scope.** Actual VincentNativeLM, native attention and routing, PeerBlockBank, SiTU, SwiGLU, linear slices and norm-spectral branches, with generated test weights and streams. The inventory uses representative dimensions and substitute source identities. No trained-model inference, historical benchmark, independent questions, real-data training, preservation score or promotion. The private release metadata was accessible. The authorized local archive set was absent, and the connector could not transfer the release payload to this runtime. The prior private record stays at 12/176. The intelligence research decision stays open pending diagnostic reconciliation.

[Integration and commands](../../../experiments/v9b_engine/README.md) · [Protocol](../../../experiments/v9b_engine/EXPERIMENTS.md) · [Derived comparisons](../../../experiments/v9b_engine/results/summary.json) · [Raw measurements](../../../experiments/v9b_engine/results/benchmarks.json) · [Numerical and schedule evidence](../../../experiments/v9b_engine/results/diagnostics.json) · [Recovery evidence](../../../experiments/v9b_engine/results/recovery.json) · [Test output](../../../experiments/v9b_engine/results/tests.txt)

## What changed

The full-size fixture has 3 layers of width 128, 4 heads, 27 dense banks, 56 expansions (6 SiTU, 10 SwiGLU and 40 slices), a 777-token vocabulary and 72,230,283 trainable scalars. The 518,578,176 signed int8 elements and their scales remain frozen source buffers by design. Training changes the original bridges, branch scales, gains, normalizations, attention, routers, embedding and output parameters. There are no additional models or learned adapters.

A frozen matrix is still needed to backpropagate into its input bridge. Ordinary autograd can retain decoded FP32 operands totaling about 1.93 GiB. The resident model is already about 771 MiB. Add another 551 MiB of AdamW moments, 276 MiB of gradients, intermediate activations, BLAS workspace, framework and allocator overhead. The unchanged full-size PyTorch reference reached the address limit after one 1 × 32 update and before the first 9 × 117 update. A first successful update alone would have concealed the problem.

1. A saved-tensor control replaces only identified aliases of frozen decoded matrices with exact recipes, checking the underlying version counters. Pairing it with Claude's workqueue fused decode improved on generic rematerialization.
2. The training workspace changes matrix lifetime. One aligned 42 MiB FP32 slab holds a single decoded matrix. A first-order custom autograd product saves only immutable int8 inputs and scales. It reconstructs the operand into the same slab for the transposed gradient product. Synchronous dense GEMMs own their outputs. No slab view escapes. Numba parallelizes one IEEE multiply per element, without fast math, on the workqueue backend.
3. Selective replay rebuilds SiTU and SwiGLU pointwise activations and cheap norm-spectral projections. It avoids replaying the large expert GEMMs. A separate layer-boundary strategy recomputes complete layer vector-Jacobian products one layer at a time. Both preserve the update barrier.
4. All active gradients are formed from one parameter version and clipped together before sequential FP32 AdamW updates. Scratch-backed moments keep their original precision and have per-tensor integrity checks. A failed partial update poisons the trainer. Only a fresh restore may proceed.
5. Gradient accumulation uses the global supervised-token denominator and global top-1 router fractions, with padding excluded when requested. Naively averaging local losses would change the objective. The optimized pass counts the later chunks first and finishes each layer's detached histogram during the live first forward. Replay checks the histogram. That removes a full first-chunk forward and preserves the order of gradient additions.

## Matched measurements

Each process was restricted to at most four CPUs and a 4,096 MiB Linux address space, on x86-64 AMD EPYC 9V74. Python 3.12.16, torch 2.11.0+cpu, Numba 0.61.2, one inter-op worker, deterministic algorithms and pinned thread counts. The ceiling is stricter than an RSS-only limit for ordinary allocations. Per-process high-water marks exclude filesystem page cache and unrelated host processes. No cluster memory claim is made.

The table uses medians across matched seeds. Warm time excludes first touch. A 1 × 32 run had one cold and three warm updates, a 9 × 117 run one cold and one warm. A further audit update was excluded from all timings and included in peak memory. Startup plus fit covers numerical imports, fixture construction, setup and timed steps, excluding the audit and journal writes. Throughput counts supervised next-token positions. The reference uses the unchanged native forward, global norm clipping at 1 and PyTorch FP32 AdamW, learning rate 0.0003, single-tensor mode. The replay controls add the stated checkpoint boundaries. Reported ratios divide medians of successful matching runs.

| Workload and path | Seeds | Warm s/update | Backward s | Optimizer ms | Tokens/s | Peak RSS MiB | Startup + fit s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 × 32, PyTorch all layers replayed | 3 | 1.705 | 0.987 | 78 | 9.34 | 2,936 | 9.66 |
| 1 × 32, workspace | 3 | 0.854 | 0.436 | 83 | 18.71 | 2,116 | 7.01 |
| 1 × 32, PyTorch first layer replayed | 2 of 3 | 1.230 | 0.504 | 90 | 12.81 | 3,484 | 8.10 |
| 1 × 32, workspace on those two seeds | 2 | 0.892 | 0.458 | 82 | 18.04 | 2,117 | 7.11 |
| 1 × 128, PyTorch all layers replayed | 1 | 2.973 | 1.933 | 79 | 21.43 | 2,950 | 14.72 |
| 1 × 128, workspace | 1 | 1.876 | 0.908 | 85 | 34.17 | 2,250 | 11.04 |
| 9 × 117, workspace plus full layer replay | 3 | 17.373 | 11.845 | 98 | 30.56 | 2,788 | 37.95 |
| 9 × 117, selective replay | 3 | 11.924 | 6.560 | 89 | 44.53 | 2,954 | 28.22 |

- Short-sequence warm speed ratio against all-layer replay was **1.996×**. Per-seed ratios were 2.19, 2.01 and 1.75. Startup-inclusive ratio was 1.38×. A fourth, longer eight-step comparison yielded 1.98× warm. The first-layer control exhausted its budget on seed 261217. Its successful pairs gave 1.40× and 1.36×. A [final fresh-process rerun](../../../experiments/v9b_engine/results/repeat.json) of the first seed reproduced both histories and all three numerical digests at 1.937 versus 1.066 seconds (1.82×). Unmodified half-width peer fixtures completed at 0.391 seconds versus 0.332 seconds with the workspace. The latter had a slower cold-inclusive fit of 3.40 versus 2.68 seconds. Native math with the sequential optimizer took 0.303 seconds on that smaller case.
- Long-batch selective replay was **1.46×** faster than replaying every layer with the workspace. Its median peak RSS was 166 MiB higher. Its median peak virtual size of 3,878 MiB leaves limited allocator headroom. The direct workspace and one- and two-layer replay probes without selective replay failed after the first 9 × 117 step. Combining selective replay and a middle-layer cut took 13.08 seconds at 2,770 MiB on one seed. At 512 tokens, workspace alone took 5.77 seconds and 2,705 MiB. Selective replay used 2,356 MiB at 6.11 seconds. Full layer replay used 2,394 MiB at 8.64 seconds.
- Measurements are local, short and sensitive to host load. They establish feasibility and numerical behavior under the tested conditions. Recheck native weights and actual sequence buckets before relying on any timing. No speed ratio uses an out-of-memory run.

## What worked and what was rejected

The instrumented 1 × 128 workspace step counted 119 expanded matrix products in each direction. Large GEMMs took about 1.02 seconds combined, other GEMMs 0.44 seconds, vector expansion 0.18 seconds, attention and softmax about 0.001 seconds. These diagnostic timings include interception and have separate receipts. All 864 measured gate entries on 1 × 32 were positive. Pruning small probabilities would change the graph.

| Probe at 1 × 32, same first seed | Warm seconds | Peak RSS MiB | Consequence |
|---|---:|---:|---|
| Frozen matrix recipes | 1.491 | 2,237 | Exact, repeated decoding and allocations |
| Recipes with Claude's fused decode | 1.059 | 2,275 | Exact, faster than generic recipes |
| Shared training workspace | 0.854 | 2,119 | Best short four-core candidate tested |
| Selective replay | 0.932 | 2,102 | Extra replay costs time here |
| Workspace with paged moments | 1.751 | 1,569 | Exact low-memory option, optimizer cost 854 ms |
| Workspace with one or two threads | 1.758 / 1.311 | 2,103 / 2,114 | Four faster here, pin thread count for replay |

The largest gain came from removing repeated memory allocation and preserving expensive matrix products. Optimizer math itself did not consistently get faster. Full inference caches, changed precision, compiler paths and NumPy GEMM alternatives already ruled out in earlier work were excluded. Claude's guarded inference utilities remain separate. His published speedups and the 1.06× training result use another workload and are not used as denominators here.

**Rejected for strict equivalence.** Reassociating each trainable bridge with its frozen projection reduced 512-token time to 2.40 seconds and 9 × 117 with layer replay to 4.51 seconds. This is the same real-number expression, with a different floating-point reduction order. At 512 tokens 389 of 395 raw gradients differed, relative L2 error 1.62 × 10⁻⁷. Optimizer digests drifted. The experiment remains available only in the benchmark. Projecting supervised rows alone also changed a loss at 128 tokens despite matching the final audit hashes. Thread-count changes can change digests. Neither is an unconditional exact substitution.

**Split-batch limits.** On 5 × 27 with uneven supervision, correctly weighted accumulation differed from unsplit FP32 by 1.83 × 10⁻⁷ relative gradient L2. This is distinct from matching two implementations of the same fixed split. A low-level automatic plan originally changed the 9 × 117 audit split from 5 rows to 2 after the allocator footprint grew. That evidence remains under `accum9` and is excluded from speed comparisons. The trainer now pins each input shape and the journal persists its plan. The full prepass and deferred prepass on a fixed 5 × 32 problem with two rows per microbatch took 4.904 and 4.009 seconds, respectively, with exact parity. For fixed groups of five and four rows on 9 × 117, the warm step decreased from 22.527 to 21.755 seconds (1.04×). Both implementations produced identical losses, norms and gradient, weight and optimizer digests at the audit step. This is a small single-seed change with uncertain timing benefit.

## Coverage and convergence

The full-size rotate cycle updated groups of 133, 128 and 134 tensors. The six-phase variant updated 12, 11, 13, 121, 117 and 121. The thaw schedule grew from 134 to 262 to 395. For each cycle, all 395 received nonzero gradients and changed. Every inactive set and the frozen buffers passed digest checks. Peak RSS was 1,861 MiB for rotation, 1,864 MiB for six phases and 2,034 MiB for thaw. RAM AdamW ultimately allocated 551 MiB of moments for every policy. Rotation reduces simultaneous gradient residency, with no permanent saving in dense moments.

The convergence study retained the original graph and reduced peer dimensions to 6%. Three seeds (47, 53 and 59), 48 distinct synthetic training sequences, 16 disjoint sequences per seed, 24 updates of four rows, shared starts and order, one worker. Initial mean held-out cross-entropy was 6.828. The comparison matches data exposure. Parameter-update counts and compute differ by design.

| Policy | Updates per tensor | Final mean held-out CE | Correct held-out tokens / 576 |
|---|---:|---:|---:|
| Full AdamW | 24 | 4.931 | 162 |
| Progressive thaw | 22–24 | 4.984 | 164 |
| Rotate layers | 8 | 6.152 | 42 |
| Rotate six groups | 4 | 6.484 | 28 |
| Full SGD with the same learning rate | 24 | 6.822 | 0 |

Stale gradients were measured only as a counterfactual. On a fixed batch, the deferred group's gradient changed by 3.6–4.3% relative L2 after two other layer updates and by 5.8–6.8% after five other group updates. Gradients are therefore recomputed from current parameters. These probes measure cross-group effects without identifying a unique cause of slower convergence. Fewer updates per parameter are an obvious confound. Thaw's two additional hits at slightly worse mean loss do not establish superiority. SGD's result applies to the matched learning rate. No intelligence intervention was selected.

## Restart, integrity and compatibility

The full-size crash drill used the original immutable fixture state and a seeded shuffled stream. Separate workers ran uninterrupted to step 3, saved step 1, then exited with code 73 while staging step 2. A fresh worker ignored unpublished work, reclaimed the orphan, restored step 1 in 0.796 seconds and replayed to step 3. Weight digests, AdamW moment digests, update counters, sample/loss chain and all frozen buffers agreed. A standalone native safetensors export, verified in a separate process using Claude's loader, matched the full tensor state and tokenizer. The uninterrupted control, resumed student, export worker and reloaded student generated the same four tokens on an engineering prompt. The final journal writes took approximately 2.44–3.12 seconds each including integrity checks, so per-step publication can dominate short training updates.

All 21 engine tests and 12 recovered runtime regressions passed locally. These cover direct PyTorch comparisons at every step on a smaller native fixture, gradient versions and frozen-state changes, unsupported top-k, deterministic masks, thread limits, staged updates, corruption and symlinks, wrong identities, replay before and after rename, checkpoint fallback, failed export and reloading. A short fixture test cannot prove zero forgetting or private runtime compatibility.

## Provenance and next integration gates

- Parent learning branch `392092c69206d98e55fa701b90a9ef6f50af0316`. Reviewed main `b2f85e06248cb3ceb853f997b75b26758a04652a`, adaptive `1418998e45b47b5cd78c885e1d6f82b473215fdb` and local bridge `d1d477708710d75671dc7457660822506a40ae63`. No changes to these branches.
- Claude's [handoff](https://github.com/ahmednabeelshah/vincent-ai/blob/f90f59518325ba5f8a9e665aeb4d98dbf84b4264/HANDOFF_CPU_RUNTIME_ACCELERATION.md) and [report](https://github.com/ahmednabeelshah/vincent-ai/blob/f90f59518325ba5f8a9e665aeb4d98dbf84b4264/docs/research/CPU_RUNTIME_ACCELERATION.md) informed runtime reuse. Four source and regression files were imported byte-for-byte at `daa4d6b40e903fe29eccbea32d4e9f1237bf3023`. No workflow was imported. Workqueue is mandatory before numerical initialization. A pre-initialized competing Numba backend fails closed.
- The initial engine and protocol are at `8859a4a3b1f5408e8af93fc2bf86450ad57c3d1a`. Measurements span iterative implementation, including selective replay and deferred statistics at `6a4152d7de0a94c78fc6ec4d28a0a24644d81ea5`. Early runs without the prepass flag used complete statistics. The allocator-sensitive diagnostic is deliberately retained. The plan fix and recovery harness are at `cd2421eeac79d27e0640d4fa2f8d4e466896da57`. Final controls include fixed split sizes, process recovery and fresh-process numerical reproduction. CPU package lock SHA-256 `29f06ec11087aed077c65725a1404d7f444048c51cd3e89909fa373df978dae0`.
- The 29 registered datasets and historical artifacts were untouched. No external training provider, live run, GPU, Actions execution, deployment or paid compute was used. Vercel automatic deployment remains disabled. No native training intervention was selected.

For admitted evaluation, prioritize the shared workspace for short sequences, selective replay for sustained large batches, full cuts when more headroom is required and paged moments when RAM is the binding constraint. Repeat fixed-weight, fixed-token correctness and resource checks under the authorized private dependency pins first. Preserve the independent learning team's data custody and require the existing retention and generalization gates before any model-level decision.

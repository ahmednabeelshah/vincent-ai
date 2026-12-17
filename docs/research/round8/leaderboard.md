# CPU leaderboard and bottlenecks

[Actual V9B measurements and timing boundaries](actual-a.md)

[Native parity qualification, matched memory results and recovery boundaries](qualification.md)

[Continuation with simultaneous RAM and speed measurements, certificate-free panels and setup costs](continuation.md)

The synthetic tables below use public random inputs. Within each table every comparison uses the same workload on a single runner. All ratios are reference time divided by candidate time. Refer to the linked JSON for variability, fingerprints and exact host limits.

## Full-width training

[Three updates, width 128, fresh process per arm](49986607743.json). Time starts immediately before session setup and ends after the third update. The final proof, data creation, model load, package installation, journal and network are outside this region. All final parameters, losses, moment states and Torch RNG matched.

| Rank | Path | Three steps | Speed | Updates/s | Tokens/s | Peak RSS, decimal GB |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Frozen FP32 cache | 6.180 s | 1.46× | 0.485 | 62.1 | 4.31 |
| 2 | Native reentrant | 9.002 s | 1.00× | 0.333 | 42.7 | 3.23 |
| 3 | C++ plus 512 MiB cache | 11.122 s | 0.81× | 0.270 | 34.5 | 3.51 |

The full cache kept 2,074,148,864 bytes across steps and served 595 hits. Its process peak rose by about 1.08 GB. The hybrid paid 3.209 s compilation. Its two warm samples had a median of 2.378 s compared with 2.887 s native. Do not select it for short jobs on this evidence.

| Rank | Native timed component | Seconds | Share of 9.002 s |
|---:|---|---:|---:|
| 1 | Backward including reentrant replay | 5.301 | 58.9% |
| 2 | Forward | 3.202 | 35.6% |
| 3 | AdamW update | 0.383 | 4.3% |
| 4 | Clip | 0.086 | 1.0% |

The remaining time includes setup and bookkeeping. Reusing weights brought backward to 3.500 s and forward to 2.186 s. The [separate gradient audit](49986927614.json) at widths 96, 192 and 320 matched every step for both 512 MiB and 2 GiB caps. The audit hashes raw and clipped gradients, scalar loss and clip norm, parameters, buffers, moments, order and RNG. Counters must equal the current step on every parameter. Do not compare audit wall time with the timing table.

## Reduced-scale comparisons

[Training and generation receipts](49962311820.json). At scale 0.18, six steps of width 128 took 2.109 s native and 2.036 s cached. The 2.585 s C++, 2.499 s Numba and 3.078 s paged arms all lost on total time. At scale 0.06 both audit seeds passed for all arms.

| Generation path | Seed 13 median | Seed 47 median |
|---|---:|---:|
| KV plus frozen cache | 0.857 s | 1.032 s |
| KV | 0.975 s | 1.141 s |
| Native | 2.280 s | 4.254 s |

Three generation repetitions per seed and path, six synthetic prompts and up to 64 tokens per prompt. The optimized passes used reference output commitments obtained in the native arm. This excludes obtaining those commitments. Scores and generated sequences matched in both cases. A new panel still needs a native pass.

## Isolated matrix kernels

[Original measurements](49961842521.json). The 1536 × 3072 matrix took 5.845 ms with Torch, 2.952 ms with Numba and 1.415 ms with AVX-512 at the median of nine calls. Torch won at 13 × 37 and 128 × 1024. Numba won at 4096 × 4096. No single kernel wins every shape. The separate small forward trace ranked matrix products, multiplication and fill highest by self CPU time. Those timings include profiler effects and cannot be treated as full-model percentages.

## Full-width generation

[Six synthetic questions, one ordered comparison](49987167924.json). Seed 1283, reference group size 3, limit 64, 365 tokens generated across the six questions. Each path includes the notebook interface, state identity, full generation and grading, excluding construction of the shared model and dependency installation. The generated IDs, text and grades matched. Each incremental arm fell back on one token.

| Rank | Decode path | Elapsed | Tokens/s | Relative to native |
|---:|---|---:|---:|---:|
| 1 | KV plus frozen FP32 cache | 12.347 s | 29.56 | 21.94× |
| 2 | KV | 60.340 s | 6.05 | 4.49× |
| 3 | Native | 270.870 s | 1.35 | 1.00× |

The same process ran the arms in native, KV, cached-KV order. Full caching used 2,074,148,864 bytes with 7,616 cache hits. Process peak reached 3.66 GB. The speed ratio is a single observation on public random weights. There is no distribution estimate. It excludes creation of the required reference certificate. A first evaluation on new private weights still incurs the reference cost. No accuracy gain follows.

The separate training sensitivity test at 0.13 scale took 1.360, 1.315 and 1.071 s for one, two and four threads. One and four shared a proof. Two differed. The combined proof alone cannot locate the first divergence. Pin the original thread count and never move an existing exact continuation to a new thread count without revalidation.

## Memory and optimizer screen

[Fresh-process matched training](49987333858.json). Widths 64, 160 and 256, seed 517, full-width synthetic matrices. Times include the three step audits, initialization and any compilation. The two workspace trials use the existing reusable aligned slab. Neither enables selective replay.

| Arm | Audited elapsed | Peak RSS, decimal GB | Per-step comparison |
|---|---:|---:|---|
| Native reentrant | 12.812 s | 3.175 | Control |
| Reentrant with workspace | 11.202 s | 2.432 | All matched |
| Workspace without layer checkpointing | 9.041 s | 2.566 | All matched |
| Fused AdamW | 12.417 s | 3.224 | First step weights differed |

The reentrant workspace reduced measured peak RSS by 23.4%. The uncut trial reduced audited elapsed time by 29.4%. Both are candidates for further review, with one full-size seed only and no new private evidence. The uncut path changes activation lifetime and remains outside exact mode. Fused AdamW reduced optimizer time from 0.369 to 0.164 seconds but changed weights on step 1 and gradients and moments on later steps. Reject it for exact training. The CI job succeeds when it captures the expected research comparison, even when a candidate fails numerical parity.

## First evaluation without an output certificate

[Two distinct seeds at scale 0.25](49988507064.json). Each arm used three original synthetic questions, native greedy decoding and a 64-token limit. The comparison hashed all logits at each forward plus the complete returned answer and grade records. Both pairs matched, including 86 forward calls per path. The cache cap was 256 MiB. Timings include audit hooks.

| Seed | Order | Generated tokens | Native | Frozen cache | Speed |
|---|---|---:|---:|---:|---:|
| 907 | Native first | 56 | 3.554 s | 3.094 s | 1.15× |
| 911 | Cache first | 192 | 13.159 s | 11.986 s | 1.10× |

This measures a modest first-pass benefit on two reduced-scale fixtures, with no previous outputs available to the cached decoder. Keep the 21.94× repeated-panel result separate. The same effect has not been established for the coordinator's private qualification workload.

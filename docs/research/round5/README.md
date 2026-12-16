# Vincent V9B Round 5 engineering report

**Hold all learning candidates.** The combined method tied the conventional control on synthetic development answers and lost one net retention answer. No private weights, saved Round 4 candidates, external datasets, historical answers or acceptance items were used in these experiments. No trained-model speedup, intelligence gain or retention improvement was established.

The last recorded private results remain **12/176 historical** and **1/36 previously used development**. The 36 cases have already been inspected and cannot certify new generalization. No blind 1,024-item result exists here.

[Workstation and coordinator instructions](GUIDE.md) · [Implementation](../../../experiments/v9b_round5) · [Receipt checks](verify.py) · [Local test log](tests.txt)

## What changed

The experiment changes training signals only. The native inference graph, tokenizer, writer, all peer modules and every previous experiment remain intact. The private adapter requires 27 banks in three dense layers, 56 expansion blocks, 395 trainable tensors with 73,586,059 elements, 256 buffers, 645 persistent state entries and 29 registrations. This is an admission check. Only the ledger was available for direct verification. The ledger retains 29 registrations and admits zero new external datasets.

### Prior work and decisions

| Reviewed evidence | Consequence |
|---|---|
| [V9B local adaptive](../V9B_LOCAL_ADAPTIVE_20261216.md) and [CPU research](../v9b_next/CPU_RESEARCH_REPORT.md) | Static/adaptive reweighting, temperature, tied refinement, retrieval, and omission signals did not establish generated transfer. Keep all banks. Do not select peers by a single norm or gradient sign. |
| [Recovered R2/R3](../V9B_R2_R3.md) and [learning repair](../v9b_learn/LEARNING_REPAIR.md) | Selective transfer lost old cases. Gated residuals and readouts failed controls. Key matching helped a toy binding task, while composition remained order-sensitive. Preserve ordered composed operations and test distractors. No claim of teacher competence. |
| [Actual Round 2](../V9B_LOCAL_NATIVE_ROUND2_20261216.md) | A three-layer readout failed to carry its selection gain to 36 cases. Final-layer gradient repair had unfinished generation evaluation. Avoid new readout parameters and teacher pressure on new labels. |
| [Round 3](../ROUND3_LOCAL_WHOLE_MODEL.md), Round 4 [control](../local_round4_conventional_10_dev36.json), [answer](../local_round4_answer_10.json), [retention](../local_round4_retention_10.json), [conflict](../local_round4_conflict_10.json) | Conventional generated answers were unchanged on all 36 items. Answer weighting, same-row parent KL and router-only auxiliary projection already have training receipts. A reported 14/30 router conflicts is a motivation, not a causal finding. |
| [Native engine](../v9b_engine/NATIVE_TRAINING.md), [Claude runtime](../CPU_RUNTIME_ACCELERATION.md), [later Round 4 parity receipt](https://github.com/ahmednabeelshah/vincent-ai/blob/a1e6215a74c7634aec67383f4da1c2fc15cb836f/docs/research/local_round4_stop_recovery_20261216.json) | Keep the paged optimizer, deterministic journal and workqueue safeguards. Actual-weight cut replay differed on 263/395 gradients. Use original reentrant replay as the strict control. No imported speedup is presumed. |

Frozen source snapshot `ede85d6f35dcb38fa2e3049e23411e9d095d7f0b` descends from Round 3 `a4a1162db5047de30c2ba55e782643fc5f39e0cc`. The native engine at `957dec79aaf5c074a188f443831b72f6526f76b5` and runtime implementation at `f90f59518325ba5f8a9e665aeb4d98dbf84b4264` were already present. The later read-only Round 4 check at `8661c9dfec8e33f912babb404ea6f507177b3719` found only new receipts and handoff text. The coordinator recorded a pause. No private run was resumed here.

### Learning hypotheses

- **Conditional bank supervision.** At every layer split the nine gated contributions into rotating groups of four and five using the domain, depth and step. For each group A, detach the remaining context H − A. Choose the highest incorrect token under that context through the existing final normalization and vocabulary projection. Train A to increase the correct-versus-foil margin by up to 0.1 if the context margin is below 0.5. Otherwise penalize degradation. Reverse the roles and average. The context, rival and probe readout are detached. Full CE still updates the head. This tests whether existing groups can supply complementary evidence in a common representation. It does not establish that all groups should independently decode an answer.
- **Output intervention.** Penalize the least-supported answer position with softplus of 0.5 minus its correct-versus-best-wrong logit gap. EOS may be a rival. Use causal prediction positions, exclude turn delimiters from ranking and include them in assistant CE. This mechanism targets a decoding failure that average token CE can hide. Teacher forcing still cannot certify free generation.
- **Interference and replay.** Compute independent gradients on current and replay rows. For each functional group, if their dot product is negative, subtract the projection of the new gradient on replay before mixing back the unmodified replay gradient. A zero or negligible replay norm disables projection. This is a first-order constraint before global clipping and AdamW. Momentum, weight decay and finite updates can still cause forgetting. Always test earlier correct answers.
- **Controls.** Every arm receives the same current examples and replay rows, one unpadded row per backward pass. Average row means by row count, then clip once and take one dense AdamW step. This differs from pooled-token weighting for unequal lengths. The control uses CE plus 0.01 router auxiliary. Single interventions use 0.1 bank loss, 0.2 ranking or gradient protection. The joint arm combines all three. No added parameters persist.

Related ideas include [deep supervision](https://proceedings.mlr.press/v38/lee15a.html) and [episodic gradient constraints](https://arxiv.org/abs/1812.00420). The rotating group loss and grouped combination here are experimental variants.

## Matched synthetic learning study

[Raw trials](compare.json) at `556017995c7089a2c839fe9cf66d3a360d3faca3`. Three seeded, scaled native fixtures with independent random weights. Byte-tokenized two-register tasks use left/right selection, negation and exclusive-or. A 12-step left-register warmup creates a weak, disposable parent. Each arm starts from that parent's weights with fresh moments, then sees 24 identical updates at increasing operation depth, including replay. Two rows per update, no adaptive resampling during the comparison. The test tasks vary identifiers while reusing operation semantics and operand combinations. Three generated tokens suffice for the single-letter toy target and delimiters. These are small diagnostics with a 50% binary guessing baseline. The same 16 + 4 questions recur across seeds.

| Arm | Development by seed 13 / 29 / 47 | Total / 48 | Retention / 12 | Mean development token CE |
|---|---|---:|---:|---:|
| Warmed parent | 5 / 8 / 6 | 19 | 7 | — |
| Conventional with replay | 8 / 9 / 9 | 26 | 8 | 0.9770 |
| Worst-token ranking | 8 / 7 / 9 | 24 | 7 | 1.0090 |
| Conditional bank loss | 8 / 9 / 9 | 26 | 8 | 0.9766 |
| Replay projection | 8 / 7 / 10 | 25 | 8 | 1.0814 |
| Combined | 8 / 7 / 11 | 26 | 7 | 1.0872 |

Combined versus control had five development wins and five losses. Retention had one win and two losses. Selecting seed 47 would hide the losses at seed 29. The analytic comparison deliberately scores every fixed-budget arm and discards it. It never publishes model candidates. The sustained runner instead stops at the first observed regression. This comparison used the original synthetic native arithmetic before the later reentrant control correction. It is ineligible as evidence of real-model improvement.

### Diagnostics

[Single-row probe](probe.json) used Claude's self-checking ablation cache. A fixed correct-versus-rival margin improved with 15 banks present and worsened with 12 present. All 56 expansion blocks were separately muted. Nine bank pairs were chosen by opposing activation directions. Interaction is the intact margin minus each single-omission margin plus the joint-omission margin. A negative interaction is local subadditivity. Neither sign establishes globally useful or harmful knowledge. No peer is removed.

The diagnostic also reports pathway norms, near-collinearity above 0.99, router concentration above 0.99, layer readout hits, margin and centered singular-value participation rank. The initial one-token rank probe was uninformative. The current diagnostic covers the prefix through the last answer prediction. A zero norm on one prompt is a warning only. Per-update telemetry records current/replay gradient norms, cosines, projected flags and pre/post dot products by functional group. Validation separately reports exact generated decisions, parsed counts, paired changes and teacher-forced token loss.

## Systems evidence

[Continuity](sustain.json) at `5560179` exercised 1,000 synthetic joint updates, increasing difficulty, checks every 250, then reopening at 500 with a fresh parent and trainer in the same process. Tiny rates of 1e-8 down to 1e-9 deliberately exercise state continuity. The test used 195.39 s wall time including setup, with 377 MiB peak RSS. Another fixture study shared the host during part of that run. No throughput extrapolation or million-update execution claim.

[Matched large fixture](size_native.json) and [workspace](size_workspace.json) at `203b0856f3e4832d193abcdfc0cf1d63e1f56607`. Independent two-thread processes, 4 GiB address limit, FP32 paged moments and one audited joint step on two short synthetic sequences. Native classes, 27 banks, 56 blocks, 518,578,176 int8 entries, **72,230,283** trainable elements, **264** buffers and 653 state entries. All 395 tensors received nonzero gradients and changed. All frozen hashes remained equal. Loss, gradient, group statistics, parameter and moment hashes matched exactly. Peak RSS fell from 2,512.59 to 1,815.54 MiB (27.74%). Total wall time rose from 14.04 to 15.01 s. The fixture differs from the private graph. Neither a speed win nor private parity follows.

[Integration](integration.json) at `681954059a91373420e909a7a0447a29dbe45ce8`. A tuning sweep pinned one thread and resumed step 2 → 4 in a new process. Weights, frozen hashes and all scores matched uninterrupted one-thread reentrant FP32 and eight-thread workstation runs. The smoke model solved zero development and zero retention items. These checks establish engineering parity only. All 19 Round 5 tests and 21 inherited native tests passed locally.

### Corrected speed screens

Use these [one](r4speed1.json), [two](r4speed2.json) and [four](r4speed4.json) thread receipts at `df056948e8e5a66c98300b79a2a971f2c5329460`. The earlier speed1/2/4 receipts used the previous cut baseline and are superseded. Scale 0.12, synthetic seed 13, two rows per update, six training prompts, four new tokens, CPU FP32, deterministic algorithms, AVX512 reported by PyTorch. Fresh process per thread count. Each mode has one cold and four warm measurements plus a separate training audit. Modes share a process within each thread count, so JIT startup is charged to its first user. Warm columns are median times. The last column divides measured setup plus all five reference calls by the same candidate total. It excludes common model construction, calibration search and subsequent audits.

| Threads | Work and chosen mode | Reference ms | Chosen ms | Warm ratio | Measured ratio incl. setup |
|---:|---|---:|---:|---:|---:|
| 1 | Training, fused workspace | 264.3 | 211.9 | 1.25× | 0.75× |
| 2 | Training, native without cuts | 351.9 | 245.0 | 1.44× | 1.40× |
| 4 | Training, native without cuts | 309.6 | 241.5 | 1.28× | 1.60× |
| 1 | Dynamic cached generation | 302.3 | 120.7 | 2.50× | 2.50× |
| 2 | Dynamic cached generation | 434.5 | 105.1 | 4.13× | 3.39× |
| 4 | Dynamic cached generation | 311.9 | 113.6 | 2.74× | 2.86× |

The sweep screens exactness against its first thread count. Different counts produced different training proofs, so a faster thread count cannot silently replace the declared numerical reference. Generation proofs matched across counts. CPU BF16 changed logits by up to 0.00813 on the recorded probe despite matching argmax. It is disabled. CUDA and hybrid paths have no execution, parity, throughput or memory evidence.

The optimizer, workspace and guarded inference cache are reused. Vectorized CPU reductions and GEMMs use native kernels. Frozen expansion uses contiguous arrays and compiled workqueue Numba parallel loops with fastmath off. No new Inductor, packed int8, oneDNN toggles, NumPy GEMM or multiprocessing experiments were justified after the earlier parity or overhead failures. Parallel input preparation is bounded, deterministic and separate from training. No benchmark establishes that every host prefers parallel preparation.

Run `python docs/research/round5/verify.py` to check aggregate arithmetic, paired counts, continuity, proof matching and integration receipts offline. This checks recorded evidence. It does not rerun the experiments.

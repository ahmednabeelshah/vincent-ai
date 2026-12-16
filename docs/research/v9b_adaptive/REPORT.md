# Vincent AI | Adaptive functional fusion

16 December 2026 · [Tested code and measurements](https://github.com/ahmednabeelshah/vincent-ai/tree/e62b8a77c859650fb1d0ac5be6166a0dc06ac843/experiments/v9b_adaptive) · [Reproduction](../../../experiments/v9b_adaptive/README.md) · [Native CPU protocol](NATIVE_CPU.md)

**Carry forward learned state feedback for native investigation. Keep deployment closed.** A trained Vincent fixture learned to pass its own prediction to the next token. With a training perturbation that reduced reliance on incidental context, it solved 15,997 of 16,128 unseen two-operation evaluations and preserved every previously correct lookup. Cutting the connection or shuffling the message during training destroyed the effect. Uniformly mixing the last layer's banks after retraining scored slightly higher on two-step accuracy but lost an old answer. No evidence establishes that adaptive routing itself was superior.

These were deliberately small symbolic problems. **Private V9B remains at 12/176 historical and 1/36 development.** The private checkpoint was unavailable locally and remained untouched. No inference about inherited source intelligence, general financial competence or live market performance follows.

## Evidence and decision boundaries

The [retrieved diagnostic](../../../experiments/v9b_adaptive/results/native_summary.json) for parent run 1079540832992874, task 121958716960690, supersedes the pending entry in the older handoff. The scientific status was V9B_FROZEN_DIAGNOSTIC_COMPLETE. Zero optimizer steps, CPU, 3,193.45 reported seconds, checkpoint readback and restoration passed. Semantic exclusion was unverified and promotion was false. The historical breakdown was 12 correct, 160 parsed wrong, four unparsed. Scanner contributed 8/20 and everything else 4/156. The sole development success was a scanner question.

Omissions improved some prompts and worsened others for 23/27 peers and 44/56 expansion blocks. Omissions raised mean target log probability for 13 peers and 14 blocks. Each test used only nine conditional rows, none entirely top-1 at baseline. Shuffling hidden states hurt six of nine and lowered average target log probability by 0.404. Conditional scores support interference as a hypothesis. They cannot identify a permanently bad source or a better generated answer. Only aggregate measurements, hashes and status were retained here. No remote execution was started.

### Prior work reviewed

| Evidence | Consequence for this study |
|---|---|
| [Handoff](../../../HANDOFF.md), [V10 diagnosis](../v10_bottleneck_diagnosis.md) | V7/V8/V9/V9B scored 12/9/10/12. The scanner majority baseline was 11/20. V10 and V11 results on a different 128-case panel cannot be pooled. Additive grafts, SVD, anchor fitting, forced substitution and gain changes did not show robust transfer over the trained student. |
| Earlier V6, V10 and V11 CPU records in the handoff, [merging](../ws_merge.md), [routing](../ws_routing.md) | API orchestration, explicit role labels, inspected thresholds, operation parsers and successful connectivity gave insufficient evidence. Uniform merging remained competitive. Frozen serial real cores lost to identity. Learned bridges barely separated real and scrambled cores and lost at depth five. Anchored routing fell from 140/144 to 18/144 on implicit synonyms. Paired contextual transfer did not clear the supervised, shuffled and retention controls. |
| [R2/R3](../V9B_R2_R3.md) at 26f3937 | Selective transfer lost 11/15/7 old answers. Gated readout lost 22/0/14. Role masks tied a fitted table. Individual omission ranking discarded a necessary group. Numeric extraction, external arithmetic and format recovery are excluded from the neural score. |
| [Next-local](../v9b_next/CPU_RESEARCH_REPORT.md) at 5ebd819 | Temperature scaling, supplied-record retrieval, orthogonal representation transport and prior subtraction earned no pair gains. Untrained ablations could establish connectivity only. The present probes follow training. |
| [Learning repair](../v9b_learn/LEARNING_REPAIR.md) at 392092c | Within-row address shortcuts, all-row imitation, freezing, unequal learning rates, consolidation, extra prefix credit, adaptive mining and generated traces were compared. All 21 two-step fits forgot old answers. Parser-managed carry was informative but externally assisted. This study passes a neural message directly. |

## Design

The [initial protocol](../../../experiments/v9b_adaptive/PROTOCOL.md), [feedback amendment](../../../experiments/v9b_adaptive/FEEDBACK.md) and [refinement](../../../experiments/v9b_adaptive/REFINEMENT.md) document when the direction changed. Four cycles plus matched confirmation used **117 fits, 49,920 updates and 1,597,440 row presentations**. Sum of fit timers was 3,020.43 seconds, overlapping on local workers. A fit timer excludes setup, checkpoint I/O and evaluation. No dataset, weight source or production module was added.

- The existing VincentNativeLM has three layers of nine peers in these fixtures, 56 expansion slots, 151,147 trainable parameters at initialization, width 48, four heads, a 265-token byte vocabulary and all three expansion functions. Frozen source buffers are synthetic FP32. All 27 registered sources, 56 slots and 29 dataset registrations are preserved. Nine private identifiers remain unresolved. No actual source attribution is possible here.
- A record contains two named values, a queried name and zero or more one-byte instructions. Four-state modular arithmetic, two Boolean flags and bounded credits, debits, holds and remaining capacity exercise value binding and ordered transitions. Invalid ledger intermediates are excluded by the generator. The answer is one digit followed by the end token. Both must be generated greedily from the full vocabulary. A pair requires both changed values to succeed. Labels and intermediate traces exist only for training or scoring. No parser, calculator, vocabulary restriction, reference suffix or external sequence controller participates in generating an answer.
- Seeds 401/409/419 used four names. Seeds 503/509/521 used six disjoint names with different held-out operation pairs. Neither split shares rendered prompts with the other. [Exclusion screen](../../../experiments/v9b_adaptive/results/screen.json) checked 51,684 public exposure entries. A [separate mixed-domain screen](../../../experiments/v9b_adaptive/results/mixed-screen.json) checked another 4,608 prompts. No private or independent test was opened. These are related author-generated development tasks. The larger fold was fresh for feedback, then reused for refinement. Neither fold is a sealed acceptance test.
- Repeated evaluations of the same prompt across seeds count as separate model outcomes. Primary paired estimates average seed effects within each prompt and resample ordered programs within domain 10,000 times. There are only 12 held program clusters per fold. Intervals are descriptive, unadjusted for multiple comparisons. The screen requires at least five percentage points in each seed, no domain decline, positive lower bounds and zero lost old items. [Scores, masks and comparisons](../../../experiments/v9b_adaptive/results/summary.json) retain failures. Point gains alone do not suffice.

## Cycle 1 | Repair learning credit

The [forward](../../../experiments/v9b_adaptive/fusion.py) reproduces native dense logits. Its independent balance implementation counts only active tokens for both mean probability and top-1 frequency. Extending trained mixed batches with eleven ignored tokens changed native router gradients by L2 1.185, 1.192 and 1.077. The largest corrected change was 6.95 × 10⁻⁸. Agreement with the earlier hook implementation was exact on these batches. Unpadded discrepancy was below 2.3 × 10⁻⁸. Ignored positions received zero auxiliary gradient. This is a research-path correction. Production code is unchanged.

All 18 binding fits used 320 updates each. Correct cross-example matching reached 115/128, 128/128, 128/128, then 368/384, 384/384, 384/384. Within-row controls reached 82/85/79 and 245/297/246. Shuffled matches reached 118/104/77 and 226/314/257. All positive parents qualified. Seed 401 lost to shuffled labels on both items and pairs. Its query swap followed the donor on only 47/96 eligible cases. Seed 503 also showed weak causal exchange, 42/288. Retain both seeds and reject a universal binding advantage.

Fifteen one-operation fits used the same parent within seed, 512 updates of 24 new plus eight replay examples, slower early layers, temperature two and coefficient four when KL was used. Teacher agreement required all supervised positions, evaluated only on training rows.

| Supervision | Unseen items /4,224 | Pairs /2,112 | Old losses by seed | Median fit s |
|---|---:|---:|---|---:|
| All rows | 1,061 | 331 | 1, 0, 0 | 39.69 |
| Gold, no KL | 3,463 | 1,432 | 29, 5, 9 | 37.68 |
| Replay only | 3,662 | 1,648 | 13, 0, 3 | 37.70 |
| Correct replay only | 3,662 | 1,648 | 13, 0, 3 | 39.25 |
| All correct training rows | 3,841 | 1,766 | 6, 0, 1 | 40.92 |

New-skill imitation and answer CE gradients opposed each other in all 12 sampled all-row measurements on the head, final attention output and router. All replay rows were already predicted correctly, so correctness filtering there changed nothing. These objectives renormalize over selected rows. Teacher location and relative weight can both matter. Reject all for promotion. Use the competent correct-replay fixtures as controlled starting states for cycle 2.

### Which components mattered

The [audit](../../../experiments/v9b_adaptive/audit.py) measured gradients through every peer base and every expansion input bridge. Median base norms were 0.213/0.099/0.144 and expansion norms 0.057/0.013/0.020. All 83 were nonzero per seed. On a fixed 96-item counterfactual sample, omitting an entire bank lost at least one correct response for 16/14/8 of 27 banks. Omitting a single expansion did so for 11/6/2 of 56. All interventions were removed and outputs restored. These tests do not distinguish redundant capacity from pathways that might help on another task.

For the 36 last-layer pairs across 1,408 single-operation rows per seed, exact joint removal at the answer position found 2,757 opposite-sign events, 1,017 superadditive helpful events and 34 instances of small individual effects but material joint loss. These are overlapping, repeated conditional observations. A helpful omission cost over 0.01 nat. Complementarity required both contributions helpful and joint cost above their sum by over 0.01 nat. Redundancy required both individual magnitudes below 0.01 and joint cost above 0.02. Negative activation cosines below −0.2 occurred 17,613 times. Geometry by itself was insufficient to choose a path.

## Cycle 2 | Direct versus progressive fusion

[Implementation](../../../experiments/v9b_adaptive/cooperate.py) · [Restored scoring](../../../experiments/v9b_adaptive/validate.py)

All 24 fits received identical within-seed streams and starting weights, 320 updates of 16 doubles, 12 singles and four old lookups. All computed the same omission probes, auxiliary losses and shared gradient diagnostics, with inactive coefficients zero. Direct used the original token softmax with corrected masking and the same replay objective. Focused routing combined local and causal prefix logits, top-three emphasis and a floor for all banks. Normalization bounded rescaling to 0.5–2×. Projected arms removed opposing new-gradient components on the shared readout, final attention output and routers before clipping.

The staged schedule observes individual and joint utility over the first 48 updates. At 48 it aligns the selected pair's combined output with a trained same-answer lookup representation. At 112 it supervises the pair in the common residual. From 144 it phases in focused routing, from 176 it supervises joint route mass, and the final 80 updates combine all terms with replay. Selection uses only training rows. Simultaneous training matches cumulative auxiliary coefficients. Pair cooperation uses a shared residual and objective, with no new communication weights.

| Arm | Two-step items /4,032 | Pairs /2,016 | Lost lookup + single by seed | Median fit s |
|---|---:|---:|---|---:|
| Direct | 1,423 | 264 | 64, 11, 54 | 38.53 |
| Adaptive | 1,447 | 295 | 62, 17, 47 | 40.28 |
| Bounded normalization | 1,341 | 246 | 54, 30, 47 | 45.22 |
| Selective projection | 1,463 | 291 | 72, 26, 48 | 41.23 |
| Simultaneous | 1,548 | 329 | 74, 36, 62 | 39.43 |
| Progressive | 1,552 | 334 | 72, 11, 55 | 39.69 |
| Progressive, wrong pair and anchor | 1,491 | 309 | 67, 65, 60 | 35.90 |
| Progressive plus projection | 1,600 | 355 | 56, 29, 54 | 52.32 |

Projection removed all 471 measured negative dot products below the post-projection tolerance in its standalone arm, and all 465 in the combined arm. This local mathematical repair did not protect learned behavior after optimizer updates. Progressive training beat simultaneous by just five pairs. Every seed of every arm lost old answers. **Reject all eight as deployment choices.**

## Cycles 3 and 4 | Neural state feedback

[Recurrent path](../../../experiments/v9b_adaptive/feedback.py) · [Context intervention](../../../experiments/v9b_adaptive/refine.py) · [Matched controls](../../../experiments/v9b_adaptive/matched.py)

Starting again at each trained binding parent, freeze the first two layers and embeddings. Train the existing final layer, normalization and vocabulary head for 480 steps on 24 single operations and eight lookups per update. The network predicts a distribution at each token. Its next internal message is the full vocabulary softmax at inverse temperature two multiplied by the existing embedding matrix. The final peer layer receives that message along with current token and contextual features. At inference this update is identical at every position, including separators. The two response tokens are generated freely. No multi-operation training examples enter these arms.

Training uses shifted gold states on the compact schema. That extra supervision matters. During refinement, half the post-query contextual vectors were exchanged within equal-length training groups while keeping token embeddings and the message. A separate arm zeroed them. At inference both use the same unmodified feedback computation. All 60 fits shared matched rows, updates and initial parents. The earlier cycle 2 data, initialization and objective differ, so its raw change cannot be attributed to feedback alone.

| Treatment | Two steps /16,128 | Both correct /8,064 | Three steps /15,360 | Prior lookup losses |
|---|---:|---:|---:|---:|
| Ordinary feedback | 16,023 | 7,964 | 14,528 | 1 |
| Focused feedback | 15,992 | 7,938 | 14,524 | 2 |
| Uniform final routing | 15,484 | 7,476 | 11,904 | 2 |
| Drop context in training | 16,016 | 7,954 | 14,871 | 5 |
| **Exchange context in training** | **15,997** | **7,937** | **14,325** | **0** |
| Same exchange, message disconnected | 4,129 | 262 | 3,305 | 2 |
| Same exchange, message shuffled | 4,032 | 135 | 3,745 | 28 |
| Same exchange, uniform final routing | 16,097 | 8,035 | 14,209 | 1 |

The zero-loss treatment answered all 1,536 lookups and 16,896 held singles. It also preserved all correct singles from the separate one-step reference on the original fold. In the initial fold it scored 4,006/4,032 two-step items. In the larger fold it scored 11,991/12,096. Two-step totals by task were modular arithmetic 6,103/6,144, Boolean operations 6,054/6,144 and the four-state ledger 3,840/3,840. A fixed set of four possible values is a substantial limitation. A small learned transition table could account for much of this result. There is no evidence of open-ended calculation or market expertise.

- **Feedback passed against its matched negative controls.** The paired advantage over disconnection was 95.88 points on the initial fold and 94.94 points on the larger fold. Corresponding exploratory intervals were 93.60–97.92 and 90.98–97.35. Shuffled-message contrasts also passed. Cutting feedback after training reduced 1,138/1,152 correct pairs to 16/1,152. Exchanging the message only at the query transferred 1,147/1,152 answers to the donor. Self and earlier-position controls each preserved 1,145 own answers. Repeated swaps can cancel each other, hence the single-site control.
- **Routing superiority failed.** Paired differences against the matched uniform final layer were −0.94 and −1.31 points. Rotating learned routes post-fit reduced the same 1,138 pairs to 16, which shows dependence on trained assignments. Retraining uniformly still performed well. The perturbation itself also failed to beat ordinary feedback consistently. No best router or universal advantage is established.
- **Specialization remained uneven.** At the answer position the final layer used just two to four distinct top-1 winners out of nine across each sampled panel for the zero-loss treatment. Effective bank count from mean-route entropy ranged from 2.00 to 4.64. Maximum domain separation in total variation ranged from 0.045 to 0.140 across seeds. The focused variant guaranteed at least 0.0111 weight per bank and raised the effective range to 2.48–6.01. It still forgot answers. No bank was deleted or permanently masked.
- **Longer sequences exposed degradation.** All sampled internal steps were correct on 2,291/2,304 two-step examples. On cases where reversing instruction order changed the answer, 2,037/2,040 pairs were both correct. The [untuned mixed-domain test](../../../experiments/v9b_adaptive/mixed.py) reached 6,875/6,912 at two steps and 5,733/6,912 at four steps. Context dropout reached 6,450/6,912 at four steps but lost five prior lookups. Reject it under the retention rule.

## Trading readiness

[Timing receipt](../../../experiments/v9b_adaptive/results/timing.json) · [Full regression](../../../experiments/v9b_adaptive/sparse.py)

Three seeds, one fresh process per setting, one inference thread, five warm runs each, 96 compact ledger prompts per batch. The CPU reported AMD EPYC 9V45 with nine logical CPUs available. Each cold measurement includes interpreter startup, model construction and verified fixture restore, tokenization, generation and scoring. File-system caches were not flushed. The tests measure local latency under variable contention. They exclude live feeds, market coverage, private model load and scanner output. Warm figures are medians of per-seed medians.

| Route | Process to first batch | Restore | Warm batch | Bank-token evaluations | Lost answers across 63,744 evaluations |
|---|---:|---:|---:|---:|---:|
| Cycle 2 direct reference | 1.812 s | 69.7 ms | 35.7 ms | 64,800 | Different fitted model |
| Full feedback | 2.003 s | 56.3 ms | 62.3 ms | 64,800 | Reference |
| Top 8 | 2.034 s | 43.1 ms | 62.2 ms | 57,600 | 31 |
| Top 6 | 1.929 s | 46.8 ms | 60.5 ms | 43,200 | 64 |
| Top 3 | 1.814 s | 48.1 ms | 48.7 ms | 21,600 | 298 |

All sparse versions physically skipped bank-token calls and matched every output on the timing batch across seeds. Top three saved 21.9% warm latency over dense feedback. It gained 373 answers elsewhere but lost 298, including one lookup and eight singles. All sparse options failed exact output preservation. The direct reference scored 121/288 on the timed cases versus 288/288 with dense feedback. **The end-to-end 60-second market objective remains unverified.** No Rupaiyya code or production resource was accessed for these measurements.

## Verification and handoff

[100 local tests](../../../experiments/v9b_adaptive/results/tests.json) passed with no skips. All 117 saved fixture states were reloaded and digest checked. The data, source and gate summaries can be regenerated from the repository. No GPU, Databricks execution, external models, paid resources, Vercel deployments or production modifications. GitHub source, historical receipts and Claude's runtime work remain isolated. The [native protocol](NATIVE_CPU.md) describes the next controlled experiment and its prerequisites. No native training or release is authorized by this evidence.

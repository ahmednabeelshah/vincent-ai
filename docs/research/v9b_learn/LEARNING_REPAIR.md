# Vincent V9B • Learning mechanism repair

16 December 2026 · [Reproduction](../../../experiments/v9b_learn/README.md) · [Pre-measurement protocol](https://github.com/ahmednabeelshah/vincent-ai/blob/ddd78595aa6f8b1323750b37fc506b129a7a3bf8/experiments/v9b_learn/PROTOCOL.md) · [Tested code and measurements](https://github.com/ahmednabeelshah/vincent-ai/tree/9e060fc8476beeb45b5f72bdfb05589e25374883/experiments/v9b_learn) · [Test receipt](../../../experiments/v9b_learn/results/tests.json)

**The strongest result is learned name–value binding.** Training the network to distinguish keys across examples removed a shortcut that survived perfect training accuracy. All three original and three fresh seeds solved every held-out lookup. Exchanging a learned internal state reliably exchanged the answer. This mechanism is worth investigating on independently established failures.

**Multi-step learning remains unresolved.** The trained network could execute many operations one at a time when a parser managed the steps. Every end-to-end composition candidate lost old answers. The private V9B record remains **12/176**. No private checkpoint was loaded, no final training method was chosen, and no new real-model retention or accuracy result is claimed.

## 1. What the historical evidence explains

The recovery [receipt](../../../vincent/neural_fusion/V9B_RECOVERY_LIVE_RECEIPT.json), [recovery objective](../../../vincent/neural_fusion/v9_retention.py), [previous local report](../v9b_next/CPU_RESEARCH_REPORT.md), [R2/R3 review](../V9B_R2_R3.md) and retained historical handoff show several distinct questions.

| Evidence | Implication |
|---|---|
| V7 got 12/176 and parsed 172. V8 got 9, V9 got 10 and V9B returned to exactly V7's 12 successes. V9B got 8/20 scanner, 4/156 elsewhere and 0/24 transfer. | Parsing, better token loss and wider connectivity alone cannot explain reliable reasoning. |
| V9B recovery ran 256 steps on 1,280 presentations. Validation CE moved from 1.60737 to 1.60054 on 7,491 tokens. Final LR was 2e-7. Mean KL was 0.00193. | The student stayed close to V7. A token-average improvement is compatible with no change in correct answers. |
| The code combines 4× teacher KL over every supervised row with ordinary CE, numeric-token emphasis and gain regularization. The later 27 block gains began at 0.0005. | A teacher weak on the added skill can oppose its acquisition. Small residual gains can attenuate bridge gradients. Neither is proven to have caused the private score. |
| The archive describes 40 projection slices, ten SwiGLU and six SiTU expansions. Native source teachers are unverified. Nine private identifiers remain unresolved. There are 29 registered datasets, zero newly admitted. | A bank of sampled tensors does not establish that all capabilities of the source networks are represented, trainable or accessible. |
| V10 and V11 historical synthetic results tied at 20/128 on a separate panel. R2 selective transfer lost 11/15/7 old answers, R3 gated learning lost 22/0/14. The prior random graph probes could not establish utility. | Those scores cannot be combined with 176. The present work used no new adapters, routing-temperature sweep, fitted answer table, additional model or runtime acceleration study. |

The key distinction is between a signal reaching a logit, parameters changing during optimization, and a change being causally useful for a correct response. Only private per-item and activation evidence can establish which limits dominate the actual parent.

## 2. Study boundaries

The [fixture](../../../experiments/v9b_learn/native.py) instantiates the repository's VincentNativeLM, three layers, four heads, width 48, latent width 24, dense nine-way routing per layer, 151,147 trainable parameters, byte tokenizer, 64-token context and the existing bank installer. It preserves all 27 peer slots and the actual three expansion functions in 56 positions. All base branches are local matrix projections. Source buffers are small frozen synthetic FP32 tensors. The native embeddings, attention, bridges, gains, routers, norms and head can learn. The private model has its own source matrices, tokenizer, dimensions, quantization and training history. The fixture does not resolve missing private identities.

There were **87 local training runs, 32,352 optimizer updates and 1,035,264 row presentations**, excluding evaluation, gradient probes and unit tests. Seeds within each comparison shared initialization and streams except where the sampling intervention was the independent variable. The 87 include nine new-seed replication runs. No provider work was requested. No old experiment was launched again.

The [development generator](../../../experiments/v9b_learn/tasks.py) uses short symbolic records. For example, A1B2:B+- requests B, then increments and decrements modulo four. Each contrast changes only the selected value. The distractor and key order vary. The four skill families are two Boolean flags, modular arithmetic, two-bit register operations and a toy four-unit-state ledger with credits, debits, holds and remaining capacity. Ledger transitions outside 0–3 are excluded before sampling. This is a small controlled state space. It provides no evidence of open-ended natural language, software development or financial expertise.

- Training and development have disjoint rendered prompts. Holdouts separately change name pairs, ordered program pairs, both together or depth. The public [screen](../../../experiments/v9b_learn/results/screen.json) verified 33,856 rows on the first fold and checked both folds against 15,012 public exposures. Folds reuse primitives. The alternate fold is used for frozen sequencing only. It is not a second independent training trial.
- Greedy output uses the full 265-token vocabulary. One-digit answers require the native end token. A counterfactual pair requires both items to pass. The native three-byte trace comparison checks the final digit with length and termination, then reports strict full trace separately. No reference token enters generation. Datasets, the historical 176 and the custodian's 1,024 questions were never training inputs. No sealed questions were opened or created. Public overlap checks cannot certify private decontamination.
- The [screening code](../../../experiments/v9b_learn/compare.py) requires every seed to gain at least five percentage points on pairs over each matched control, avoid any domain decline and lose no prior correct item. It also requires positive descriptive lower bounds. Intervals use 10,000 stratified draws over ordered programs or key pairs, averaging seeds per item first. There are only four key clusters in the original task and twelve in replication. These are exploratory estimates without multiplicity correction. Development was reused across refinements. No statistical acceptance claim follows.
- A competent disposable parent can enable the next experiment while its recipe fails as a proposed improvement. No stage can authorize promotion. [Comparison receipts](../../../experiments/v9b_learn/results/summary.json) preserve failed and successful screens.

## 3. Verified defect and path audit

**Right padding changed the native load-balancing objective.** The native MoE averages router probabilities and top-1 fractions over all positions, including ignored padding. Causal attention protects earlier tokens and CE ignores -100, yet the auxiliary gradients still change. Appending nine ignored tokens to an otherwise identical batch produced L2 differences in router gradients of 1.504, 1.126 and 1.300 across seeds. For seed 211 auxiliary loss moved from 1.09115 to 1.34445.

The local objective collects dense router logits with temporary hooks and computes both statistics only on genuine input positions. The largest residual gradient difference was 1.28e-7. It agrees with the original on unpadded batches. CE changed by at most 4.77e-7. The research path rejects empty, displaced and non-right-padded supervision. It releases hooks even on errors. The fix changes the training objective only inside this experiment. Its private accuracy effect is unknown.

The [mechanics tests](../../../experiments/v9b_learn/test_mechanisms.py) independently reconstructed masked attention, verified RoPE distance and norm, residual identity, RMS normalization, shift indices, prompt masking and stop boundaries. Future label gradients were exactly zero. The small-task decoder matched unbatched generation after restoration in 48 additional checks. No evidence justified replacing attention or changing the production tokenizer.

[Seed 211](../../../experiments/v9b_learn/results/audit-211.json) · [Seed 223](../../../experiments/v9b_learn/results/audit-223.json) · [Seed 227](../../../experiments/v9b_learn/results/audit-227.json)

- Initial answer gradients reached all three residual layers (norms 0.079–0.099) and all 83 bridge inputs and outputs. Frozen source arrays remained byte-identical. The later small-gain slots had median input gradients of 4.05e-5 to 5.01e-5, compared with 0.00720 to 0.00839 at 0.1 gain. The mixture of functions also differs between groups. The gain multiplier in the backward path is exact, while this cross-group comparison is observational.
- All 83 input bridges changed. Resetting the expansion group alone to initialization after training cost zero of 128 lookups per seed. Resetting the routers cost zero. Resetting base branches cost 1/0/0. The result shows little unique necessity for this task, consistent with redundancy or an alternative path. It does not justify removing any branch.
- The final answer-position participation ratio after binding was 3.03/3.00/3.07 for four possible outputs. This is a centered covariance spectrum measure on lookup prompts. A low task-specific rank coexisted with perfect answers, so it cannot by itself establish pathological collapse.

## 4. How binding was repaired

Triples below follow seeds 211, 223 and 227. All lookup treatments used 320 updates of 32, AdamW at 0.004 and the same native answer loss.

| Treatment | Training correct /256 | Novel correct /128 | Both correct /64 |
|---|---|---|---|
| Ordinary supervision | 190 / 166 / 162 | 79 / 82 / 81 | 23 / 29 / 27 |
| Query-prefix supervision | 256 / 256 / 256 | 78 / 79 / 127 | 29 / 25 / 63 |
| Within-row attention and prefix target | 256 / 256 / 256 | 90 / 83 / 107 | 35 / 32 / 47 |
| Extra within-row matching | 256 / 256 / 256 | 84 / 105 / 105 | 32 / 45 / 45 |
| Cross-row matching with shuffled key labels | 256 / 256 / 256 | 81 / 84 / 118 | 29 / 30 / 57 |
| **Correct cross-row matching** | **256 / 256 / 256** | **128 / 128 / 128** | **64 / 64 / 64** |

Fresh untrained fixtures scored zero. Per-update shuffled answers scored 38/32/32 on novel lookups. Copying a fixed position would score 80/128. The ordinary and first refinement gates failed. Training edges connected A or C to B or D. Mapping A and C to one type and B and D to another could solve every training prompt. This is a demonstrable ambiguity in the experimental supervision. It is not evidence that the original corpus has this exact structure.

[The repair](../../../experiments/v9b_learn/match.py) reuses one existing attention head at layer two. During training only, match the query key to the value positions for every occurrence of that name in the minibatch. Other names become negatives, including names never paired within the same prompt. No additional projection or inference input is needed. Compared with the extra within-row objective, both-correct rate increased by 36.46 percentage points across seeds (exploratory interval 34.38–38.54). The prefix-only arm almost tied on one seed. The binding screen applies to the prespecified location and label controls. It does not establish universal superiority.

### Fresh replication and causal intervention

[Replication results](../../../experiments/v9b_learn/results/repeat/replication.json) used new seeds 307/311/313, six different names, 576 training rows and 384 unfamiliar combinations. Aligned matching scored **384/384 and 192/192 pairs for every seed**. Within-row scored 351/348/247 items and 171/160/89 pairs. Shuffled-key scored 346/318/266 items and 159/139/96 pairs. The paired improvement over within-row was 27.08 points (22.22–32.12). This replication passed the development rule.

For every seed, exchanging the second-layer residual at the query key between two prompts with identical facts and opposite queries changed **288/288** unequal-value answers to the donor answer. A self swap and a swap immediately before the query left 288/288 correct. The site carries causal information about the selected value or its address. The test does not distinguish those two encodings. Intervention outputs never entered ordinary grades.

## 5. Learning a new operation without losing lookup

The next stage began from identical verified binding states. Each initial arm received 480 updates, 24 single-operation and eight old rows per step, T=2 teacher computation and the same final-answer and operation-position supervision. The historical imitation coefficient was isolated from other differences. This isolates one mechanism in a new training setting.

| Objective or follow-up | Unseen singles /256 | Old lookups /128 |
|---|---|---|
| Frozen lookup parent | 51 / 46 / 50 | 128 / 128 / 128 |
| All-row KL ×4 | 47 / 45 / 51 | 111 / 117 / 128 |
| All-row KL ×1 | 93 / 75 / 89 | 98 / 104 / 126 |
| Gold without KL | 151 / 209 / 232 | 73 / 109 / 121 |
| Replay-only KL ×4 | 213 / 219 / 256 | 118 / 112 / 128 |
| Freeze embeddings and first two layers | 182 / 116 / 90 | 127 / 128 / 128 |
| Freeze embeddings and last two layers | 147 / 171 / 154 | 110 / 117 / 128 |
| Lower early layer LR, replay only | 232 / 234 / 238 | 128 / 127 / 128 |
| Lower LR plus aligned binding | 234 / 221 / 225 | 127 / 128 / 128 |
| Lower LR plus shuffled binding | 202 / 192 / 205 | 115 / 120 / 127 |
| Extra 256 updates at 24 new / 8 old | 235 / 235 / 255 | 128 / 127 / 128 |
| Extra 256 updates at 16 new / 16 old | **238 / 235 / 253** | **128 / 128 / 128** |

The all-row ×4 new-task KL gradient opposed answer CE in eight of nine sampled measurements on the final attention output and shared head. The replay-only improvement is consistent with suppressing an unhelpful teacher target. Its normalization also changes the relative old weight. The two continuation arms both anchored the earlier query representation. The more balanced schedule qualified a competent local parent, but the gain over 24/8 was only 0.26 percentage points on pairs. Its superiority was rejected. The earlier losses remain recorded.

## 6. Where multi-step learning failed

The joint sample has 256 items across unseen ordered programs and unseen name pairs. All programs start from the same qualified state. The adaptive arm used training-loss history only. The uniform arms used identical stream hashes. The auxiliary gradient cap was usually near one. Mining reduced distinct tracked training pairs from 2,610–2,658 to 2,029–2,061 without consistent gains.

| Candidate | Correct /256 | Pairs /128 | Previously correct singles lost /1,920 tested |
|---|---|---|---|
| Frozen one-step parent | 47 / 59 / 63 | 7 / 6 / 9 | 0 / 0 / 0 |
| Direct two-step supervision | 89 / 63 / 67 | 15 / 9 / 13 | 94 / 182 / 23 |
| First-step prefix credit | 73 / 60 / 83 | 8 / 3 / 13 | 87 / 90 / 76 |
| Batch-shuffled step credit | 72 / 73 / 95 | 11 / 10 / 20 | 82 / 113 / 16 |
| Prefix credit and hard mining | 69 / 63 / 73 | 9 / 5 / 10 | 109 / 149 / 54 |
| Generated state, opcode, answer | 96 / 82 / 99 | 17 / 15 / 15 | 74 / 138 / 11 |
| Generated initial value control | 60 / 64 / 83 | 9 / 7 / 14 | 127 / 215 / 16 |
| Generated shuffled-state control | 66 / 75 / 70 | 9 / 11 / 8 | 46 / 133 / 12 |

The three-token generation format is a separate 384-update experiment. Only its two controls share the format and budget. The model generated the correct first state on 196/136/211 cases, the correct second opcode on 95/113/71, and a fully correct trace on just 45/37/39. This exposes a failure to carry the instruction through generation. Gains on the last digit alone overstated success.

All 21 trained composition checkpoints were restored and checked on every local old case, 128 names and 1,920 single operations. The initial competent states had 1,806/1,738/1,873 correct singles. For seed 227, generated traces gained 37 and lost 11 old single answers. A positive net change of 26 would have hidden this loss. **All candidates failed retention.** [Full losses for 211](../../../experiments/v9b_learn/results/full-211.json) · [223](../../../experiments/v9b_learn/results/full-223.json) · [227](../../../experiments/v9b_learn/results/full-227.json)

### Frozen sequencing isolates the missing skill

[The parser experiment](../../../experiments/v9b_learn/rollout.py) uses the known record syntax to issue one command at a time and place the network's generated value back in the requested slot. The parser performs no operation arithmetic and never receives a reference intermediate. It supplies a decomposition and a working-memory update, so this is a system diagnostic. All feedback controls use the same number and length of calls. Direct decoding uses fewer calls.

| Fold 0, all 1,856 joint cases | Correct across the three seeds |
|---|---|
| Direct single call | 406 / 453 / 459 |
| Two calls, feedback disconnected | 400 / 434 / 412 |
| Put result into distractor | 444 / 489 / 431 |
| Reverse operations | 1,298 / 1,247 / 1,359 |
| Carry generated state in order | **1,657 / 1,539 / 1,765** |
| Every intermediate also correct | 1,655 / 1,534 / 1,764 |

On the 400 valid order-sensitive cases, in-order carry scored 347/313/376 versus 22/61/3 reversed. Many other operations commute, so a high reversed total was expected. Fold 1 in-order carry reached 1,662/1,534/1,767 of 1,856. Only fold 1 cleared every local two-step comparison. Fold 0 lost two logic items in aggregate against reversed order for seed 211. Three-step screens failed in both folds. The repeated last operation permits cancellation shortcuts. No independent or native claim follows.

## 7. Reconciliation and priorities

1. **Wait for the coordinator's reconciled diagnostic before deciding native training.** Run 1079540832992874 was last recorded as active. It was not queried or altered. Verify the scientific status, immutable parent, exact tokenizer and graph, old answer identities, rank versus greedy behavior and independent exclusions. The status of a provider task cannot establish model quality.
2. **Check binding on authorized fresh development pairs.** If answers ignore a swapped operand or entity, measure the relevant residual under same-position self, preceding-position and counterfactual controls. Only if those measurements support a binding failure should the cross-row objective be tested against the same controls. The lookup experiment uses a known schema with explicit entity labels.
3. **Check supervision conflict before adjusting KL.** Measure actual agreement on authorized new tasks and gradient conflict alongside protected replay. Use teacher-location and weight controls, with a full old-item audit. All-row weak-teacher pressure is the strongest negative learning result. The padding correction is separately testable without changing architecture.
4. **Investigate instruction carry if individual operations work.** Compare the first failing generated position with a controlled execution of one learned step. The current trace, mining and gradient balancing experiments do not justify scaling. Avoid treating a parser-assisted score as standalone reasoning.
5. **Keep deployment and promotion closed.** The historical and independent milestones remain 176/176 and 1,024/1,024 with the separate custody, retention, unsupported-assertion and control gates. The 27 models, 56 blocks and 29 datasets, previous work, workflows, quota guard, production services and historical checkpoints were left intact. No cloud job, accelerator, paid service, model addition or production change was used.

## Verification

The base is [5ebd819](https://github.com/ahmednabeelshah/vincent-ai/commit/5ebd81926fd4834ec396718580c26ec07391538e). Reviewed main at 43bb391ed45961549a177b2a2dbf5e6c685348c7 and the R3 branch at 26f39372915d46656550e86443de00e6ba9481a6. Local CPU tests passed 35 new, 30 prior CPU, three tokenizer/kernel contracts and eleven existing scoring/diagnostic cases. Zero skips. All 79 research files matched local Git objects after publication. The driver exposes the individual stage commands. Training was executed stage by stage. The shared runtime acceleration assignment is separate.

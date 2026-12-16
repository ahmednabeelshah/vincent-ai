# Vincent V9B | Local CPU research results

16 December 2026 · [Tested source](https://github.com/ahmednabeelshah/vincent-ai/tree/00a22de2556d8de3a635f0a0f5c204a0ee824bcf/experiments/v9b_next) · [Reproduction](../../../experiments/v9b_next/README.md) · [Evidence](../../../experiments/v9b_next/results)

**The strongest result was 14.7% less elapsed time for a local test workload with identical outputs.** Sharing exact hidden states across readouts saved more time than parallel training alone. No intelligence intervention cleared the controls. The latest verified V9B record remains **12/176**, with 8/20 scanner, 4/156 other and 0/24 transfer. No new private score, production speedup or zero-forgetting result is established.

Run 1079540832992874 belongs to the coordinator. The latest repository handoff recorded it as running. No verified scientific output accompanied that entry. It was neither polled nor changed. The private checkpoint and pinned private corpus were absent locally. No candidate was selected or promoted. Every intervention below is isolated from the active diagnostic.

## 1. What the evidence covers

The archived recovery identifies parent manifest `bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661`, 27 peer banks, 56 blocks and 29 registered datasets. Twenty-five banks have two expansion blocks and two have three. There are 40 projection slices, ten SwiGLU expert blocks and six Kimi expert blocks. Nine V9 source identifiers still require private resolution. No data was newly admitted.

The earlier untrained all-peer source receipt covered 29 initial blocks across all 27 peers. All 29 had a nonzero logit response. Median L2 response was 0.0804 across 20 projection slices, 0.1041 across five SwiGLU blocks and 0.1071 across four Kimi blocks. This establishes connectivity in that earlier graph. It cannot establish reasoning utility, redundancy or a ranking on trained V9B.

For new measurements the existing R3 fixture supplied the repository's attention, routing, bank, normalization, tokenizer and head code with small random matrix stand-ins. It has three layers, hidden width 16 and a byte vocabulary of 265. The larger timing comparison used deterministic tensors of width 128 and vocabulary 1,024. No model, expansion block, external teacher, private weight or persistent optimizer state was added.

## 2. Information transfer

[Communication measurements](../../../experiments/v9b_next/results/communication.json) cover all 83 locations, across seeds 127, 131 and 137. The 3,984 intervened batch forwards are 83 locations × two donor conditions × four batches × two banks × three seeds. Each bank has 16 language groups with four related texts per group. Changing the requested value and changing only the distractor form separate counterfactuals. The target is the next digit. The primary unit is a pair in which both changed answers must be correct.

For each bank or block the probe transplants the last prompt activation, then measures the change in the target-versus-foil logit margin. It reports the intact-minus-swapped effect separately for the fact and distractor, the difference between those effects, actual last-position route exposure, and norm after applying router and block gains. Shapes and prompt positions are checked. Hooks unwind even on failure.

| Measurement | 27 peer banks | 56 expansion blocks |
|---|---:|---:|
| Range of mean effective output norm | 0.0564–0.2274 | 0.00566–0.02278 |
| Range of mean absolute fact-minus-distractor effect | 0.000169–0.001305 | 0.0000117–0.0001124 |

All 83 had measurable signal. The test fixture explicitly sets each expansion gain to 0.1. Its weaker block signal cannot diagnose a trained bottleneck. A sign or norm alone is insufficient to choose a route. The previous 1,891-pair random-graph scan was inconclusive and was not repeated.

| Intervention | Matched comparison | Result on the fixture |
|---|---|---|
| Router logits scaled by 0.5 | Intact and cyclically permuted logits | No paired gain |
| Exact key retrieval from the supplied records | Equally long distractor record and original two-record input | Relevant record located on every development text, zero correct answer pairs |
| Orthogonal mapping from penultimate to final state | Same mapping with mismatched calibration anchors, same blend ratio | No paired gain |
| Subtract calibration logit prior | Intact head and digit-only choice | No paired gain |

The unrestricted parent and all unrestricted interventions returned zero correct first digits on these prompts. Restricting choice to digits gave 4–14 correct individual items per 64, yet **0/32 pairs** in every seed and bank. This is a useful failure case for the metric. Single-item performance hid a failure to respond consistently when the answer changed. The fixture provides no positive evidence for scaling any intervention.

The four screens all failed. Each required at least a five-point paired gain over parent, no decline in any development category, no previously correct item lost and positive adjusted lower bounds against both controls in both banks. The paired bootstrap averaged seeds within group before 10,000 draws stratified by the four vocabulary categories, with one-sided 0.05/16 adjustment. All paired changes and lower bounds were zero. The four vocabulary categories here exercise the same binding task. They do not measure four-domain intelligence.

## 3. CPU efficiency

The CPU environment used Python 3.12.16, PyTorch 2.11.0+cpu, NumPy 2.2.6, Numba 0.61.2, llvmlite 0.44.0 and safetensors 0.7.0. A clean import exposed a missing packaging dependency. Version 25.0 and all transitive versions are in [requirements.lock](../../../experiments/v9b_next/requirements.lock). Nine CPUs were visible to affinity. Probes capped concurrency at four. BLAS nesting was disabled. No bounded cgroup memory evidence was available, so the optional large dequantized-weight cache stayed off.

### Whole local pipeline

[Recorded pipeline trials](../../../experiments/v9b_next/results/pipeline.json) include extraction, training and greedy generation. The workload kept 32 fit and 32 replay rows, 64 steps per arm, three disposable readouts, the frozen head and 16 diagnostic prompts. Each arm used the existing greedy decoder, batch size four and 64-token limit. Conditions rotated in order across three seeds.

| Configuration | Median trial | Three trials plus common startup | Relative throughput |
|---|---:|---:|---:|
| Sequential | 8.850 s | 28.320 s | 1.00× |
| Three independent one-thread arms | 8.444 s | 27.621 s | 1.03× |
| Three arms plus identical-prefix reuse | 7.261 s | 24.158 s | 1.17× |

Generation accounted for 8.45 seconds in the median sequential stage measurement. Training alone was approximately 0.145 seconds. The shared path reused 524 of 3,072 padded batches within a single decode call. The key includes every padded input token and shape. Diverging trajectories use fresh states. Peak cache payload stayed below 16 MiB. The setup-inclusive comparison adds one measured 2.318-second common initialization to each group. It excludes separate parity audits. Peak pipeline process RSS was about 376 MiB.

All trial hashes matched for trained weights, loss traces and generated replies. The original decoder also matched under separate tests of different heads, mixed lengths, divergent prefixes and eviction. Parallel training by itself missed the 10% total threshold. Exact sharing plus parallel training cleared it locally. The benefit depends on overlap, memory and model shape. No setting was installed into Vincent.

### Training and caching

[Crossover results](../../../experiments/v9b_next/results/crossover.json) use four order rotations per seed, twelve timings per configuration and shape. Each timed comparison runs all three arms. The 128 fit and 128 replay token slots per update, schedule, optimizer and precision remain fixed. Separate audits hash every loss, gradient, AdamW moment and updated weight, plus final decisions.

| Threads × workers | Small fixture median | Larger tensor median |
|---|---:|---:|
| 1 × 1 | 138.21 ms | 840.15 ms |
| 2 × 1 | 137.21 ms | 692.19 ms |
| 4 × 1 | 220.11 ms | 690.99 ms |
| 1 × 3 | 113.33 ms | 390.67 ms |

One thread per independent arm gave 1.22× and 2.15× median training throughput respectively, with exact audited trajectories. Four threads slowed the small case. The selector falls back to serial if parity fails, warm or total benefit is below 10%, or any seed is slower. This is a workload-specific software screen.

[Feature and kernel results](../../../experiments/v9b_next/results/performance.json) show 352 supervised tokens per split. An identity-bound entry checks frozen parameters, buffers, configuration, tokenizer, ordered IDs and labels, caller identity, thread mode and payload integrity. It rejects changed inputs and active hooks. Verified hits took 8.98 ms versus 203.99 ms for extraction. The conservative cache cost including a 452.91 ms build and five reads was 2.05× faster than five fresh extractions using the measured medians. Existing R3 already shares features within one fit. This benefit applies only to additional requests for identical frozen data. Skipping the vocabulary projection alone took 208.56 ms and failed the speed criterion.

| Ranking implementation | Median warm call | First call plus 700 timed calls |
|---|---:|---:|
| Eager PyTorch | 57.49 µs | 40.64 ms |
| NumPy | 80.57 µs | 56.78 ms |
| Numba serial | 10.47 µs | 569.47 ms |
| Numba parallel | 11.58 µs | 762.29 ms |
| TorchScript | 55.63 µs | 72.22 ms |
| Inductor | 32.13 µs | 19,481.53 ms |

All backends agreed on ties and shape checks. Every alternative failed the fixed-workload total-time threshold. Keep eager ranking for this local shape. OneDNN was available. Parallel file hashing matched serial SHA-256. No new I/O speed claim is made. The session cache shares complete states, avoiding changes to causal KV semantics, dtype, optimizer algebra or precision. The earlier fused AdamW, reused student logits, teacher probability caching and pre-gather variants remain excluded because of drift or negligible gains.

## 4. Regression and independent evaluation

[44 local tests passed](../../../experiments/v9b_next/results/tests.json) with no skips. Thirty cover the new framework, three exercise the existing tokenizer, JIT and file hashing contracts, and eleven cover existing CPU scoring, head selection safeguards and diagnostic classification. Checks include all 12 possible single-loss positions in the fixed regression fixture, gains concealing regressions, disabled-path parity, repeated execution, incorrect labels and IDs, changed model weights, corrupt caches, hook cleanup and tampered signatures. Passing software tests does not prove retention on private V9B.

The deterministic overlap screen compared 576 rendered prompts, 384 unique, with 14,436 public exposures. Repetition occurs when the excluded distractor changes. Public screening does not establish private or semantic clearance. No fixed or independent answers entered training.

[Independent custody](../../../experiments/v9b_next/CUSTODY.md) defines 1,024 empty slots, 256 per domain, 32 solution families per domain and eight linked variants per family. Three distinct signing roles bind the diagnostic, freeze, blind panel, results and independent repeat. A durable, externally controlled ledger spends the lock and item identities before inference. A separate 128-item unsupported bank and per-domain old-skill retention are mandatory. No sealed questions, external credentials, real signed releases or independent grades were created. External authors, answer verification, raw-output audit and one-use custody are still required.

The owner milestone remains 176/176 historical and 1,024/1,024 independent, retaining each of the original 12 and every previously correct old-skill item. Require zero unsupported assertions, at least 52 net independent gains over parent, no domain drop and a positive adjusted lower bound against each of 17 locked comparisons. Failure or missing evidence keeps promotion disabled.

## 5. Research order after evidence arrives

These priorities concern measurements only. The framework makes no final training choice.

1. **Verify the completed diagnostic first.** Check exact source, task and panel identity, successful scientific status, frozen parity, all 27 peer and 56 block omissions, the 12 historical successes and separate development performance. A provider success alone cannot clear this gate.
2. **Separate output errors from upstream errors.** If greedy failures coexist with strong conditional ranks, test the readout and calibration against shuffled anchors on new development families. If replies are already parsed but wrong, prioritize representation and fact binding. Avoid format-only recovery claims.
3. **Trace selected signals only after independent replication.** Compare relevant and irrelevant donor effects, then test reversible routing under matched controls. Never select from raw norm or single omission alone. R2 lost 11/15/7 old answers and the R3 gated fixture lost 22/0/14. Those approaches remain rejected.
4. **Profile exact sharing on the authorized native CPU workload.** Measure cold load, full-state identity cost, reuse fraction, memory, training, decoding and all outputs before any operational use. Reject if the end-to-end gain disappears. No duplicate scientific job is warranted merely to time kernels.

## Provenance

The isolated branch is `cpu/v9b-next-local-20261216`. It inherited research commit `26f39372915d46656550e86443de00e6ba9481a6`. Main was reviewed at `43bb391ed45961549a177b2a2dbf5e6c685348c7`. [The measurement criteria](https://github.com/ahmednabeelshah/vincent-ai/blob/53075157d2b3ec8590abf10da0892a2a06d3234e/experiments/v9b_next/PROTOCOL.md) preceded the measurements. All 22 committed research files matched their local Git blob identities on readback. No cloud test was requested or dispatched. Both source branches and the isolated branch retain the disabled Git deployment setting. There was no change to production, credentials, workflows, release policy, models, datasets or historical checkpoints.

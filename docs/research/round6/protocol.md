# Vincent V9B • Round 6 protocol

## Decision and evidence boundary

Keep the original checkpoint and all components. The current decision is **hold every learning arm**. CPU engineering evidence is separate from actual-model evidence. No goal has been scored as achieved. The targets remain 176/176 on the original historical benchmark, 1,024/1,024 in independent custody and zero lost previously correct cases across the specified retention panels.

The [run ledger](receipts.json) pins the reviewed source per entry. The [literature review](literature.md) explains why these hypotheses warrant controlled tests. The [execution guide](execution.md) lists prerequisites and blockers. Private model results below come from previously recorded repository receipts. This round did not execute the private model.

## Root-cause analysis

| Evidence | What this rules out or leaves open | Next discriminator |
|---|---|---|
| [Native evaluation](../V9B_LOCAL_ADAPTIVE_20261216.md) found 172 parsed and 12 correct out of 176. Development had 35 parsed and 1 correct out of 36. | 160 and 34 parsed answers respectively were wrong. Repairing only unparsed outputs cannot account for the deficit. Parsed errors could still be bad values, copying, formatting, token generation or task misunderstanding. | Log format-only numeric matches, unparsed answers, budget stops, conditional token hits, first wrong margin and single-prefix disagreement separately. Preserve the original strict parser. |
| [Round 2](../V9B_LOCAL_NATIVE_ROUND2_20261216.md) observed gradients at all three depths and conflicts on two routers in both probes. [Round 3](../ROUND3_LOCAL_WHOLE_MODEL.md) found nonzero gradients on 395 tensors in one update. [Round 4](../local_round4_conflict_10.json) found 14 conflicts in 30 router checks. | A completely disconnected graph does not explain these samples. Negative cosines are local observations. Cold optimizer state, direction, interference and scale remain candidates. | Compare full CE to head-only and whole-path first-error bonuses, then compare replay CE to actual groupwise post-AdamW displacement protection. |
| [Control](../local_round4_conventional_10_dev36.json) left all 36 generations unchanged. [Answer-focused](../local_round4_answer_reconstructed_dev36.json) reduced answer CE from 2.4727615 to 2.4480691 across 324 supervised tokens. Both scored 1/36. | Better conditional probability can leave the greedy ordering unchanged. The answer receipt compares text digests for 27 cases only. No evidence that more updates of either recipe will fix generation. | Isolate first divergence, delimiters, new operands and reversed compositions. Require paired generated gains. |
| Final-layer omission effects on CE changed sign. Static/adaptive routers had no paired wins. A three-layer readout's 2/27 selection result became 1/36, tied with parent. | Heterogeneous representation mismatch and routing collapse remain hypotheses. A specialist's gate, gradient or weight count is insufficient evidence. | Measure all 27 bank omissions, 56 block mutes, rank, norms, gate saturation, cosine and paired interactions. Test conditional credit and detached alignment separately. |
| [Corpus builder](../../../vincent/neural_fusion/build_trading_corpus.py) and [reference rows](../../../vincent/neural_fusion/unified_trading.py) retain two source kinds and no per-row family. The [older parity notebook](../../../notebooks/research/cpu_v9b_round45_training_parity.py) required three distinct values after family fallback. | This selection cannot succeed under that schema. Private run 671016169855139 stopped at DATA_BOUNDARY with zero updates. The summarized exception lacks a line number, so an earlier boundary failure remains possible. | A new, explicitly different engineering workload uses three fixed echo strings. The scientific data audit still verifies the pinned private corpus and excludes ambiguous rows. No pass is inferred for the failed job. |

## Cross-agent decisions

* ChatGPT's integration at `aaf0ed5ee4cdd257b61ab2ed958b97be92b422ee` supplies the latest custody reader, original control and private inference receipt. Both legacy locations and the new immutable marker namespace are supported for retention. No transfer or reconstruction takes place.
* Codex's [native engine](../../../experiments/v9b_engine) and [Round 5](../round5/README.md) provide resource bounds, paged Adam, reference replay, fixture construction and causal omission machinery. Keep the 263/395 gradient mismatch for cut replay as a rejection. The isolated paged update is insufficient for selection.
* Claude's [runtime](../CPU_RUNTIME_ACCELERATION.md) provides guarded incremental decoding, validated omission cache, workqueue dequantization and restore alternatives. The [actual receipt](../round45_actual_inference_282529321754040.json) reports 75.638 s to 15.838 s on nine prompts with 9/9 exact generations, zero fallbacks, 234.871 s whole job and 2,390,994,944 bytes peak RSS. The weight cache took 73.067 s plus 5.522 s setup. Reject cache amortization for that workload. Keep 27 remaining cases separate.
* Gemini's [V11 handoff](https://github.com/ahmednabeelshah/vincent-ai/blob/b81d5272c7fbb64b872027610f5067b837eeaca1/docs/V11_HANDOFF.md) contributes provenance, byte-alignment and counterfactual control designs. Retain exact tokenizer suffix and round-trip checks. External teachers, sparse top-k, new quantization and assisted reasoning would change custody, arithmetic or what is measured. They remain outside this V9B track.
* Round 5's corrected synthetic speed screens reported best 1.44× training and 4.13× decoding at two threads, with a separate 27.74% RSS reduction in a different fixture. The combined intervention tied control at 26/48 with 7/12 versus 8/12 retention. No repetition or extrapolation to private weights.

## Matched experiments

Use the reentrant FP32 control with one current and one replay row. Average the assistant-token means per row, accumulate gradients in replay-first order, clip globally at 1, and take one AdamW step with foreach and fusion disabled. Keep the auxiliary coefficient at 0.01. No bank is removed. Each ablation starts with the same original weights and fresh moments. Confirmation uses identical sample streams, reference decoding, optimizer schedule, evaluation IDs and CPU thread count. Auxiliary interventions cost extra forwards or memory. Report time and memory separately.

| Arm | Single intervention | Prediction to test |
|---|---|---|
| control | Current plus replay with ordinary CE | Establish matched optimization and forgetting |
| prefix | Add 0.20 CE at first wrong causal prediction including stops | More correct whole responses, beyond teacher-forced gains |
| head | Detach hidden states only for that bonus | Localize benefit to the output map |
| credit | Rotate one bank across depths, leave other gates unchanged, supervise router log odds using signed target-versus-fixed-rival effect, coefficient 0.05 | Useful low-probability contributors receive credit without sparse removal |
| align | Pull the intact state toward a detached omission only when both margin and likelihood improve, coefficient 0.10 | Better representations help on novel operands and compositions |
| guard | Project the actual AdamW change by group against replay, cancel any remaining uphill group after roundoff | Preserve more old answers for the same teaching effort |
| joint | Prefix, credit, alignment and guard | Test complementarity against each single mechanism |

A ten-update pilot samples ten of 27 bank positions. The separate exhaustive probe covers every bank on two contexts. Credit can be context-specific and joint effects can conceal cancellation. The head bonus still includes ordinary backbone training. Alignment is a within-network intervention with no proof of imported knowledge. The guard retains unconstrained moments and guarantees only a local derivative constraint.

## Public synthetic comparison

[Machine receipt](screen.json) from Actions 49941014744. Three reduced native initializations, 13, 29 and 47, share the same task IDs. Ten updates on the first-bit rule establish a disposable parent. Ten paired updates teach equality with replay. Each seed uses eight development and four old cases, deterministic greedy generation with a three-token cap for single-letter answers. Inputs differ by identifier and repeat bit patterns. This is an engineering stress test with correlated items and a binary outcome. The measured 67.236 s includes setup, warmup, all arms and scoring. Peak process RSS was 510,033,920 bytes. Four cores and 13,348,301,209 bytes of process address space were admitted during the comparison.

| Arm | Development by seed | Total /24 | Retention /12 | Development wins / losses vs control | Retention wins / losses vs control |
|---|---|---:|---:|---:|---:|
| Warmed parent | 5, 2, 4 | 11 | 8 | — | — |
| Control | 4, 4, 7 | 15 | 9 | 0 / 0 | 0 / 0 |
| Prefix | 4, 4, 4 | 12 | 7 | 3 / 6 | 3 / 5 |
| Head | 6, 4, 6 | 16 | 10 | 2 / 1 | 1 / 0 |
| Credit | 4, 4, 7 | 15 | 9 | 0 / 0 | 0 / 0 |
| Alignment | 4, 4, 7 | 15 | 9 | 0 / 0 | 0 / 0 |
| Guard | 6, 4, 6 | 16 | 10 | 2 / 1 | 2 / 1 |
| Joint | 6, 4, 6 | 16 | 8 | 2 / 1 | 0 / 1 |

Every apparent net gain came from seed 13 and was partly lost on seed 47. Head lost an old case relative to the warmed parent at seed 29. Guard preserved the warmed parent's successes in this fixture but lost a retention case relative to control. No consistent winner. The selector cannot advance synthetic evidence.

## Private capacity and data plan

The authorized internal source contains 30,509 training records and 2,069 validation records. All 29 external registrations must remain present and closed to training. The audit verifies the fixed ledgers and input hashes, examines each eligible row, and separates exact-grammar arithmetic checks from unverified answers. It flags contradictory copies, duplicates, domain concentration, answer and rationale proxies, excessive width, control tokens and leakage. A shared template count is a warning. Symbolic keys can overexclude distinct ordered examples and miss paraphrases. No claim of total leakage clearance, answer correctness or inspection of inaccessible upstream datasets.

Two synthetic settlement codes have 20 teaching examples. Updates 1–5 teach the first code and 6–10 teach the second with replay. Evaluate 16 new-operand tasks at 0, 5 and 10, including reversed order, distractors and strict thresholds. Keep a separate 36-item development panel, reference batch 3, budget 64. Inspect the first four rule outcomes after the second lesson. Repeated diagnostics remain exposed. Input and batch identity are bound to the protocol. Training-only errors drive the optional adaptive sampling and rate ablation, which is limited to ten updates. The matched study uses fixed draws and the same decaying rate. Do not tune on the historical or independent panels.

All three seeds must each gain at least two development answers and one transfer answer over the stronger of matched control and parent with no item regressions. Later stages must improve at least one panel over their own previous stage. Unstable controls, missing baselines, drift, duplicate work or loss-only changes block advancement. These are conservative research spending rules introduced in this round. They leave the original benchmark definitions untouched. No automatic promotion, compute dispatch or claim of general intelligence.

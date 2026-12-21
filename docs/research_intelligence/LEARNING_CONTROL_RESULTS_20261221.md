# Learning control results: 78 matched experiments (2026-12-21)

Branch: research/native-learning-control-20261221. Design and mechanisms: LEARNING_CONTROL_20261221.md. Handoff with every accepted and rejected mechanism: LEARNING_CONTROL_HANDOFF_20261221.md.
Raw evidence: experiments/learning_control/results/all78.json (78 job records), all78.independent.json, all78.aggregate.md.

## Claims boundary (read first)

* All 78 jobs ran on the stand-in testbed: the real VincentNativeLM class at small scale (3 layers, d_model 128, 9 frozen random int8 peers, vocab 777), 2000 steps, batch 32, on free GitHub Actions CPU. It is not the 617M checkpoint and its frozen peers carry no knowledge.
* A gain here shows that a mechanism learns measurably under matched conditions. It is not a measurement of the native 617M model. That needs the separately authorized Databricks pilot (not submitted).
* CPU seconds were measured on shared GitHub runners, so wall time carries noise of roughly 10 to 15 percent between jobs. They are used as a cost screen only.
* No number below was invented. Every figure comes from the receipts listed at the end.

## Pre-registered rules (fixed before any run, unchanged)

Aggregate rule (aggregate.py): ACCEPTED iff mean paired v2 accuracy gain at least 0.03, gain positive on every one of 3 seeds, paired bootstrap 95 percent interval (tasks resampled) excludes zero, and held-out response CE not worse than control by more than 0.02.

Independent evaluation (independent_eval.py, shares no code with aggregate.py): sign-flip permutation test over tasks, Holm corrected across arms in a cell; stability (across seed std not above max(0.03, 2 x control std), no seed below its paired control by more than 0.03); response CE screen; CPU overhead flag at 15 percent (reported as a cost, never a veto). An arm is SELECTED only if every intelligence and quality screen passes.

Both evaluations agree on every one of the 78 jobs' verdicts (see tables).

## Grid

78 jobs = 3 seeds x 26 cells. Cells: {digit, bpe} encodings x {letter, trace} response formats, with 11 arms (head_bias, head_tie, embed_gain, layer_gain, fusion_gate, balance, choice_aux, answer_weight, pcgrad, combined, all_mechanisms) plus matched control. The digit cells carry all 11 arms plus control (12 x 3 x 2 = 72 jobs); the two bpe cells carry control only (6 jobs).

## Result 1: digit encoding, trace response format (the decisive cell)

Control: v2 accuracy 0.3190, per seed [0.3008, 0.3086, 0.3477], response CE 0.0895.

| arm | v2 acc | gain vs control | per seed gain | gain CI95 | Holm p | CE delta | CPU overhead | verdict |
|---|---|---|---|---|---|---|---|---|
| choice_aux | 0.4219 | +0.1029 | +0.133, +0.117, +0.059 | [0.056, 0.152] | 0.0022 | +0.0007 | +5.4% | ACCEPTED, SELECTED |
| combined | 0.3867 | +0.0677 | +0.078, +0.063, +0.063 | [0.025, 0.112] | 0.0459 | +0.0040 | +13.3% | ACCEPTED, SELECTED, dominated by choice_aux |
| answer_weight | 0.3893 | +0.0703 | +0.129, +0.086, -0.004 | [0.033, 0.108] | 0.0080 | -0.0089 | +12.4% | REJECTED (seed 2 negative) |
| pcgrad | 0.3307 | +0.0117 | +0.020, +0.066, -0.051 | [-0.025, 0.048] | 1.0 | -0.0129 | -3.5% | REJECTED |
| head_bias | 0.3320 | +0.0130 | +0.020, +0.027, -0.008 | [-0.020, 0.043] | 1.0 | -0.0042 | +35.8% | REJECTED |
| embed_gain | 0.3281 | +0.0091 | +0.035, +0.012, -0.020 | [-0.031, 0.048] | 1.0 | -0.0052 | +25.3% | REJECTED |
| layer_gain | 0.3177 | -0.0013 | 0.000, +0.012, -0.016 | [-0.033, 0.030] | 1.0 | -0.0049 | -13.6% | REJECTED |
| all_mechanisms | 0.3190 | 0.0000 | -0.039, +0.059, -0.020 | [-0.027, 0.027] | 1.0 | -0.0061 | +30.7% | REJECTED |
| head_tie | 0.3099 | -0.0091 | +0.020, +0.004, -0.051 | [-0.040, 0.021] | 1.0 | -0.0024 | +29.1% | REJECTED |
| balance | 0.3060 | -0.0130 | +0.027, +0.016, -0.082 | [-0.044, 0.020] | 1.0 | -0.0055 | +10.4% | REJECTED |
| fusion_gate | 0.2995 | -0.0195 | -0.016, +0.020, -0.063 | [-0.051, 0.013] | 1.0 | -0.0043 | +30.4% | REJECTED |

## Result 2: digit encoding, letter response format

Control: 0.3932, per seed [0.4180, 0.3633, 0.3984], response CE 0.3958. No arm passes.

| arm | v2 acc | gain | gain CI95 | CE delta | verdict |
|---|---|---|---|---|---|
| embed_gain | 0.4128 | +0.0195 | [-0.018, 0.059] | +0.0011 | REJECTED |
| all_mechanisms | 0.4063 | +0.0130 | [-0.033, 0.057] | +0.0253 | REJECTED (CE worse) |
| balance | 0.4062 | +0.0130 | [-0.029, 0.052] | -0.0029 | REJECTED |
| head_bias | 0.3959 | +0.0026 | [-0.031, 0.035] | +0.0116 | REJECTED |
| fusion_gate | 0.3906 | -0.0026 | [-0.046, 0.039] | +0.0047 | REJECTED |
| pcgrad | 0.3880 | -0.0052 | [-0.040, 0.030] | +0.0064 | REJECTED |
| combined | 0.3828 | -0.0104 | [-0.047, 0.025] | +0.0104 | REJECTED |
| layer_gain | 0.3698 | -0.0234 | [-0.063, 0.016] | +0.0074 | REJECTED |
| choice_aux | 0.3672 | -0.0260 | [-0.064, 0.012] | +0.0179 | REJECTED |
| head_tie | 0.3633 | -0.0299 | [-0.069, 0.008] | +0.0111 | REJECTED |
| answer_weight | 0.3503 | -0.0430 | [-0.086, -0.001] | +0.0116 | REJECTED (harmful) |

The best arm in this cell, embed_gain, has a 95 percent interval that includes zero and a seed (2) below its control.

## Result 3: encoding controls

| cell | control v2 accuracy | per seed |
|---|---|---|
| bpe, letter | 0.3932 | 0.3516, 0.4609, 0.3672 |
| digit, letter | 0.3932 | 0.4180, 0.3633, 0.3984 |
| bpe, trace | 0.2878 | 0.2969, 0.2812, 0.2852 |
| digit, trace | 0.3190 | 0.3008, 0.3086, 0.3477 |

Digit atomic encoding is better than BPE for the trace format (+0.031) and equal in the mean for the letter format (the two means coincide by chance with different seed profiles). Digit atomic encoding is kept (it is also the already retained learning_core finding). No tokenizer or vocabulary change is made: that would break checkpoint compatibility.

## What the accepted repair actually does (extra analysis from the job records)

* choice_aux acts on the answer readout, not on trace execution. Trace token accuracy is 0.9659 versus control 0.9686 and response CE is 0.0901 versus 0.0895 (no difference), while forced letter pick improves by 0.10.
* The letter-pick distribution is less skewed. Over 3 seeds x 256 picks (expected 192 each): control A 298, B 173, C 146, D 151; choice_aux A 208, B 145, C 188, D 227. This is consistent with a repaired output prior, and a fixed letter bias was the failure signature seen on the native model (letter D on 232 of 256).
* Per family gains (pooled over seeds): cond_chain +0.125, dict_get +0.146, factorial_mod +0.084, list_index +0.136, loop_even 0.000, slice_sum +0.083, string_count +0.229, while_count +0.021.
* Family gradient cosine about 0 for both arms; conflict fraction 0.39 versus 0.43. Omitting a peer changes CE by 0.018 versus 0.009.
* Valid answer format 1.0 in every arm.

## Honest caveats on the accepted mechanism

1. Cross-cell comparison. The accepted arm (trace + choice_aux, 0.4219) is better than the plain trace control (0.3190) by 0.103, but the plain letter control reaches 0.3932. The paired difference between trace + choice_aux and the letter control is +0.0286, CI95 [-0.0195, 0.0781], permutation p 0.281: not significant. So the repair fixes the trace format deficit; it is not proven to beat the plain letter recipe. Per seed noise in the letter control is large (0.36 to 0.46).
2. Both choice_aux selection and the independent evaluation hold within their own cell. They do not claim cross-cell superiority.
3. On the stand-in the combined arm is also selected, but it has a lower gain (+0.068 versus +0.103), more mechanisms and more CPU, so choice_aux dominates it.
4. answer_weight shows a large mean gain (+0.070, p 0.008 Holm) but fails the pre-registered sign rule because seed 2 is negative (-0.004). The rule was fixed beforehand and is applied as written. It is the first candidate to retest if more seeds become available.

## Selection by gain, retention, stability and CPU efficiency

| Criterion | choice_aux (selected) | evidence |
|---|---|---|
| Intelligence (v2 accuracy) | +0.1029, CI95 [0.056, 0.152], p_holm 0.0022 | all78.independent.json |
| Sign stability | 3 of 3 seeds positive (+0.059 minimum) | |
| Arm std across seeds | 0.0115 versus control 0.0205 (more stable) | |
| Response quality (CE) | +0.0007 (tolerance 0.02) | |
| CPU | +5.4 percent training seconds (shared runner noise ±10 to 15 percent), zero extra parameters, no extra forward pass | |
| Retention | not measurable on the stand-in (no pretrained knowledge); measured on the native parent in the pilot as arithmetic teacher forced CE on 100 verified examples, compared across arms | request JSON |

## Head scope study (pretrained testbed body, free CPU)

Question: can a head-only change raise v2 without a body update? 5 body seeds, cached features.
Control forced choice 0.2445 (about chance). Best arm frozen_head_both_choice 0.2539 (gain +0.0094, CI95 [-0.005, 0.023]); every gain within +0.011, all REJECTED. Arms that train lm_head lose about 0.15 to 0.17 of arithmetic exact match (EM lost versus pre-adaptation 0.153 to 0.168), arms that freeze the head lose about 0 to 0.007 and their retention CE is better than the control by about 0.10 to 0.11. Conclusion: a head only scope cannot teach v2; and unfreezing lm_head in a naive way damages previously learned arithmetic. The body must be trained, with the lm_head update guarded by a retention probe.

## Calibration (time and memory)

Local 4 core, full size V9B shaped fixture (random weights, 518,578,176 int8 and 72,460,693 fp32 elements): build 3 s, RSS 1.16 GiB after build. Mechanisms bitwise no-op on the full-size model. Forward batch 8, sequence 37: 1.359 s local versus 4.696 s on Databricks (ratio 3.46 central, 3.9 conservative).

| step (fp32 scope, 72.2M trainable) | local s/step | RSS GiB | Databricks projection central / conservative s/step |
|---|---|---|---|
| bs4 seq128 | 4.30 | 4.64 | 14.9 / 16.8 |
| bs4 seq192 | derived 6.4 (22.3 / 3.46) | not measured | 22.3 / 25.2 |
| bs8 seq128 | 7.6 | 5.51 | 26.3 / 29.7 |
| bs8 seq256 | 14.7 | 7.36 | 50.9 / 57.3 |

The wrappers-only scope (1,172 params) is not cheaper in practice (bs4 seq128 3.5 s) because the backward pass through the frozen peers dominates.
Projection is a proxy (random weights, different CPU).

Consequences for the real recipe: 64000 examples per arm per seed at these speeds is about 66 hours, about 17.7 free sessions of 3.75 hours per arm per seed (about 106 sessions for 2 arms x 3 seeds). That is not practical on the free Databricks tier. Only a pilot fits (see the request).

## Receipts

* Stage 1 experiment run 50785214008 (77 of 78 jobs ok; digit/letter/embed_gain seed 0 failed, cause unknown, likely infra).
* Stage 1b re-run of the single missing job: run 50806713021, success (embed_gain digit letter seed 0 = 0.4297).
* Collect runs: 50806030639 (77 results, 1 missing), 50811988095 (merged: 78 results, missing none).
* Contracts CI (all learning control tests, learning core tests): runs 50805984635 (9fec7113), 50806713049 (ad2c59f7), 50807501456 (c7be9faf), 50808192002 (be511bea).
* Independent evaluation re-run locally on all78.json reproduces the committed verdicts.

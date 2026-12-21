# Learning control handoff (2026-12-21)

Branch: research/native-learning-control-20261221. Read LEARNING_CONTROL_RESULTS_20261221.md for the numbers and LEARNING_CONTROL_20261221.md for the design.

## Standing rules carried into this branch

* CPU-first architecture is permanent for Vincent (owner directive on main, commit 2d4f4a6e, in AGENTS.md and HANDOFF.md). GPU stays an optional future accelerator, never a requirement. Nothing in this branch needs a GPU.
* Free GitHub Actions and free Databricks CPU only. No paid compute, no GPU, no production change, no main merge.
* The parent 617,426,443-coefficient checkpoint, its 27 neural banks, 56 expansion blocks and the 29 quarantined dataset registrations are preserved. The pilot reads the parent, trains in memory only, writes no checkpoint.
* Databricks submission needs fresh explicit owner authorization naming the exact request. The diagnostic authorization and the 160 step pilot authorization are both consumed (the pilot was submitted once and held at LOAD). Nothing further is authorized.
* The Qwen480 branch and the Rupaiyya work are untouched. External models are never mandatory.

## Decision summary: mechanisms accepted and rejected (78 matched experiments)

Evidence: stand-in testbed (real VincentNativeLM class at small scale), 3 seeds, 2000 steps, matched control per cell, aggregate rule and independent evaluation agree. This is stand-in evidence, not 617M evidence.

### ACCEPTED (carry to native pilot)

| mechanism | what it is | measured | why accepted |
|---|---|---|---|
| choice_aux objective, weight 0.5 | extra cross entropy over the four option letters at the answer position, on top of the response loss | digit/trace cell: v2 accuracy 0.3190 to 0.4219 (+0.1029, CI95 [0.056, 0.152], 3 of 3 seeds positive, Holm p 0.0022), response CE +0.0007, cpu +5.4 percent, zero extra parameters | passes gain, sign, test, quality, stability and cpu screens |
| trace response format | verified step-by-step trace, then the value, then the letter | token accuracy 0.966, CE 0.09; by itself 0.3190 (worse than letter format 0.3932), required for choice_aux to work | prerequisite of the accepted repair; not a standalone gain |
| digit atomic encoding | numbers as digit tokens | trace cell 0.3190 vs bpe 0.2878 | better or equal, no vocabulary change, checkpoint compatible |

Selected but dominated: combined (+0.0677, p_holm 0.0459, cpu +13.3 percent). choice_aux has a larger gain, fewer mechanisms and lower CPU, so combined is not carried.

### REJECTED (do not carry; each failed at least one pre-registered screen)

| mechanism | digit/trace gain (CI95) | digit/letter gain (CI95) | reason |
|---|---|---|---|
| head_bias | +0.0130 [-0.020, 0.043] | +0.0026 [-0.031, 0.035] | no gain, a seed negative, cpu +35.8 percent in trace cell |
| head_tie | -0.0091 [-0.040, 0.021] | -0.0299 [-0.069, 0.008] | no gain, negative in letter cell |
| embed_gain | +0.0091 [-0.031, 0.048] | +0.0195 [-0.018, 0.059] | gain below 0.03 and CI includes zero in both formats |
| layer_gain | -0.0013 [-0.033, 0.030] | -0.0234 [-0.063, 0.016] | no effect |
| fusion_gate | -0.0195 [-0.051, 0.013] | -0.0026 [-0.046, 0.039] | no effect, cpu +30 percent in trace cell |
| balance | -0.0130 [-0.044, 0.020] | +0.0130 [-0.029, 0.052] | no effect |
| all_mechanisms | 0.0000 [-0.027, 0.027] | +0.0130 [-0.033, 0.057], CE +0.025 | no gain, CE worse in letter cell, cpu +30.7 percent |
| pcgrad | +0.0117 [-0.025, 0.048] | -0.0052 [-0.040, 0.030] | no gain, seed 2 -0.051 in trace cell |
| answer_weight (3x on answer token) | +0.0703 [0.033, 0.108], seed 2 -0.004 | -0.0430 [-0.086, -0.001] | FAILS the sign rule in the trace cell and is harmful in the letter cell. First candidate to retest with more seeds |
| choice_aux on letter format | | -0.0260 [-0.064, 0.012] | no gain, CE +0.018, high seed variance |
| combined | +0.0677 (dominated) | -0.0104 [-0.047, 0.025] | dominated by choice_aux in trace cell, no gain in letter cell |
| bpe encoding | trace 0.2878 vs digit 0.3190 | letter 0.3932 (equal) | not better, keep digit atomic |
| letter response format with any repair | | best embed_gain +0.0195 | none of 11 arms passes |
| head only scope (frozen body) | | | 5 body seeds: no arm learns v2 (control 0.2445, best 0.2539); training lm_head loses about 0.15 to 0.17 arithmetic exact match |
| top1 layer scope | | | rule 2 and 3 fail: choice_aux 0.2943 vs full 0.4219, CE 0.2777 vs 0.0901 |
| top2 layer scope | | | rule 2 fails: choice_aux 0.3802 vs full 0.4219 (-0.0417, margin 0.03) |

### Open caveats that matter

1. Accepted trace + choice_aux (0.4219) vs plain letter control (0.3932): +0.0286, CI95 [-0.0195, 0.0781], p 0.281, not significant. The repair fixes the trace format deficit; it does not prove superiority over the plain letter recipe. The native pilot trains the trace format as the accepted arm only because that is what was pre-registered; a letter format arm is a candidate for a later stage.
2. The gain is in answer readout (letter pick), not in trace execution (token accuracy unchanged).
3. Stand-in peers are random and frozen; fusion mechanisms (fusion_gate, layer_gain, embed_gain) cannot show their value there. Rejection is for the stand-in, not a verdict on how real pretrained banks interact. A native test of fusion_gate remains possible later and is not part of the pilot.

## Native pilot: actual result (2026-12-21)

The owner authorized exactly one 160 step per arm pilot (commit 7326986816790bed9a5e89da0550a3b45e728feb, reviewed research CI 50813694173). cpu_prepare returned READY, free CPU was confirmed and no other native job was running; one submission was made (job 971774479764683, run 847263692154907).

Actual outcome: HOLD at LOAD after about 70 s, status NATIVE_LEARNING_CONTROL_PILOT_HOLD_LOAD_ValueError. 66 source pins verified, actual_model false, optimizer_steps 0, remote_bytes_written 0, checkpoint_writes 0, parent_unchanged true, peak RSS 374,693,888 bytes. There are NO native training metrics: no loss, accuracy, retention or step time was produced and none is claimed. Probable cause (inference, receipt silent): the 12 GiB free memory guard at the start of LOAD, since the host reported about 6 GiB available in the earlier diagnostic.

The authorization is consumed. Notebook v2 (commit 6f612d60, sha256 07b25b585e3f1ba50e44d0ba3296ad87e15f90515ecb6d55e3813cba9739f717) adds memory telemetry and smaller guards but is NOT submitted. New measurement (see LEARNING_CONTROL_SCOPE_AND_SPEED_20261221.md): the fp32 step needs about 6.3 GiB at batch 4 on that host (about 4.7 GiB locally even at batch 1) most likely because autograd keeps a 2.07 GiB dequantized copy of the frozen int8 weights (inferred from sizes, not profiled); v2 would hold again. Recommended v3: recompute dequant in backward plus micro batch accumulation with parity tests.

### Cheaper scope and faster CPU study (results)

| item | outcome |
|---|---|
| top1 layer scope | REJECTED: choice_aux 0.2943 vs full 0.4219 (-0.1276), CE 0.2777 vs 0.0901 |
| top2 layer scope | REJECTED on rule 2: choice_aux 0.3802 vs 0.4219 (-0.0417, margin 0.03); gain over its own control +0.0860 CI95 [0.0456, 0.1302]; CE 0.1092 (+0.0191, passes) |
| exact dequant cache | accepted as optional, about 12 percent faster, +1.9 GiB, not for the free host |
| cached frozen prefix | exact and about 2.7x cheaper per step, only for scopes that were rejected, parked |
| bf16 autocast | about 2.7x faster and about 1 GiB lower peak locally, quality on the real parent UNMEASURED, Databricks CPU type unknown, not adopted |
| full recipe cost | unchanged: about 66 h per arm per seed projected on free Databricks CPU, so a decision grade native recipe still needs an owner chosen CPU host or a validated faster runtime |

## Prepared native request (v1 executed and held; v2 prepared, NOT submitted)

File: docs/research_intelligence/LEARNING_CONTROL_DATABRICKS_REQUEST_20261221.json (written before the submission; its flags describe the prepared state, the actual outcome is in the section above). Status in the file PREPARED_NOT_SUBMITTED_AWAITING_FRESH_OWNER_AUTHORIZATION; all execution, training, GPU, paid and submission flags false.

* Notebook: notebooks/research/cpu_native_learning_control.py, sha256 b6966121cf2d604e672db62b9bbaec212efb7516b85a3fa8200794deeeac3118, 66 source pins (git blob SHA1), Vincent-Review trailer on the commit that adds it, reviewed-research CI must be verified SUCCESS for that exact commit before any submission.
* Design: pilot only. Parent loaded read-only, all 72.2M fp32 parameters trainable in memory (518.6M int8 weights frozen), matched control vs choice_aux (weight 0.5), seed 0, 160 steps per arm, batch 4, max 192 tokens, lr 0.0005, 1600 verified trace programs, 64 evaluation programs x 4 rotations, 100 retention examples (teacher forced CE on verified arithmetic). Exact snapshot and restore between arms, parent inventory of 16 files read before and after, frozen tensor fingerprints, memory guard (12 GiB free at start, 2 GiB per step), deadline truncation voids the comparison.
* Budget: projected about 9,200 s (central) to 10,900 s (conservative) for training both arms, three evaluations and setup; request max wall 13,500 s, training deadline 11,700 s. Peak RSS projected 5.5 GiB at bs4 seq128 and up to 8.2 GiB at bs8 seq256 (proxy calibration, random weights).
* It cannot produce a decision grade accuracy claim (about 2.5 percent of the stand-in example budget). It measures gradient flow, loss decrease, trace fidelity, retention and the real seconds and memory per step.
* Output stays in the job result. Persisting a candidate delta is a separate step needing separate protected storage write authorization.

### Open owner decisions

1. A second pilot submission needs a v3 notebook, a new reviewed research CI run id from the owner and a fresh explicit authorization (the first authorization is consumed).
2. The full recipe (64000 examples per arm per seed) is about 66 hours per arm per seed on free Databricks CPU, about 106 free 3.75 hour sessions for 2 arms x 3 seeds. Options: a cheaper trainable scope (for example top layers with cached prefix, to be tested first on the free GitHub testbed), a faster runtime, or an owner CPU host.
3. Whether to spend a stage on a letter format native arm and a fusion_gate native arm after the pilot.

## Next steps (autonomous, free compute)

1. DONE: pilot notebook pushed, reviewed research CI 50813694173 supplied, one submission made, HOLD at LOAD recorded above.
2. DONE: top1 and top2 scopes tested and rejected; speed and memory probes recorded.
3. NEXT (free GitHub CI, no owner needed): recompute dequant autograd function for frozen int8 matmuls plus micro batch accumulation, parity tests on the real shapes; v3 notebook with guards below 6 GiB. Then the owner supplies a new CI run id and a fresh authorization for one more submission.
4. Free testbed work: retest answer_weight with 6 more seeds on the trace cell; letter plus trace hybrid response; retention probe in the stand-in.
5. Any native result must be fed back into calibration_20261221.json before deciding the scope of the real recipe.

## Where everything is

| item | path |
|---|---|
| design and audit | docs/research_intelligence/LEARNING_CONTROL_20261221.md |
| results | docs/research_intelligence/LEARNING_CONTROL_RESULTS_20261221.md |
| this handoff | docs/research_intelligence/LEARNING_CONTROL_HANDOFF_20261221.md |
| request (not submitted) | docs/research_intelligence/LEARNING_CONTROL_DATABRICKS_REQUEST_20261221.json |
| calibration | experiments/learning_control/calibration_20261221.json |
| 78 job record, evaluations | experiments/learning_control/results/all78.json, all78.independent.json, all78.aggregate.md |
| scope and speed study data | experiments/learning_control/results/scope_study_20261221.json |
| manifests | experiments/learning_control/RUN_stage1.json (78 jobs), RUN.json (stage 1b), COLLECT.json |
| code | vincent/learning_control/{traces,mechanisms,control,aggregate,independent_eval,combine,slim,native_job,head_scope,cached_head}.py |
| tests | tests/test_learning_control*.py (contracts workflow vincent-learning-control-contracts.yml) |
| notebook (v1, executed, held) | notebooks/research/cpu_native_learning_control.py |
| notebook v2 (prepared, not submitted) | notebooks/research/cpu_native_learning_control_v2.py |
| scope and speed study | docs/research_intelligence/LEARNING_CONTROL_SCOPE_AND_SPEED_20261221.md |
| prepare inputs | docs/research_intelligence/LEARNING_CONTROL_PREPARE_INPUTS_20261221.md |
| scope code and tests | vincent/learning_control/scope.py, tests/test_learning_control_scope.py |

## Receipts

Stage 1 run 50785214008; stage 1b run 50806713021; collect runs 50806030639 and 50811988095; contracts runs 50805984635, 50806713049, 50807501456, 50808192002 (all success).

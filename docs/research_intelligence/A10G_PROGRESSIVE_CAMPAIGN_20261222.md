# Progressive native A10G training campaign: one job, one authorization (2026-12-22)

Status: SOURCE READY FOR REVIEW. Nothing here submitted, reserved or authorized any compute. Replaces the separate A1, A2 and A3 experiments of the earlier plan (A10G_NATIVE_CAMPAIGN_PLAN_20261222.md) with one job whose stages run back to back without a restart. Free compute only, no standing policy, no automatic retry, parent checkpoint read only.

## Source (exact)

* repository ahmednabeelshah/vincent-ai, branch research/native-learning-control-20261221, commit 987b957475ccb048af5e93f7383a3bfbe9a5da0c (one Vincent-Review trailer, one notebook in the commit).
* notebook notebooks/research/native_progressive_a10g_campaign_v1.py, sha256 8e753ceeaa19d16079289e7a6dc42f75aed8142620aeb957c19be451203b718a.
* review_file (dependencies empty) digest 7ccfabacba2f1b707168ec4fb0787029ea28fc4913b9d85a3ac50ebb17095159, so request_id 7ccfabacba2f1b707168ec4fb0787029.
* offline contracts on this commit: run 51046616021, success (stand-in only; 13 test modules including the campaign, notebook and device tests).
* implementation pins inside the notebook (git blob shas, verified against the checkout before anything runs): campaign.py c390f32e39e3bcb5ef6a293ad3c2a433bd325850, device_runtime.py 4d0394daa5bc4c91b949301dc1eb97ec467d0ac6 (byte identical to the reviewed copy on research/a10g-native-progressive-20261222, not modified), control.py e8042cff..., lowmem.py 2baf2212..., native_job.py 88f4776e..., gap.py bff5f1ca....
* The Vincent reviewed research workflow run for this exact commit (the admission "ci_run") is not posted anywhere I can read. It is needed by the GPU prepare step and has to be taken from the Actions run of .github/workflows/vincent-reviewed-research.yml on commit 987b9574.

## What the one job does

Startup gates (any failure ends the job as HOLD before one training step):

1. private job guard, source pins, TF32 disabled, exactly one A10G with at least 18 GiB free (device_runtime.admit_a10g).
2. parent inventory read (16 immutable files) and topology gate: 617,426,443 semantic coefficients, 73,586,059 trainable parameters, 27 peer banks, 56 expansion blocks, 543,840,384 persistent int8 coefficients.
3. numerical parity: one real training step on a fixed 2 example batch on the CPU, then the same step on the A10G in FP32. Compared: loss (1e-3 relative), logits norm (1e-3), per group gradient norms after clipping (1e-2), per group update norms (1e-2). Tolerances are fixed in the source, not tuned after seeing a result.
4. memory and throughput: three timed steps per objective at the real batch size (8) over all trainable parameters, micro batch chosen from 8, 4, 2, 1 by out of memory fallback, peak allocation must stay under 85 percent of the device, then parent evaluation (step 0) is measured and the horizon is chosen from the measured step time and the wall clock budget (largest of 500 or 1000 steps that fits all arms with a 15 percent margin; if even 500 does not fit the result is HOLD and nothing trains).

Training (automatic when the gates pass):

* stage adapter, steps 1 to 250: last transformer layer, final norm and lm_head train. stage full, from step 251 to the horizon: all 73,586,059 trainable parameters. One optimizer, one cosine schedule over the horizon, no restart. Banks and expansion blocks (27 and 56) are kept exactly; the frozen int8 banks are fingerprinted before and after.
* three matched arms on identical batches: control (plain trace cross entropy), cdr (copy and derive token weight 3 plus true response rehearsal, 2 examples per step), cdr_null (same weight multiset shuffled over response positions plus response swapped rehearsal). choice_aux is never used. Parent restored in memory between arms.
* evaluation at steps 100, 250, 500 and 1000 (those within the horizon) on held out programs that share no text with training: copy and derived whole number accuracy, format exact, content exact, full exact, template accuracy, teacher forced CE and accuracy, retention CE and accuracy on a disjoint task pool, and greedy generated answer accuracy and valid format rate on the v2 task set at step 0 and at the horizon.
* pre-registered futility: the cdr arm stops (and the null arm is skipped) only if its target gain over control is not above zero at both step 250 and step 500; otherwise it runs to the horizon. Hard guards only otherwise: non finite loss, out of memory, deadline.
* decision at the horizon, single seed, numbers not a significance claim: qualified if target (copy and derive) beats control by at least 0.03 and the null by at least 0.015, content_exact not below control, template accuracy within 0.03 of control, retention CE within 0.10 of control, generated accuracy not more than 0.02 below control. strong if additionally generated accuracy is at least 0.05 above control (and not below the null) or full_exact is at least 0.05 above control.
* candidate custody: trainable fp32 tensors of the cdr arm are written (safetensors plus manifest with sha256, read back and compared, atomic rename, never overwritten) at step 250 and at the horizon only if the arm already beats control on content accuracy, keeps the template guard and the retention guard. Only into /Volumes/workspace/default/vincent_checkpoints/native_progressive_candidates_v1/, and only if that directory already exists with a CUSTODY_AUTHORIZED.json naming campaign_id native-progressive-a10g-v1, scope candidates and parent_writes false. The job never creates that directory. Without it training still runs and the report says custody_authorized 0. Nothing is promoted.

## Report

Flat numeric report (about 150 to 250 keys, none containing "trace" or "token", none nested, survives the bounded run report): parity relative differences, memory and step time, horizon, and per arm per milestone all metrics above, plus decision flags. The exit status names COMPLETE, PARTIAL (budget, futility or truncation, still a valid partial record) or HOLD with the stage that failed.

## Honest limits

* GPU numerical parity and capacity have never been measured. The tolerances above are my pre-set choice for FP32 without TF32; GPU accumulation order can differ, so a parity HOLD is possible and would cost one run without training. The learning rate 5e-4 is the only native rate that has been run (v3.1); it is not calibrated for 500 to 1000 steps, which is a risk of under learning, reported as is.
* Stand-in results (gapA, gapB) motivate the objective only. No claim of native gains exists. One seed per arm; decisions are thresholds, not statistics. Differences smaller than seed noise on the stand-in will not be called wins.
* The adapter stage is the first 250 steps of the same run, so the comparison between adapter only and all trainable parameters is a trajectory view (milestone 250 versus later), not a separately matched arm.

## Resources

Notebook wall budget 16200 s (4.5 h). Suggested execute_job timeout 18000 s, or 0 if the owner configures the zero timeout policy (not configured today). No retries, no second submission, GPU research-v1 route only, paid_compute false.

## RTX PRO 6000 integration (prepared, not built)

Needs: verified device identity (96 GB class, not assumed), a reviewed reversible conversion of the 543,840,384 persistent int8 coefficients to a trainable form with exact reconstruction proof, optimizer state and memory budget, device_runtime generalized by a separate reviewed admit function (A10G admit stays unchanged), and A10G evidence that a mechanism qualified. Not scientifically justified before this campaign reports; unified joint training stays the default comparator (coordinated modular training with unique tensor ownership only if it is not worse).

## Campaign level authorization requested (owner)

One authorization naming request_id 7ccfabacba2f1b707168ec4fb0787029 (commit 987b957475ccb048af5e93f7383a3bfbe9a5da0c) covers every internal stage, GPU research-v1, free compute, timeout 18000 s, one attempt. Optional separate decision: a custodian creates native_progressive_candidates_v1 with the marker so that qualified candidates persist (without it the job is still informative but nothing is saved). Open blockers that are not mine to change: owner zero timeout policy (unconfigured), standalone lease state (BUSY_OR_UNRESOLVED, not touched), provider capacity (unverified, only the real submit can establish it), the reviewed research workflow run id for the exact commit.

# Folded native noise floor null: pre-registration (2026-12-23, written before the run)

**Why.** The folded native candidate (run 980896789588517) failed its tolerances against the recompute chain (run 344063711942473): copy_acc
-0.021, derive_acc +0.025, ret_ce +0.060, with content_acc, template_acc, tf_ce, tf_acc and train loss close and every p0 metric equal
(FOLDED_CANDIDATE_PREREG_20261223.md). The per step folding error on the actual parent is 1.2e-6 relative L2 in the gradient (run 986995079637521).
BF3 on the stand-in was degenerate (no drift from any source). The open question is native: does a per step perturbation of the measured
folding error size move these metrics by an amount like the observed gaps over 250 steps?

**Design.** Same notebook recipe as the folded candidate (control arm, seed 0, step 0 to 250, same data, order, rehearsal, optimizer, schedule
and evaluation), with one change: after each folded backward, every gradient element is multiplied by 1 + 1.2e-6 x N(0, 1) from a seeded
generator (vincent/learning_control/folded_cumulative.py, child_main_noise, off everywhere else). Own chain directory
cumulative_cpu_v1_fold_noise_control_s0; parent read only; nothing promoted. Notebook notebooks/research/cpu_native_folded_noise_v1.py.

**Deviation from BF3's stated next step.** BF3 named a recompute run with a one time weight perturbation. This null uses the folded trainer
with a per step gradient perturbation instead: it injects an error of the folding error's size at every step, as folding does, and it costs
about a third of the CPU time (7.4 s against 21.2 s per step). Stated here before the run.

**Measure.** d_m = |noise run - folded candidate| at step 250 for content, copy, derive and template accuracy, tf_ce and ret_ce.

**Rule.**
- Explained: d_copy >= 0.010 or d_derive >= 0.010 or d_ret_ce >= 0.030 (half the observed gaps or more). Perturbations of the folding error
  size move these metrics as much, so the candidate's gaps are consistent with native run to run noise. Consequence: a new folded candidate
  pre-registration on a fresh pair (control seed 1, folded, against the recompute chain record of the same segment) with tolerance per metric
  = the larger of the original tolerance and 2 x d_m, and the content_acc and tf_ce tolerances unchanged. The failed candidate is never re
  judged.
- Not explained: d_copy < 0.005, d_derive < 0.005 and d_ret_ce < 0.015. Noise of this size does not move the metrics, so the gaps need another
  cause; no folded native runs until a multi step native parity check finds it.
- Otherwise inconclusive: reported; no folded native runs on this basis.

**Validity.** COMPLETE, source verified, parent, frozen and marker unchanged, noise=1, noise_steps=250, every p0 metric within 0.001 of the
recorded p0. Otherwise void. One job, scheduled only when the CPU slot is free (after chain job 6).

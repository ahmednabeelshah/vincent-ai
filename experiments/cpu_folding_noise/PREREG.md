# BF3, folding drift against rounding drift: pre-registration (2026-12-23)

Written before any result. A two step smoke run (code check only) came first.

**Why.** The folded native candidate (run 980896789588517, control seed 0, step 0 to 250) failed its pre-registered tolerances
(docs/research_intelligence/FOLDED_CANDIDATE_PREREG_20261223.md) against the recorded recompute chain (run 344063711942473): copy_acc -0.021,
derive_acc +0.025, ret_ce +0.060, while content_acc (-0.001), template_acc (-0.003), tf_acc (-0.003), tf_ce (+0.005) and train loss (-0.002)
stayed close and every p0 metric matched exactly. The differences go both ways. Gradient parity on the actual weights was exact to 1.2e-6
relative (run 986995079637521). Two explanations remain: (a) folding changes the trajectory more than rounding does, or (b) 250 steps of
training amplify any float32 rounding difference to this size, so the recorded chain is one sample of a noisy process and the tolerance was set
tighter than that noise. As pre-registered, folded native runs stop; this experiment tells which explanation the stand-in supports.

**Design.** experiments/cpu_folding_noise/noise_floor.py, stand-in testbed, seeds 0 to 4, the control recipe (lr 4e-3, batch 4, 250 steps,
cosine to 1,000 examples), measured once at 1,000 examples with 1 thread. Five runs per seed: rec_t1 (recompute, 1 thread), rec_t1b (identical
repeat), rec_t2 (recompute, 2 threads), rec_pert (recompute, 1 thread, trainable weights scaled by 1 + 1e-7 x a seeded normal draw) and fold_t1
(folded, 1 thread). Metrics: content_acc, ce, template, number_copy and number_derived accuracy, retention_acc.

**Rule.** rec_t1b must equal rec_t1 exactly (determinism; otherwise the experiment is void). Rounding floor per metric = the larger of mean
|rec_t2 - rec_t1| and mean |rec_pert - rec_t1| over seeds. Folding is consistent with rounding iff, for every metric, mean |fold_t1 - rec_t1| is
at most 1.5 x the rounding floor, or below 0.005.

**Decision.** Consistent: explanation (b) is supported on the stand-in. The next step is a native noise floor run with its own pre-registration
(the recompute chain recipe, control seed 0, step 0 to 250, with only a sub-rounding perturbation), so that the tolerance for any later folded
native run is set from measured native noise before that run, never from the failed candidate. Not consistent: folding has an effect beyond
rounding on the stand-in; investigate the folded path (fold or unfold order, branch_mode, rehearsal) before any further native use. The failed
candidate's verdict stands either way.

## Result (local sandbox run, code at commit 4192d9e7, seeds 0 to 4; raw values in results_local.json)

rec_t1b equals rec_t1 exactly in every seed (deterministic). All five runs of every seed give identical metrics to 4 decimals: the 2 thread
run, the 1e-7 perturbed run and the folded run alike (seed 0: content_acc 0.4096, ce 0.5751, copy 0.4033, derive 0.4502 in all five). Folding
drift 0, rounding floor 0. By the rule this counts as consistent (every folding drift below 0.005), but the test is degenerate: the stand-in
shows no amplification of rounding at all over 250 steps, so it cannot reproduce or explain the native differences of about 0.02. What it does
show is that folding is exactly as faithful as recompute wherever rounding does not grow. As pre-registered, the next step is a native noise
floor null with its own pre-registration (docs/research_intelligence/FOLDED_NOISE_FLOOR_PREREG_20261223.md).

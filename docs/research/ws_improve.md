# ws_improve: compounding self-improvement loop

Code: `vincent/improve/{skills,engine,stats,...}.py`. Tests: `tests/test_ws_improve.py`, `tests/test_ws_improve_engine.py` (21 pass). Experiment: `experiments/ws_improve.py`. Results: `docs/results/ws_improve.json` (per-arm cycle logs for `targeted` kept in full; the duplicate logs of the other arms and per-arm wall times were trimmed).

## Design

A skill taxonomy of nine arithmetic skills (`add_1d`, `add_2d_nocarry`, `add_2d_carry`, `add_3d`, `sub_2d_noborrow`, `sub_2d_borrow`, `sub_neg`, `mul_1d`, `mul_2x1`), each with disjoint train, dev, gate and final splits. A cycle: score every skill on DEV, pick the weakest (or a uniform random skill for the baseline), generate candidate training data by self-bootstrapping, filter it with two independent verifiers, build candidate models (fine-tune with a replay reservoir, optionally EWC), then run the **promotion gate** on the GATE split.

Gate rule. A candidate is promoted only if (1) the target skill improves by at least `min_gain`=0.03 with a paired-bootstrap 95 percent CI above zero, (2) no skill the champion had mastered loses more than `tol`=0.05 accuracy, and (3) no skill shows a clear regression (CI entirely below zero). Otherwise it is rejected with the failing reasons recorded. The final report uses a FINAL split the loop never sees.

Three hostile candidates are offered at cycles 1 and 2 of the targeted arms: `sabotage_corrupted_labels` (random labels, verification bypassed), `sabotage_no_replay_high_lr` (no replay, 5x learning rate) and `sabotage_biased_labels` (every label shifted by +1, a systematic bias that noise-averaging cannot undo).

## Results (3 seeds, 4 cycles, 3000 train steps per targeted arm)

Macro accuracy over the nine skills on the FINAL split:

| Arm | Mean | Std | Per seed |
|---|---|---|---|
| base (pretrained on easy skills) | 0.254 | 0.010 | 0.244, 0.249, 0.268 |
| uniform (compute-matched baseline) | 0.254 | 0.010 | same as base, no candidate was ever promoted |
| targeted | 0.276 | 0.022 | 0.244, 0.289, 0.293 |
| targeted, replay_min_acc=0.3 | 0.276 | 0.022 | identical to targeted |

Paired bootstrap over final items, targeted minus uniform: +0.021, 95 percent CI [0.012, 0.030].

## What actually happened (read before quoting the headline)

1. **The clean targeted candidate was rejected 12 out of 12 times.** It learns the target skill strongly (target delta +0.57 to +0.96 on `add_2d_carry`) but forgets mastered skills (for example `add_2d_nocarry` drops 0.15 to 0.24, tolerance 0.05), so the gate refuses it. The replay reservoir as configured does not prevent this. The engine as it stands therefore cannot promote its own honest candidates in this setting.
2. **The whole +2.1 point gain comes from a candidate the experiment labelled sabotage.** In seeds 1 and 2 the `sabotage_corrupted_labels` candidate passed the gate at cycle 1 (target delta +0.30 and +0.22), and that single promotion is the entire difference between targeted and base. Seed 0 promoted nothing and ended identical to base. Corrupted labels with greedy decoding act as a weaker, noisier update; less aggressive learning forgets less and the gate, which is an outcome test on accuracy, cannot tell that the data was bad. In total the gate promoted 4 of 36 sabotage offers (all four were corrupted-label offers; 12 per candidate type). The 36 count double-counts: `targeted` and `targeted_replay_all` produced identical decisions, so there are about 18 independent offers and 2 independent promotions.
3. **The gate does reject what damages other skills.** `sabotage_no_replay_high_lr` was rejected 12 of 12 (it wipes `add_2d_nocarry` and `sub_2d_noborrow`, delta about -1.0). `sabotage_biased_labels` was rejected 12 of 12 (no gain on the target, or forgetting). The verifier layer, which is the real defence against bad data, rejects 100 percent of corrupted or biased examples when it is not bypassed; the experiment bypasses it deliberately.
4. **After the first promotion, later cycles are blocked.** Candidates for `add_3d` and `sub_2d_borrow` show no gain on the target (accuracy stays at 0 on `add_3d`, `sub_neg`, `sub_2d_borrow`, `mul_2x1`) and several are rejected for regressing the newly learned `add_2d_carry`. Four of nine skills remain at zero for every arm.
5. **Statistics caveat.** The bootstrap resamples final items (n=2244 pooled over seeds), so its interval reflects item noise, not seed variance. At the seed level the effect is +0.0 (seed 0), +0.040 and +0.025, with n=3. Treat the CI as optimistic.
6. Accuracy is in a low regime (macro 0.25 to 0.29, four skills at floor), so the macro score is dominated by the three skills near ceiling.

## Conclusion

Not supported: that weakness-targeted self-improvement beats a uniform baseline. Supported: the gate protects mastered skills against forgetful updates and systematic label bias. Not supported: that the gate protects against symmetric label noise (it did not). Next step is to fix the engine, not the claim: raise replay so honest candidates pass, add a data-quality check on the training examples (the verifier) as a mandatory precondition of promotion, and rerun with 5 or more seeds.

## Missing pieces

The backup of this workstream lacked Part B (`autoexp`, `trials`); they were not re-implemented.

## GPU migration notes

Replace the tiny model with a LoRA adapter per candidate on a pretrained model. The gate needs 100 to 300 held-out items per skill to detect a 3 point gain; use the paired bootstrap over items within each seed and report the seed-level spread separately. Keep the FINAL split frozen and out of the loop.

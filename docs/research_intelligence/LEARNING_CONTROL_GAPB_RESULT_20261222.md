# Learning control gap study round B: result (2026-12-22)

Run: all 106 jobs of experiments/learning_control/GAPB_RUN.json completed on free GitHub Actions CPU (about 8.5 CPU hours in total, 20 in parallel). Slim results: experiments/learning_control/results/gapb_gapB.json (bot commit 5e163afb). Pre-registration and fixed decision rule: LEARNING_CONTROL_GAPB_PREREG_20261222.md, committed before any result seed (8613d53e, 325c276f); manifest 48684f95. Reproduce every table and verdict with: python -m vincent.learning_control.gapb_aggregate <dir holding gapb_gapB.json> --ref experiments/learning_control/results/gap_gapA.json (tests/test_learning_control_gapb_results.py asserts the verdicts). Testbed: the stand-in (3 layer core, 9 frozen random int8 banks). Nothing here is a statement about the 617M native model, no native training was submitted, no checkpoint was touched.

Determinism check: the native160 control, rerun with the round B code, equals gapA exactly (max difference in content_acc 0.0 over 5 seeds).

## Pre-registered verdicts

| mechanism (target metric) | gain over control | margin over matched null | guards | verdict |
|---|---|---|---|---|
| W5, template weight 0.5 (content_acc, native160) | +0.0256 (5 of 5 seeds positive) | +0.0401 (5 of 5) | template -0.021, content_exact +0.001, retention CE -0.21: all hold | NOT_SUPPORTED: mean gain misses the 0.03 bar, a near miss |
| C, copy token weight 3 (copy_number_acc, whole numbers) | +0.0535 (5 of 5) | +0.0722 (5 of 5) | template -0.0287 (limit -0.03, holds narrowly), content_exact -0.002, retention CE -0.07 | SUPPORTED |
| D, derive token weight 3 (derived_number_acc, whole numbers) | +0.0771 (5 of 5) | +0.0989 (5 of 5) | template -0.0247, content_exact 0.000, retention CE -0.12 | SUPPORTED |
| A, answer letter weight 5 (letter_acc_given_gold) | +0.0051 | -0.0020 | hold | NOT_SUPPORTED: letter stays at chance (0.250 vs 0.245) |
| W5 at long horizon (content_acc) | +0.0094 | +0.0098 | hold | NOT_SUPPORTED |
| K, lookup curriculum at long horizon (letter_acc_given_gold) | +0.0449 (3 of 3) | +0.0951 (3 of 3) | template -0.0005, content_exact +0.035 | SUPPORTED, small in absolute terms (see below) |
| R1, one rehearsal example per step (earlier family content after phase 2) | +0.1363 (5 of 5) | +0.0360 (5 of 5) | new family content -0.010 | SUPPORTED |
| R4, four rehearsal examples per step | +0.2206 (5 of 5) | +0.0726 (5 of 5) | new family content -0.003 | SUPPORTED |
| frozen banks useful (control vs nobank and bankperm, native160) | nobank +0.0270, bankperm +0.0385 content_acc | bankre (other random banks) +0.0032 | needs both at least 0.03 | BANKS_NOT_SHOWN_USEFUL |
| frozen banks useful, long horizon | nobank +0.0178, bankperm +0.0153 | (bankre not run at long horizon) | needs both at least 0.03 | BANKS_NOT_SHOWN_USEFUL |

## Format accuracy versus reasoning accuracy (native160 means over 5 seeds)

| arm | template_acc | format_exact | copy_number_acc | derived_number_acc | letter given gold | content_acc | content_exact | full_exact |
|---|---|---|---|---|---|---|---|---|
| control | 0.9466 | 0.495 | 0.202 | 0.161 | 0.245 | 0.337 | 0.0047 | 0.0020 |
| W5 | 0.9254 | 0.415 | 0.233 | 0.192 | 0.250 | 0.362 | 0.0059 | 0.0020 |
| C | 0.9179 | 0.424 | 0.255 | 0.133 | 0.254 | 0.349 | 0.0031 | 0.0012 |
| D | 0.9219 | 0.399 | 0.171 | 0.238 | 0.250 | 0.347 | 0.0047 | 0.0016 |
| A | 0.9436 | 0.516 | 0.197 | 0.150 | 0.250 | 0.331 | 0.0027 | 0.0004 |

Reading: weighting a token class raises accuracy on that class (C copies better, D derives better) and pays with format: format_exact falls by 0.07 to 0.10 and the template tokens lose 0.02 to 0.03. Whole row correctness (content_exact, full_exact) does not move at all at this budget: it is below 0.006 for every arm. So the honest summary is partial content learning at the expense of format, not more correct answers. C raised copying but not deriving, D raised deriving but not copying (0.133 vs 0.161 for C on derived, 0.171 vs 0.202 on copy for D): the two are separate competences competing for the same small budget. The answer letter did not move with any weighting (A is the clean negative: 5x weight on the letter token leaves the lookup at chance), which fits the long horizon finding that letter lookup is learned last and only after tens of thousands of examples.

## Long horizon (48000 examples, 3 seeds)

Control letter accuracy given gold 0.2995 (gapA control 0.303), K 0.3444, Kshuf 0.2493, W5 0.3086. Per seed K ends at 0.324, 0.324 and 0.385 against control 0.289, 0.299 and 0.310. K reached the pre-registered descriptive level of 0.35 in one seed (at 48000 examples), control in none. K also raised content_exact (0.265 vs 0.231) and full_exact (0.244 vs 0.215). Two cautions: the absolute letter accuracy stays far from solved (chance 0.25), and the null Kshuf sits at chance, below the control, so the margin over the null (0.095) overstates the benefit; the gain over control (0.045) is the honest number. W5 did not carry over to the long horizon (content +0.009).

## Knowledge retention (continual protocol: learn families A, then families B)

After phase 1 the earlier families A score content_acc 0.3675. After phase 2 without rehearsal they fall to 0.2547 (forgetting 0.113) and the template accuracy on A collapses to 0.659. Rehearsal: R1 0.3909, R4 0.4752, against the response swapped nulls R1null 0.3549 and R4null 0.4026. Three things follow. First, most of what rehearsal preserves is format and program familiarity: the null that keeps the programs but swaps the responses already recovers 0.10 to 0.15 of the 0.14 to 0.22 gain, as in gapA. Second, the part that is specific to the true responses is real and grows with dose: +0.036 at one example per step and +0.073 at four, positive on every seed. Third, rehearsal with true responses also keeps learning the earlier families (A accuracy ends above its phase 1 level, negative forgetting), at a cost to the new families that is within noise (-0.010 and -0.003). Rehearsal costs compute: R1 adds about 5100 response tokens and R4 about 24000 over the 160 steps; the null arms use the same extra tokens, so the margins over the nulls are compute matched, the gains over control are not. Content_exact and full_exact stay near zero everywhere in this protocol, so this is retention of partial content, not of whole answers.

## Do the existing banks contribute useful computation? (stand-in answer only)

* Retrained without banks (nobank) loses 0.027 content_acc at native160 and 0.018 at long horizon, on every seed; scrambling the bank outputs across examples (bankperm) loses 0.0385 and 0.015. Full_exact at long horizon is 0.215 with banks and 0.176 (nobank), 0.190 (bankperm).
* Refilling every bank with DIFFERENT random weights (bankre) is as good as the original banks (difference 0.003, signs mixed across seeds). On the stand-in the banks therefore behave as generic frozen random features, not as specific computation.
* Removing the banks from the trained control only at test time hurts much more than never having them: content_acc 0.893 falls to 0.756 (banks off) and 0.792 (outputs scrambled) at long horizon, full_exact 0.215 to 0.029 and 0.124. The trained network depends on the banks it was trained with, but a network trained without them gets within 0.018. Dependence is not the same as irreplaceable computation.
* Pre-registered verdict: not shown useful at either horizon (the mean gains over nobank and bankperm do not both reach 0.03). These banks are random int8 weights; the real banks carry foreign trained weights and may behave differently. The stand-in cannot answer that, which is why the read only native bank diagnostic (lane C source) exists. It has NOT run.

## What this does and does not support

* Supported on the stand-in and worth carrying forward to a qualification on real weights: the lookup curriculum K at long horizon (small), copy and derive token weighting (partial content, bought with format), true-response rehearsal for retention (with the caveat that most of it is format maintenance).
* Not supported: milder format weight alone (near miss), answer letter weighting, W5 at long horizon, the claim that the stand-in banks are useful computation.
* Not shown by any arm: more exactly correct answers. content_exact and full_exact are below 0.01 at the native budget for every arm, and 0.18 to 0.27 at the long horizon. No result here is evidence of native 617M gains, and none authorizes native training or any submission.

## Next steps (proposals only, nothing started)

1. Carry the three surviving mechanisms into the owner approved progressive pipeline as CPU qualified candidates (main directive, 2026-12-22): a combined C plus D plus true-response rehearsal arm against matched nulls is the next free CPU experiment; a native adapter test belongs to the A10G stage and needs its own exact source review and owner authorization.
2. Run the read only native bank diagnostic (lane C) once the live review and prepare are available; it answers the bank question on the real weights without any training.
3. Do not repeat W5, A weighting, choice_aux, W 0.2, S, K at native budget or full batch R.

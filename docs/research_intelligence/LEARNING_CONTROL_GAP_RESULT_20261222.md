# Gap study gapA result: mechanisms with matched nulls on the stand-in (2026-12-22)

Branch research/native-learning-control-20261221. Pre-registration: LEARNING_CONTROL_GAP_PREREG_20261222.md (committed before any result seed ran). Manifest commit dc80f590, 48 jobs on free GitHub Actions CPU, one thread each, all succeeded, records committed by the workflow in experiments/learning_control/results/gap_gapA.json (bot commit c7aff9b0). Aggregation: vincent/learning_control/gap_aggregate.py (the pre-registered rule, unchanged). Test: tests/test_learning_control_gap_results.py (4 passed). Stand-in testbed only: nothing here is a claim about the 617,426,443 coefficient model. No Databricks job, GPU or paid compute was used; choice_aux was not run.

## 1. The stand-in control reproduces the native regime (so the comparison is meaningful)

Native160 protocol (batch 4, 160 steps, 640 examples, lr 0.004 calibrated on seed 99 only), control, 5 seeds: token accuracy 0.762 (native control 0.761), exact 0.002 (native 0), letter accuracy given the gold trace 0.245 (native 0.246, chance 0.25), content accuracy 0.337, template accuracy 0.947.

First wrong token of a control response (share of rows, mean over seeds): copied number 0.660, derived number 0.233, template 0.100, letter 0.005, no error 0.002. So at the native budget a response fails first while COPYING a number out of the program, not while looking up the letter.

## 2. Emergence order with exposure (long protocol, control, 3 seeds, batch 32, 48000 examples)

| examples seen | token | template | number_copy | number_derived | letter given gold | exact |
|---|---|---|---|---|---|---|
| 640 | 0.32 | 0.41 | 0.09 | 0.18 | 0.250 | 0 |
| 2560 | 0.76 | 0.93 | 0.35 | 0.34 | 0.250 | 0.004 |
| 10240 | 0.93 | 0.98 | 0.86 | 0.81 | 0.250 | 0.052 |
| 32000 | 0.96 | 0.99 | 0.96 | 0.92 | 0.257 | 0.151 |
| 48000 | 0.967 | 0.996 | 0.973 | 0.940 | 0.303 | 0.221 |

The long protocol uses batch 32 and lr 0.002, so its 640 example row is only 20 optimizer steps and is not comparable to the 160 steps of native160.

Order of emergence: template, then copy and derive together, then the letter lookup last. The lookup stays at chance until beyond 32000 examples and reaches only 0.30 at 48000. Even there, generation accuracy on the held out v2 tasks is 0.305, 0.270, 0.270 (chance 0.25, valid format 1.0 in all three seeds), so trace fit did not transfer to those tasks. The native pilot saw 640 examples per arm.

## 3. Corrective mechanisms against matched nulls (native160, 5 paired seeds)

| arm | content acc | template acc | letter given gold | exact | retention CE |
|---|---|---|---|---|---|
| control | 0.337 | 0.947 | 0.245 | 0.002 | 3.57 |
| W (template weight 0.2) | 0.387 | 0.830 | 0.250 | 0.001 | 3.25 |
| Wshuf (null) | 0.298 | 0.929 | 0.249 | 0.002 | 3.39 |
| S (scheduled sampling 0.25) | 0.292 | 0.938 | 0.248 | 0.001 | 3.47 |
| Snoise (null) | 0.264 | 0.911 | 0.248 | 0.001 | 5.98 |
| K (lookup curriculum) | 0.355 | 0.925 | 0.250 | 0.002 | 3.37 |
| Kshuf (null) | 0.356 | 0.927 | 0.249 | 0.002 | 3.41 |
| R (retention rehearsal) | 0.286 | 0.922 | 0.249 | 0.000 | 0.503 |
| Rshuf (null) | 0.283 | 0.919 | 0.249 | 0.000 | 0.529 |

Pre-registered verdicts (all four NOT_SUPPORTED):
* W: content accuracy +0.050 over control (positive on 5 of 5 seeds, mean gain above the 0.03 bar) and +0.089 over its shuffled null (5 of 5). It fails the pre-registered template guard: template accuracy falls 0.116 (bar 0.03), token accuracy falls to 0.696 and exact stays at about 0. The same weight multiset placed on random positions (Wshuf) does not help, so the content gain is caused by the targeting, but at this budget it is bought with format accuracy.
* S: content accuracy falls 0.045 below control on 5 of 5 seeds (it beats its noise null by 0.029, so own prediction input is better than random noise input but worse than clean teacher forcing at 640 examples). Consistent with the exactness identity: exposure bias cannot be the reason for exact failure.
* K: the lookup curriculum does not move the letter readout (0.2496 against 0.2453 control, null 0.2492). The lookup is exposure bound, not curriculum bound, in this budget.
* R: rehearsal cuts retention CE from 3.57 to 0.50, but the label shuffled null reaches 0.53, so the gain is format maintenance rather than knowledge; it costs 0.051 content accuracy (guard fails).

## 4. What this means for the original question

1. Reasoning token accuracy of 0.76 is largely format. The binding failures are copy and derive tokens (66 and 23 percent of first errors) and the letter lookup (chance until about 30000 examples).
2. No tested mechanism improves content accuracy without paying elsewhere at a 640 example budget. The only positive signal is loss targeting (W), which shows the content tokens are under weighted in uniform cross entropy, but a 0.2 weight on the template removes too much format accuracy.
3. Independent generation at the native budget is bounded by exposure: the stand-in control reaches content accuracy 0.78 only at 10240 examples (0.897 at 48000), 16 times the native budget, and even then exact is 0.052 (0.221 at 48000) because the letter lookup is still at chance. The compounding model counts the letter as one more content token; here it is the single capability that has not emerged.

## 5. Proposed next pre-registered round (not run; no authorization needed because free CPU, but it would be a new pre-registration)

* W at a milder template weight (0.5) with its shuffled null, because W moves content accuracy up and the guard failure is a magnitude problem. Hypothesis: a content gain of at least 0.03 with template loss under 0.03.
* A copy targeted mechanism (extra weight on number_copy tokens only, null on shuffled positions), because copied numbers are 66 percent of first errors.
* Long horizon K and W (3 seeds) to test whether the letter lookup emerges earlier than 32000 examples.
* A native confirmation would need a new notebook with per position outputs (schema V2 reports can return class level metrics but not per token traces), a fresh review digest and CI, lane C enrollment and a fresh owner authorization naming the exact request. Nothing of that is prepared or submitted.

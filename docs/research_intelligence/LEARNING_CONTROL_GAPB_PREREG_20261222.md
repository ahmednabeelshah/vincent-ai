# Learning control gap study round B: pre-registration (fixed before any result seed runs)

Date: 2026-12-22. Branch: research/native-learning-control-20261221. Compute: free GitHub Actions CPU only. Testbed: the stand-in (3 layer core, 9 frozen random int8 banks, 915,209 trainable fp32 parameters). No native training, no Databricks submission, no checkpoint is touched, and nothing here claims a gain for the 617M model.

## Why round B

Round A (gapA) showed that the teacher forced versus generation gap is the difference between token accuracy and accuracy of every token, and that the control already matches the native regime. Four mechanisms failed under pre-registered rules: template weight 0.2 (content +0.050 but template accuracy fell 0.116, guard failed), scheduled sampling, lookup curriculum at native budget, and full batch rehearsal (the shuffled null matched it). Round B does not repeat any of them. It asks the next questions from the owner request.

1. Does a MILDER format weight (template 0.5) keep the content gain and the format guard? (W5 vs W5shuf)
2. Does weighting the number COPY tokens, the number DERIVED tokens, or the ANSWER letter token by themselves raise whole number accuracy or letter accuracy given gold, with format intact? (C, D, A and nulls)
3. Does a LIGHTER rehearsal dose (1 or 4 extra examples per step) preserve knowledge across a continual phase better than its matched null, which rehearses the same programs with responses taken from other examples? (R1, R4, protocol continual160)
4. Do the long horizon runs (48000 examples) change under W5 or the lookup curriculum K, and does letter lookup emerge earlier? (long)
5. Do the existing frozen banks contribute useful computation or only parameters and activation scale? (nobank, bankperm, bankre, plus post hoc ablation of the trained control)

## Separation of format accuracy from reasoning accuracy

Every record reports, teacher forced: template accuracy and format_exact (every template token right), whole number accuracy for copied numbers and for derived numbers (a number counts only if every digit is right), content_acc (token accuracy on non template tokens), content_exact (every number and the letter right, template ignored), letter_acc_given_gold, full_exact (equals exact_tf). A mechanism may not claim reasoning improvement when template accuracy fell by more than 0.03 or content_exact fell.

## Arms, protocols, budgets

| protocol | arms | seeds | jobs |
|---|---|---|---|
| native160 (bs 4, 160 steps, lr 0.004, 1600 train programs, wide dev 128 programs x 4 rotations) | control, W5, W5shuf, C, Cshuf, D, Dshuf, A, Ashuf, nobank, bankre, bankperm | 0 to 4 | 60 |
| long (bs 32, 1500 steps, lr 0.002, 48000 examples) | control, W5, W5shuf, K, Kshuf, nobank, bankperm (control rerun with the round B code so every comparison has the same metrics) | 0 to 2 | 21 |
| continual160 (phase 1: families A for 160 steps; phase 2: families B for 160 steps, same hyperparameters) | control, R1, R1null, R4, R4null | 0 to 4 | 25 |

Total 106 jobs, 20 in parallel. Weights: W5 template 0.5; C copy tokens 3.0; D derived tokens 3.0; A answer letter 5.0 (all else 1.0). Each null places the identical multiset of per example weights on random response positions of the same example (a private RNG stream, so batch order and data are identical across arms of a seed). Hyperparameters are not retuned: native160 lr 0.004 was calibrated on seed 99 in round A and is reused unchanged. The native160 control is rerun here as a determinism check against gapA (expected difference in content_acc: 0).

Bank arms: nobank removes every peer output, bankperm replaces each peer output by that of the neighbouring example in the batch (same statistics and scale, no information about the own tokens, zero for a batch of one), bankre refills all banks with different random weights of identical shapes. Trainable parameters, data, order and steps are identical.

## Decision rules (implemented in vincent/learning_control/gapb_aggregate.py)

Mechanism (W5, C, D, A at native160; K, W5 at long; R1, R4 at continual160): SUPPORTED iff all hold, paired by seed against control: mean gain on the target metric at least 0.03; gain positive on at least 4 of 5 seeds (all 3 of 3 at long); mean margin over the matched null at least 0.015 and positive on at least 4 of 5 seeds (2 of 3 at long); guards: template accuracy not more than 0.03 below control (0.01 at long), content_exact not more than 0.01 below control, retention CE not more than 0.10 above control (native160). Targets: W5 content_acc, C copy_number_acc, D derived_number_acc, A and K letter_acc_given_gold, R1 and R4 content_acc on the earlier families after phase 2 (for these two arms the only guard is content on the new families not more than 0.03 below control; the template, content_exact and retention guards apply to the other arms).

Banks (stand-in): BANKS_USEFUL iff control beats BOTH nobank and bankperm on content_acc by at least 0.03 on average and on at least 4 of 5 seeds (3 of 3 at long). bankre and the post hoc ablation are descriptive. This says nothing about the real foreign weights of the 617M model; the native question needs the read only native diagnostic (lane C source) and a fresh owner authorization.

Descriptive only: first example count at which letter_acc_given_gold reaches 0.35 in the long runs; per class accuracies; retention CE and retention token accuracy.

## Reporting commitments

All records, passes and failures are reported. No arm is rerun, no seed is dropped, and the rule above is not changed after seeing results. A result under SUPPORTED is evidence on the stand-in only and does not authorize native training.

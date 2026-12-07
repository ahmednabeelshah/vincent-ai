# ws_mathaudit: independent mathematical correctness audit

Code: `tests/test_ws_mathaudit.py` (32 tests). Runner: `experiments/ws_mathaudit.py`. Results: `docs/results/ws_mathaudit.json`.

## What it checks
Each test compares repo code against an independent reference (scipy, explicit formulas, finite differences, `torch.autograd.gradcheck`)
or a mathematical invariant, rather than against the code's own outputs.

| Group | Tests | Coverage |
|---|---|---|
| losses | 7 | SFT padding invariance, KD vs explicit KL, DML detach, DPO formula and summed logprobs with detached reference, GRPO advantages and token normalisation |
| model | 7 | causal mask and alignment, MoE gating and aux loss, batched vs single generation, LoRA init/merge equivalence, NF4 codebook |
| merge | 2 | SLERP properties, TIES hand example, DARE unbiasedness, task arithmetic |
| optim | 7 | LR schedule, gradient accumulation equals full batch, clipping bound, GradScaler overflow skip, early stopping restore, HPO NaN trials never promoted |
| calibration_stats | 7 | router backprop vs finite differences, temperature scaling, beta tail vs scipy, Platt MLE, Wilson vs scipy and exact coverage, paired bootstrap coverage, expert utilisation Gini/entropy |
| data | 2 | MinHash Jaccard unbiasedness, Jeffreys/ridge scoring, estimator parameter counts and LoRA accounting |

## Result
3 repeated runs: 32/32 passed in every run, 0 flaky, 0 failed. Suite takes about 5 s.

## Limits (honest reading)
* Passing means no discrepancy was found for the cases tested, not a proof of correctness. Coverage is chosen by hand.
* Runs are deterministic (seeded), so repeated runs test for flakiness, not statistical variance. No mean +- std applies.
* Statistical-coverage tests use finite simulations; their tolerances are loose enough to avoid false alarms and could miss small biases.
* Does not cover the ws_arch, ws_routing or memory code added later.

## Next steps
Add audits for the arch layers (MoE load balancing, ACT halting) and routing calibration (ECE binning vs a reference implementation).

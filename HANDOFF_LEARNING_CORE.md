# Handoff: Learning Core (2026-12-19)

Branch `research/vincent-learning-core-20261219`, based on `ee2067b9687fd3fc034e4854cb8910a8ad02e650`. Root `HANDOFF.md` is untouched.
Full write-up: `docs/research_intelligence/LEARNING_CORE_RESULTS.md`. Evidence: `docs/research_intelligence/learning_core/`.

## State

* New package `vincent/learning_core/` (verified task generators with independent audit, digit-atomic encoding, zero-init architecture
  variants, trainer, phased retention runner, autonomous cycle with sha256 original-checkpoint guard, report builder) and
  `tests/test_learning_core.py` (16 tests, pass locally in about 2 s on CPU).
* All experiments ran on a from-scratch testbed built from the native classes. **The private 617M checkpoint was not accessed and nothing was validated on it.**
* CI for this branch: not read from the session. No workflow run is claimed.

## Retained (demonstrated on the testbed, paired seeds 0 and 1)

* Digit-atomic encoding plus verified extended scratchpad (`resp = scratch2`): test exact match 0.134 (native BPE, direct) to 0.458.
  It also beat the same model trained 1.9x longer (0.378).
* Replay of earlier verified tasks (30% of each batch): forgetting 0.25 to 0.27 mean per group falls to about 0.
* Everything else tested was rejected and is kept in `ledger.jsonl`: place-value embedding, looped depth (gain is compute), staged curriculum (-8.8 points),
  Fisher anchor on top of replay, failure-mining self-correction (full strength -5.5 points, mild neutral), reversed answers, digit encoding without steps.

## Do not repeat

Residual-adapter runs on a tiny coefficient count. The capacity arithmetic (3.3e-6 trainable fraction, 12,288 coefficient-updates) says they cannot install a discrete algorithm.

## Next, in order

1. Under the coordinator's private Databricks MCP and the exact-commit gates, port the digit-atomic id mapping and `scratch2` response format to the real tokenizer and training data path, add 30% replay of earlier verified tasks, and re-run matched arms (reference, scratch2, scratch2 + replay) against the actual checkpoint with sha-verified originals.
2. Teach digit multiplication tables and division step by step (funding 0.05, margin 0.17, position 0.08, drawdown 0.19 are still weak; 5-digit generalisation is 0.05).
3. Try verified self-generated scratchpads with rejection sampling of correct own solutions (the failure-mining reweighting variant is rejected).
4. Add more seeds; a mean gain under about 3 points on this test size is unproven.

Run the loop: `PYTHONPATH=. python -m vincent.learning_core.autocycle <workdir> --seeds 0,1 --original <checkpoint path>`.

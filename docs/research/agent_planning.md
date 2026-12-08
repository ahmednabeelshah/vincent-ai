# Coding-agent planner, verified experience and independent verification

**Status: scaffolding measured with a SIMULATED policy. No model was run. No number here says anything about a model's capability.**

Code:

- `vincent/agents/planner.py`: the planner.
- `vincent/agents/experience.py`: the experience store.
- `vincent/agents/simulated_policy.py`: the simulated policy.
- `vincent/agents/independent_verify.py`: the independent verifier.
- `vincent/improve/regression.py`: the regression gate.
- `vincent/improve/experience_loop.py`: the learning loop.
- `experiments/agent_planning.py`: the experiment.

Results are in `docs/results/agent_planning.json`.

## What exists

1. **Planner.** It is rule-based. It drives the existing editors (`repository`, `repository_batch`, `workspace`) as registry tools. A run reads context, retrieves experience, then edits and verifies. A failed verification revises the plan, using only the editors' non-leaking failure signature. A `skipped` sandbox result fails closed.
   - `MeteredProvider` enforces the call and token budgets. It reserves the prompt plus the completion allocation before each call and clips replies that exceed their allocation, so the token budget is a hard cap.
2. **Experience store.** It admits a fix only when three conditions hold:
   - the editor's sandbox check passed;
   - a fresh re-run of the real editor against the **trusted** suite task passes (id, fingerprint, text and editor kind must match the suite);
   - optionally, the independent verifier also passes.

   It also refuses entries that contain hidden probe text, hidden expected values or contract cases, and fixes that embed distinctive hidden-case literals (lookup tables). `load()` re-verifies every entry: the sha256 is an integrity check, not a proof of authenticity. With no re-verifier, admission and loading both fail closed.
3. **Retrieval into prompts.** The editors accept `experience=` and render a fixed view (`fingerprint`, `task`, `failure`, `fix`) in a `verified_experience` prompt field.
   - The field is capped at `debugging.MAX_EXPERIENCE_CHARS` (8000). Whole entries are kept or dropped, never truncated.
   - Under `context_window`, the workspace editor drops these entries before it fails.
4. **Training export.** `export_training_rows` writes verified-only SFT/RFT rows with provenance.
   - Each row is checked with `train_guard`'s 8-gram decontamination against `data/coding_adversarial`, `data/reasoning_bench` (new `reasoning=True`) and the public fixtures.
   - A row is `train_eligible` only if it is clean and is not an evaluation task. Every row collected from the adversarial suite is therefore ineligible, which is the correct outcome.
5. **Candidate evaluation** (`experience_loop.evaluate_candidate`):
   - It runs the frozen regression set itself: every reference must pass, every known cheat must fail, and every earlier verified success must still pass.
   - It applies the seed-level cross-seed gate (`crossseed.seed_level_gate`).
   - It refuses candidates whose experience contains evaluation tasks (contamination).
6. **Promotion** (`promote_experience`). It works only through `promotion.verify_evidence`, then `verify_approval` (a token minted by a human), then the single-use ledger `consume`.
   - The evidence holds the per-seed scores, regression and leak proofs, and a fresh verifier pass rate.
   - Evidence for a store that overlaps the evaluation tasks fails the holdout-leak proof.
   - Nothing promotes automatically.
7. **Independent verifier.** It generates new inputs from the contract's case inputs, seeded by task id and seed only, never by the candidate. Generated inputs that equal a contract case are dropped.
   - Mutations keep type, shape and Unicode category: digit to digit, whitespace variants, substring shuffles (bracket structure), resized lists, re-timed operation sequences.
   - Expected values come from the operator **reference**, run in the same sandbox. Inputs on which the reference raises are out of domain and dropped.
   - The candidate is checked host-side through `check_source`.
   - Not implemented: brute-force oracles and metamorphic relations (these suites provide neither). Workspace tasks are `unsupported`.

## Audit findings (WIP from window 3), each reproduced by a test before the fix

Tests: `tests/test_agent_learning_audit.py`. The exploits were confirmed on the old code with a script.

| Defect | Effect before the fix |
|---|---|
| `load()` trusted a self-computed sha256 | A cheat with a recomputed hash was admitted into the store |
| Caller-supplied `fingerprint` and task text were stored | A fix for task A could be filed and retrieved under task B |
| Hidden-data screen matched only whole blobs ≥16 chars | A correct fix plus a lookup table of hidden inputs/outputs was admitted and would leak hidden cases into later prompts |
| `accept_improvement` trusted any dict | `{"pass": True}` passed the regression gate |
| The regression-set hash is recomputable | A set with every cheat removed and a recomputed hash ran and "passed" |
| No contamination check | The "retrieval" candidate, which memorised the evaluation tasks, was **accepted** in the old results |
| Tokens were counted after the call | A 500-token budget spent 10,001 tokens |
| Export used fingerprint overlap only | Benchmark text could be exported as train-eligible |

## Results (SIMULATED)

All numbers come from `SimulatedCoder`. It replays the task's reference fix or one of its known cheats, at an error rate set by the experimenter. It re-emits its previous reply with probability `sticky`, and adopts a same-task fix from the prompt with probability `adopt=0.9`, which is also set by the experimenter. The real sandboxed editors decide pass or fail.

- **Planner vs. no planner** (mean pass rate over 10 seeds × 7 tasks):
  - At error rate 0.3: baseline 0.77, naive restart 0.90, planner 0.90. Tokens: 436, 589 and 745.
  - At error rate 0.6: baseline 0.47, naive restart 0.69, planner 0.74. Tokens: 559, 912 and 1261.

  Almost all of the planner's gain is "retry with a fresh editor run", and it costs more tokens. Resampling changed nothing. The policy ignores planner notes by construction, so this neither shows nor rules out that notes help a real model.
- **Store collection.** The collection runs produced 35 passing runs. 39 entries were admitted. All 7 forged "passed" results carrying cheats were refused, and the tampered entry was dropped on load. 0 of the 39 exported rows are train-eligible: every one is a benchmark task.
- **Retrieval on the same tasks.** This is memorisation of the evaluation tasks, and its gain is the assumed `adopt` probability. It is now **refused** by the contamination gate.
- **Leave-one-out retrieval.** Zero effect, by construction: the simulated policy only adopts fixes for its own task, so it cannot show transfer. The arm only shows that retrieval costs nothing.
- **Broken candidate.** A candidate with fabricated perfect scores but a broken pipeline is rejected by the regression set.

See `experience.arm_notes` in the JSON for these labels.

## Independent verifier validation (fixtures, not a model result)

| Suite | References | Known cheats | Lookup table of all contract cases (passes the full contract) |
|---|---|---|---|
| `coding_adversarial/v1` (6 contract tasks; workspace unsupported) | all pass | all 11 fail | all 5 single-file ones fail |
| `reasoning_bench/v1` coding (8) | all pass | all fail except `count_inversions:quadratic` | all fail where checkable (`count_inversions` lookup exceeds the 64 KB source limit, so it is `skipped`) |

`count_inversions:quadratic` is a correct but slow solution. The suite catches it with timeouts on large inputs, and differential testing on small inputs cannot. See `independent_verifier` in the JSON for the per-candidate rows.

Detection depends on the generated distribution: before re-ordering and arity-preserving mutations were added, several cheats slipped through. A wrong candidate that agrees with the reference on every generated input passes.

## Limitations

- No real model was run. A served-model baseline needs owner authorisation.
- Hidden-literal screening is heuristic: strings of at least 3 characters and numbers of at least 4 digits that do not appear in the visible text.
- The independent check depends on a trusted reference implementation.
- Regression replay uses scripted replies, so it tests the pipeline and its configuration, not the store's effect on a model.

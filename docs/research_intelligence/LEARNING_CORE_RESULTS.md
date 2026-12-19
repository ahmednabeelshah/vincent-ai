# Learning Core: diagnosis and verified interventions

Branch: `research/vincent-learning-core-20261219`, from commit `ee2067b9687fd3fc034e4854cb8910a8ad02e650`.
Status: exploratory research. Owner policy `OWNER_FREE_EXPLORATORY_POLICY.md` applies: zero incremental cost, internal
programmatic validation only, no independent verifier, no external AI during operation, no sealed answers, original checkpoints untouched.

## 1. Scope, and what this is not

The brief asked to resolve why 18 residual-adapter updates on the 617M model cut dev loss by 2.85% while exact answers stayed at 0/4.

**The private 617M checkpoint was not reachable from this session** (it is only reachable through the authorized coordinator's
private Databricks MCP). Nothing here was run on it, and no claim is made about it. What was done instead:

* The learning problem was isolated on a **from-scratch testbed built from the real native classes** (`VincentNativeLM`,
  `HeterogeneousPeerMoELayer`, `VincentLatentAttention`): 3 layers, d_model 128, 4 heads, 9 heterogeneous peers per model with
  frozen random int8 weights standing in for bridge-reached foreign weights. Trainable fp32: 915,209. Frozen int8: 688,896.
  This is the same shared core that the 617M model trains through its bridges, at the same width, but it is not the 617M model.
* Every result is a small-scale CPU result with 2 seeds, on synthetic verified tasks. Treat the numbers as evidence about
  mechanisms, to be re-tested on the real checkpoint under the exact-commit review gates, not as a measured gain on it.
* Total compute: roughly ten CPU-hours on 4 vCPU, no GPU, no paid service, no AWS, no frontend change.

## 2. Diagnosis (measured, not assumed)

| weakness | measurement | consequence |
|---|---|---|
| Intervention capacity | the earlier rank-8 arm trained 2,048 coefficients of 617,426,443 (3.3e-6) for 6 updates, 12,288 coefficient-updates in total | enough to nudge the length and format distribution (CE fell 2.85%), not enough to install a discrete algorithm; repeating residual-adapter runs cannot fix this |
| Digit tokenization | the native byte-level BPE (512 merges) puts a multi-digit token inside every number of 2+ digits; the ones digit sits inside a multi-digit token for 47.9% of 3-digit, 68.3% of 4-digit, 63.1% of 5-digit, 64.2% of 6-digit numbers; 3 to 14 distinct chunkings per length; 51.4% of random 4-digit pairs chunk differently, so place value is not aligned across operands | addition and subtraction cannot be learned as a column procedure when the columns are not token-aligned. Data: `tokenization_diagnostic.json` |
| Answer format | with a direct answer the model must resolve the whole carry chain in one token step; teacher-forced token accuracy is 0.78 while exact match is 0.13 | CE and token accuracy look healthy while exact answers stay near zero. This is the same signature as the earlier run (CE down, 0/4 exact) |
| Forgetting | naive sequential training on three task groups drops the first group from 0.38 to 0.01 | any continual-training loop without retention destroys earlier skills |
| Evaluation signal | exact match is sparse; CE is dense but misleading | every arm reports exact match, response-token accuracy and response CE together |

## 3. What was built (`vincent/learning_core/`)

* `tasks.py`: 14 families (8 general: add, sub, mul, max2, median3, mod, digit_sum, seq_next; 6 trading: pnl, funding, margin,
  drawdown, scanner, position), levels 1 to 4 plus a level-5 length probe, 3 paraphrase templates each. Train/dev/test are split
  by hash of semantic identity so they are disjoint. Every task is checked by `audit_dataset`: the operands are re-read from the
  prompt text through the template, the answer is re-derived by an independent implementation, and every scratchpad step is
  re-checked (column arithmetic, partial products, long-division step consistency, running sums). 3,000 tasks, 7,511 steps
  audited with zero failures; the audit also rejects a deliberately corrupted division step (unit test).
* `encoding.py`: checkpoint-compatible digit-atomic encoding (each digit is one existing token id; no vocabulary change).
* `arch.py`: the testbed builder plus two zero-initialised mechanisms (place-value embedding, weight-tied looped depth). Zero
  initialisation is verified bitwise: the logits equal the base model's before training.
* `train.py`, `run_arm.py`, `launch.py`, `phases.py`: exact-match evaluation by greedy decoding checked by the programmatic verifier, dense
  metrics, curriculum samplers, sequential family phases with replay and a Fisher-weighted anchor, and failure-mining self-correction.
* `cycle.py`, `autocycle.py`, `report.py`: the autonomous loop (section 6).

## 4. Experiments

All arms: same testbed, same seeds (0 and 1), same task sets within a comparison, 3000 updates, batch 32, lr 2e-3 unless stated.
Test set: 600 held-out tasks (standard error about 2 points). OOD: 5-digit length probe. Raw specs are in `learning_core/specs/`.

| arm | seeds | dev EM | test EM (mean) | test EM per seed | OOD 5-digit EM | resp token acc | resp CE |
|---|---|---|---|---|---|---|---|
| e1_bpe_direct | 2 | 0.126 | 0.134 | 0.115, 0.153 | 0.037 | 0.784 | 1.258 |
| e1_digit_direct | 2 | 0.189 | 0.160 | 0.173, 0.147 | 0.025 | 0.760 | 0.704 |
| e1_digit_reversed | 2 | 0.144 | 0.143 | 0.125, 0.160 | 0.021 | 0.748 | 0.727 |
| e1_digit_scratch | 2 | 0.326 | 0.314 | 0.285, 0.343 | 0.046 | 0.866 | 0.392 |
| e2_pv | 2 | 0.345 | 0.310 | 0.288, 0.332 | 0.029 | 0.869 | 0.380 |
| e2_loop2 | 2 | 0.374 | 0.343 | 0.305, 0.380 | 0.038 | 0.876 | 0.384 |
| e2_pv_loop2 | 2 | 0.375 | 0.334 | 0.302, 0.367 | 0.058 | 0.879 | 0.388 |
| e2_staged | 2 | 0.220 | 0.226 | 0.193, 0.258 | 0.037 | 0.837 | 0.581 |
| e6_base_matched | 2 | 0.391 | 0.378 | 0.343, 0.413 | 0.033 | 0.881 | 0.451 |
| e8_scratch2 | 2 | 0.500 | 0.458 | 0.442, 0.475 | 0.050 | 0.949 | 0.151 |

Per-family exact match on the test split (mean of 2 seeds):

| family | native BPE direct | digit + scratch | digit + extended scratch (scratch2) |
|---|---|---|---|
| add | 0.09 | 0.61 | 0.90 |
| digit_sum | 0.08 | 0.28 | 0.82 |
| drawdown | 0.06 | 0.23 | 0.19 |
| funding | 0.00 | 0.01 | 0.05 |
| margin | 0.02 | 0.08 | 0.17 |
| max2 | 0.27 | 0.87 | 0.67 |
| median3 | 0.26 | 0.60 | 0.40 |
| mod | 0.26 | 0.31 | 0.53 |
| mul | 0.06 | 0.08 | 0.11 |
| pnl | 0.02 | 0.00 | 0.82 |
| position | 0.01 | 0.01 | 0.08 |
| scanner | 0.73 | 0.72 | 0.73 |
| seq_next | 0.00 | 0.01 | 0.02 |
| sub | 0.00 | 0.59 | 0.95 |

Reading the table:

* **Verified scratchpad is the dominant effect.** Digit tokens plus verified column steps took exact match from 0.134 (native BPE, direct) to 0.314,
  and extending verified steps to long division, running sums, net profit and funding took it to 0.458, with response-token accuracy 0.949.
  The extension was also compared against the same model trained 1.9x longer (0.378), and still won.
* **Digit-atomic encoding alone is not a robust win** (seed 0 +5.8 points, seed 1 -0.7). Its value here is as the precondition for a
  step format that aligns columns. A BPE plus scratchpad arm was not run, so the two effects are not separated.
* Net profit (a subtraction) went from 0.02 to 0.82. The trading families that need multi-digit multiplication or division
  (funding 0.05, margin 0.17, position 0.08, drawdown 0.19) are still weak; the steps are correct but the model has not learned to execute them at 4 digits.
* 5-digit length generalisation stays at 0.05, so the procedure is not yet length-general.

## 5. Decisions (paired by seed)

Acceptance rule (`cycle.decide`): every paired seed must improve, the mean gain must be at least 0.02, and retention must not drop by more than 0.02.
A gain must also survive a compute-matched control where compute differs.

| hypothesis | decision | mean delta | paired deltas | reasons |
|---|---|---|---|---|
| digit_atomic_encoding_vs_bpe | rejected | +0.026 | +0.058, -0.007 | not every paired seed improved |
| reversed_answer_vs_direct | rejected | -0.018 | -0.048, +0.013 | not every paired seed improved; mean gain -0.0175 below minimum 0.02 |
| verified_scratchpad_vs_direct | accepted | +0.154 | +0.112, +0.197 | - |
| digit_scratch_vs_native_bpe_direct | accepted | +0.180 | +0.170, +0.190 | - |
| place_value_embedding | rejected | -0.004 | +0.003, -0.012 | not every paired seed improved; mean gain -0.0042 below minimum 0.02 |
| looped_depth_2 | rejected | +0.028 | +0.020, +0.037 | does not survive the compute-matched control (mean delta -0.0358) |
| place_value_plus_loop2 | rejected | +0.020 | +0.017, +0.023 | does not survive the compute-matched control (mean delta -0.0442) |
| staged_curriculum | rejected | -0.088 | -0.092, -0.085 | not every paired seed improved; mean gain -0.0883 below minimum 0.02 |
| extended_verified_scratchpad_all_arithmetic_families | accepted | +0.144 | +0.157, +0.132 | - |
| looped_depth_2_vs_compute_matched_base | rejected | -0.036 | -0.038, -0.033 | not every paired seed improved; mean gain -0.0358 below minimum 0.02 |
| training_budget_5700_vs_3000_steps | accepted | +0.064 | +0.058, +0.070 | - |
| retention_replay_vs_naive | accepted | +0.226 | +0.220, +0.232 | - |
| retention_replay_anchor_vs_naive | accepted | +0.176 | +0.163, +0.188 | - |
| fisher_anchor_on_top_of_replay | rejected | -0.051 | -0.057, -0.044 | not every paired seed improved; mean gain -0.0506 below minimum 0.02; retention dropped 0.0600 beyond tolerance 0.02 |
| failure_mining_self_correction_vs_plain | rejected | -0.055 | -0.070, -0.040 | not every paired seed improved; mean gain -0.0550 below minimum 0.02 |
| failure_mining_mild_vs_plain | rejected | +0.000 | -0.007, +0.007 | not every paired seed improved; mean gain 0.0000 below minimum 0.02 |

Ledger with full evidence: `ledger.jsonl`. Rejected hypotheses are kept as evidence and their configs are never re-proposed against the same incumbent.

Retention (three sequential groups A: add/sub/mul/digit_sum, B: max2/median3/mod/seq_next, C: the six trading families; 800 updates each):

| arm | seed | EM on A after phase 1 | EM on A after phase 3 | EM on B after phase 2 | EM on B after phase 3 | EM on C after phase 3 | mean forgetting |
|---|---|---|---|---|---|---|---|
| e4_naive | 0 | 0.380 | 0.010 | 0.443 | 0.077 | 0.163 | +0.246 |
| e4_naive | 1 | 0.460 | 0.010 | 0.463 | 0.107 | 0.173 | +0.269 |
| e4_replay | 0 | 0.380 | 0.420 | 0.333 | 0.327 | 0.163 | -0.011 |
| e4_replay | 1 | 0.460 | 0.423 | 0.423 | 0.390 | 0.173 | +0.023 |
| e4_replay_anchor | 0 | 0.380 | 0.377 | 0.210 | 0.230 | 0.133 | -0.006 |
| e4_replay_anchor | 1 | 0.460 | 0.443 | 0.287 | 0.270 | 0.140 | +0.011 |

Replay (30% of each batch drawn from earlier groups) removes forgetting; the newest group C is unchanged (0.16 to 0.17) and group B is learned slightly less well (0.33 and 0.42 when learned, against 0.44 and 0.46 without replay). The Fisher anchor protects equally well but costs plasticity
(group B 0.23 to 0.27 against 0.33 to 0.39), so it is rejected on top of replay.

Self-correction by failure mining (re-mine the model's own failures with the programmatic verifier every 250 updates, oversample failing cells and items) was
harmful at full strength (-5.5 points) and neutral when milder (+0.0). It is rejected at this scale. Looped depth and the place-value embedding
looked helpful at equal updates (+2.8 and -0.4) but the looped model costs 1.9x the compute, and the compute-matched control beat it by 3.6 points.

## 6. The autonomous cycle

`python -m vincent.learning_core.autocycle <workdir> --seeds 0,1 --original <checkpoint>`

1. Diagnose the incumbent's run (weak families, level profile, exactness gap, length generalisation).
2. Propose from a hypothesis registry, dropping anything already accepted or already rejected against the same config.
3. Train matched arms for every seed through the bounded-parallel launcher (one CPU thread each).
4. Decide with the paired-seed rule, with an optional compute-matched control.
5. Append to `ledger.jsonl` (accepts and rejects). Promote an accepted candidate into `INCUMBENT.json` and `candidates/`, then hill-climb: later hypotheses compete against the new incumbent.
6. Original checkpoints are registered by sha256; the guard refuses to write to them and re-verifies them before and after every hypothesis.

It resumes (finished arms are skipped), calls no external model, and all verification is the programmatic checker. A plumbing smoke test ran end to end
(0 gain was correctly rejected). The retained configuration is in `INCUMBENT.json`: digit encoding, verified extended scratchpad, replay 0.3.

## 7. Limitations

* **Not run on the 617M checkpoint.** Transfer of any gain is untested. The encoding and response-format changes need the real tokenizer path and a data-format migration, and must go through the exact-commit CI and the coordinator's private Databricks MCP.
* 2 seeds and a 600-task test set: a seed-level standard error is about 2 points, and a mean gain under about 3 points should be read as unproven. The decisions above that matter (scratchpad, retention, rejections of staged curriculum and self-correction) are larger than that.
* Synthetic tasks only. The trading families are simplified paper-trade arithmetic, not market data, and no trading performance is claimed.
* Multi-digit multiplication, division and 5-digit length generalisation remain unsolved in this testbed.
* The testbed trains from scratch with random frozen peers; it does not reproduce the pretrained 617M behaviour or its bridges.
* Self-correction was tested in one form (failure-mining reweighting) at one scale. Other forms (verified self-generated scratchpads, rejection sampling of correct own solutions) are untested.
* CI results for this branch could not be read from the session; no workflow run is claimed.

## 8. Reproduce

```bash
PYTHONPATH=. python -m vincent.learning_core.launch docs/research_intelligence/learning_core/specs/e1_spec.json runs/e1
PYTHONPATH=. python -m vincent.learning_core.report runs out
PYTHONPATH=. python -m pytest tests/test_learning_core.py -q
```

# Unified loop: results

Evidence class for everything below: **stand-in** (a small from-scratch model on verified synthetic arithmetic and trading
tasks, CPU, no private weights). `actual_model` is false and no run id exists. Nothing here is evidence about the
617M model. Machine-readable copies: `unified/stage2_results.json`, `unified/receipts.jsonl`.

## 1. What was and was not run

| Item | Status |
|---|---|
| Offline contract tests of the unified loop (29) plus adaptive repair (13) | 42 pass locally on a clean extract of the pushed branch (stdlib, Python 3.13). The workflow `vincent-unified-intelligence.yml` is pushed, but its run result could not be read from this session (Actions pages and the API are refused), so no CI result is claimed |
| Stand-in stage-2 experiment, 4 seeds, 600 test tasks per seed | Done, below |
| Actual 617M before/after, hidden tests, retention, correction reliability on the real model | **Not done.** No Databricks or Vincent broker tool exists in this session, so the private checkpoint cannot be reached |
| Merge to `main`, production release | **Not done.** See `UNIFIED_ARCHITECTURE.md`, "Release status" |

## 2. Finding: final-answer verification overstates correctness

On the shared bases (per seed 600 tasks, greedy):

| Seed | Final-answer EM | Process-strict EM | Gap | Verified pass@4 |
|---|---|---|---|---|
| 0 | 0.402 | 0.383 | 1.8 | 0.450 |
| 1 | 0.418 | 0.397 | 2.2 | 0.475 |
| 2 | 0.360 | 0.337 | 2.3 | 0.400 |
| 3 | 0.418 | 0.398 | 2.0 | 0.483 |

About 2 points of "correct" answers have an unfaithful scratchpad (right number, wrong working). Training on those
teaches the wrong process, so the training gate is the strict check, not the learning-core final-answer `verify`.

## 3. Safer alternatives to failure mining (matched compute)

All arms start from the same per-seed base and train 600 more steps at lr 1e-3 with the same batch size on fresh
tasks. `control` draws uniformly. `fail_cell_fresh` and `frontier` draw half of each batch from (family, level)
cells weighted by failure share or by frontier share (tasks the model solves sometimes but not always). No failed item
is replayed. Rule: positive on every seed and mean gain at least 2 points. One seed has a standard error of about 2 points.

Process-strict EM, difference to `control` (points):

| Arm | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Mean | Verdict |
|---|---|---|---|---|---|---|
| fail_cell_fresh (seeds 0, 1 only) | -0.3 | +4.7 | n/a | n/a | +2.2 | rejected (seed 0 negative) |
| frontier | +0.5 | +5.2 | **-1.3** | +1.5 | +1.5 | **rejected on replication** |

Frontier on verified pass@4: -1.0, +2.5, -1.0, +1.5, mean +0.5, also rejected. Its cells repeat 4.8x to 7.1x, which is
the same repetition the earlier failure-mining result penalised.

Control alone, over the base: +8.7, +7.2, +11.5, +9.8 points. Most of any "improvement" is simply more training; a
matched control is what exposes that. After seeds 0 and 1 alone, frontier looked like a pass (mean +2.8). Seeds 2 and 3
reversed that, which is the reason the replication was run before retaining it.

## 4. Correction at inference time: backtrack versus restart

Same extra budget (3 samples per greedy failure, T=0.8, strict process acceptance). Backtrack keeps the verified prefix
and resamples from the first unverified step; restart resamples the whole response.

| Seed | Greedy failures | Restart recovered | Backtrack recovered | Difference |
|---|---|---|---|---|
| 0 | 370 | 38 | 49 | +11 |
| 1 | 362 | 44 | 46 | +2 |
| 2 | 398 | 43 | 33 | -10 |
| 3 | 361 | 40 | 44 | +4 |

Mean +1.75 recoveries, one seed strongly negative. Not shown to be better; rejected as a default.

## 5. Separating agentic from neural gains

* Neural (weights change): digit-atomic encoding plus verified extended scratchpad took stand-in exact match from
  0.134 to 0.458 and beat a 1.9x-compute control (0.378) (learning-core branch, a379b2e). Continued training adds
  7 to 11 points.
* Agentic (weights fixed, verifier-assisted): verify-and-resample raises greedy process EM 0.383 to 0.450 on seed 0
  (and similarly on seeds 1 to 3) at 4 samples. This is a compute-at-inference gain gated on an exact verifier, and
  must be reported separately from greedy accuracy.
* Code repair (system C scripted fixture, mechanics only): adaptive feedback accepted 136 of 150, open loop 106,
  one-shot 55. No real model was used, so this is a test of the loop's accounting, not a capability result.

## 6. Rejected and kept in the ledger

Staged curriculum (-8.8), Fisher anchor on replay (-5.1), failure-mining with repeated items (-5.5; mild variant 0.0),
looped depth (fails compute control), digit-only and reversed answers and place-value embedding (no gain),
`fail_cell_fresh`, `frontier`, `backtrack`. See `unified/receipts.jsonl`.

## 7. Limits

* 600 test tasks per seed and 4 seeds: differences under about 2 points are noise.
* The stand-in is not the 617M architecture. Gradient interference, LM-head locking, representation misalignment and
  routing could not be investigated without the native weights.
* Reproduce: `python3 -m vincent.unified.aggregate_stage2 <dir of arm_*.json>` after running `vincent.unified.stage2`
  (needs torch and the lab-line native source).

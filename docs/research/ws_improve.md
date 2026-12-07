# ws_improve — compounding improvement engine, autonomous experimentation, results DB

Scope: mechanics of a self-improvement loop and of an autonomous experiment runner, validated on CPU with tiny
(0.29M-param) byte-level arithmetic LMs. **Nothing here is evidence about large-model capability**; it shows the
machinery makes correct, statistically guarded decisions on real weight updates.

## Code

| File | Role |
|---|---|
| `vincent/improve/skills.py` | 7-skill arithmetic taxonomy (op × operand size × carry/borrow/sign), exact generators, hash-partitioned splits, dual independent verifier, error-type + feature-sliced error analysis |
| `vincent/improve/stats.py` | vectorised paired bootstrap, unpaired bootstrap, Welch t, Hedges' g, Holm, Benjamini–Hochberg, Wilson |
| `vincent/improve/engine.py` | `CompoundingEngine` (diagnose → generate → verify → retrain → gate → promote), `ReplayBuffer` (reservoir), EWC (`fisher_diag`, `ewc_penalty`), LoRA-specialist mode (`merge_and_unwrap`), sabotage candidates |
| `vincent/improve/autoexp.py` | `Hypothesis`, search spaces + `grid`/`random_configs`/`sobol_configs`, `BoundedExecutor` (fork + RLIMIT_CPU + wall timeout + global budget), `AutoExperimenter` (decide, Holm, reproduce, recommend) |
| `vincent/improve/trials.py` | trial functions `sft_add`, `lora_sub` (cached base model) |
| `vincent/improve/resultsdb.py` | SQLite results DB + `docs/results/*.json` importer + CLI |
| `experiments/ws_improve.py` | Part A + Part B, writes `docs/results/ws_improve.json` and rows into `runs/results.db` |
| `tests/test_ws_improve.py` | 19 fast deterministic tests |

## Part A — architecture

```
            ┌────────── champion θ_k ───────────┐
 dev split ─► diagnose: per-skill acc + Wilson CI, error types (dropped_carry, borrow_error, sign_error, …),
            │           error rate by feature (carries, operand length, negative result, …)
            ▼
 target = argmin_acc{ unmastered skills with attempts left }      (baseline: "uniform" over all skills)
            ▼
 generate 2000 examples of target (train split) ─► verify: tasks.correct ∧ verifiers.math_equal(AST recompute)
            ▼
 candidate = champion fine-tuned on (1-ρ)·targeted + ρ·replay   [+ λ/2 Σ F_i(θ_i-θ*_i)² if EWC]
            ▼
 gate split (same items for champion & candidate) ─► paired bootstrap per skill
            ▼
 promote iff  target: CI_lo > 0 ∧ Δ ≥ 0.05
              every mastered skill: Δ ≥ −0.05 (non-inferiority margin)
              every other skill: not (CI_hi < 0 ∧ Δ < −0.05)
 else reject (champion unchanged, skill attempt counter += 1)
```

**Held-out guarantee.** Splits are a function of the prompt: `sha1(prompt) mod 10` → gate {0,1}, final {2,3},
dev {4}, train {5–9}. No prompt can be in two splits regardless of seeds. The *final* split is never used by any
decision, so final numbers are unbiased by the gate's selection. (1-digit skills were removed after a first run showed
the model memorising the 60 train facts and scoring ~35% on the 20 held-out facts: a held-out arithmetic *fact*
cannot be inferred, so it measures memorisation.)

**Verification.** Labels come from Python ints; an example is kept only if two separately implemented checkers
(string-scanning `tasks.correct`, and AST parse → `verifiers.math_equal`) agree. Unit test: 100% of systematically
corrupted labels are rejected.

**Anti-forgetting.** Replay buffer = per-skill reservoir sample (algorithm R) of everything the champion was
trained on (base data + promoted targets), mixed at ρ = 0.5. EWC is implemented (empirical diagonal Fisher on replay
minibatches, normalised to mean 1 so λ is scale-free) and unit-tested, but the reported runs use λ = 0: in a single
prototype run λ = 1 did not reduce forgetting (it lowered target gain and the drop on the protected skill was larger),
and there was no compute budget to tune λ honestly over seeds.

**Sabotage candidates** (seed 0): `sabotage_corrupted_labels` (verification bypassed, every label = gold+1; a
systematic error — symmetric ±1/±10 noise was found to be *denoised* by per-digit argmax and actually helped, so it
is not a valid sabotage) at every cycle, and `sabotage_no_replay_high_lr` (no replay, lr×5) at cycle 1.

**Compute-matched baseline.** Identical loop (same steps per cycle, examples, replay, gate) but data drawn uniformly
over all 7 skills; its gate target is macro accuracy over all skills.

## Part B — architecture and statistics

* `Hypothesis(claim, metric, direction, min_effect, control, treatment, trial, seeds, repro_seeds)`.
* Each arm × seed is run by `BoundedExecutor` in a forked child: `RLIMIT_CPU` (kernel-enforced CPU seconds),
  wall timeout (child killed), single-thread torch, global wall budget (later trials → `skipped_budget`).
* Per hypothesis: Welch one-sided t (claimed direction and opposite), bootstrap CI of the mean difference, Hedges' g.
* Family correction: Holm step-down over the 3 hypotheses (FWER ≤ 0.05 under any dependence).
* Decision: **accepted** iff Holm-p < 0.05 and effect ≥ min_effect; **refuted** iff the opposite test is
  significant after Holm; **not_supported** otherwise (separate label when significant but below min_effect).
* Reproduction: each accepted hypothesis is re-run on disjoint seeds (100–102); reproduced iff one-sided p < 0.05
  with the same sign, otherwise the acceptance becomes `accepted_but_irreproducible`.
* Recommendation: scrambled-Sobol sweep (4 configs over log-lr × weight decay, 2 seeds each), ranked by mean, with
  a Welch test of best vs runner-up (reports whether "best" is actually separable).

## Results DB

`ResultsDB(path="runs/results.db")`: `experiments(id, workstream, name, hypothesis, config JSON, git_commit, seed,
metrics JSON, raw JSON, status, source, content_hash, created_at, finished_at)` + `metrics(experiment_id, key, value)`.
Helpers: `insert`, `query`, `metric_keys`, `metric_values`, `compare` (Welch + bootstrap + g between two filtered
groups), `leaderboard`, `summary`, `raw`. Importer: `python -m vincent.improve.resultsdb import` ingests every
`docs/results/*.json` (any shape; raw JSON stored, numeric leaves flattened to `a.b[3].c` keys, bools → 0/1,
non-finite dropped, parse errors recorded as `status=parse_error`, re-import replaces rows by source → idempotent).
The experiment script also writes one row per Part-A candidate and Part-B trial.

RESULTS_PLACEHOLDER

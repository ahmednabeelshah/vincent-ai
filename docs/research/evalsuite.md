# Unified evaluation framework (`vincent/evalsuite/`)

Evidence level of everything in this document: **L0 harness validation** (scripted/simulated backends, CPU only).
No model was evaluated; nothing here is evidence of model intelligence or of frontier equivalence.

## What it does

| suite | instances (seeded, regenerated per run) | executed check |
|---|---|---|
| math | corpus generators `math.word/algebra/number_theory` | exact (`check_math_answer`) |
| science | `science.units/physics/stoichiometry` | exact |
| competitive | `code.synthesis` (visible examples, seeded hidden cases) | sandboxed `check_source` |
| repo | `data/repo_tasks/v1` via production `edit_workspace` (model is the provider) | hidden tests + seeded independent probes in sandbox. Fixtures are FIXED (`fresh=false`) |
| longctx | realeval `longctx_items` (needle + log aggregation) | exact final answer |
| planning | `planning.water_jugs/grid_path`, `logic.zebra` | plan simulated + optimal length / unique solution |
| selfcorrect | planted wrong first attempt (buggy code / shifted answer) + executed-check feedback | next reply re-checked |
| factual | computable facts (weekday, day count, n-th prime) + seeded fictitious entities | correct, or abstain (`UNKNOWN`) when unanswerable; reports hallucination / abstention rates |
| calibration | mixed checkable items + `Confidence: p` | ECE (10 bins) and Brier; with `--samples > 1` also sample-agreement confidence |
| instruction | `instruction.multi_constraint` | programmatic constraint checker |
| efficiency | cross-suite | correct per 1k tokens, tokens per item |

* No LLM judge anywhere. Every score is an executed check; oracles are only used by the scripted backend.
* Fresh draws are restricted to the generator templates `data/corpus/v1` reserved for its eval split.
* Wilson and bootstrap 95% intervals per suite and overall.
* Journal = realeval format (`type: result` rows keyed by model/suite/item/sample), resumable, bound to a plan hash;
  `python -m vincent.evalsuite compare` runs `scripts/compare_before_after.py` (paired bootstrap + McNemar + regression gate).
* Manifest (`manifest.json`): suite version, sha256 of every generator/checker source, instance-set hash, seed,
  n, samples, backend id/model/revision/endpoint/decoding parameters, git commit, Python version, canary.
* Backends: `OpenAIBackend` (any OpenAI-compatible endpoint, through the realeval hard budget; refuses to construct
  without `--allow-provider-calls` and requires `--max-requests/--max-tokens/--max-usd`), `ScriptedBackend` (L0).
* Report template (`report.md`) always prints the evidence level and a no-frontier-claim disclaimer.

## Contamination detection

1. 8-gram containment of each instance vs `data/corpus/v1/train.jsonl` (boilerplate shared by >= 2 run instances
   discarded; >= 0.5 flags). Observed on a scripted run (n=6/suite): math 0/6 flagged, longctx/factual 0, but
   **instruction 6/6 and planning 4/6 flagged** even with eval-reserved templates: their instance text is
   low-entropy (constraint sentences, grid rows) shared with train rows. For those suites the n-gram signal is
   uninformative and freshness rests on the seeded answers; treat their flags as template overlap, not leakage.
2. Canary string `VINCENT-EVALSUITE-CANARY do-not-train <guid>` in every journal header/report; `scan_canary` on a
   corpus, `canary_probe` for model completion leaks.
3. Perturbation gap (`python -m vincent.evalsuite perturb`): accuracy on frozen public `data/corpus/v1/eval.jsonl`
   items minus accuracy on regenerated instances (new seed), unpaired bootstrap CI; `suspect` iff CI lower bound > 0.

## Effort router: independent measurement (`vincent/evalsuite/router_eval.py`)

Simulated solver (`engine.mocks.SimSolver`), real `NeuralRouter` (trained on routing train split, calibrated on dev),
real `DifficultyModel` and `IntelligenceEngine`; 200 held-out prompts built from routing TEST texts + seeded arithmetic
(50% hard), 3 solver seeds (600 paired tasks). Result `docs/results/effort_router_eval.json`:

| policy | accuracy [Wilson95] | mean tokens |
|---|---|---|
| none | 0.790 [0.756, 0.821] | 79 |
| low | 0.838 [0.807, 0.866] | 188 |
| medium | 0.905 [0.879, 0.926] | 368 |
| auto (router) | 0.918 [0.894, 0.938] | 421 |
| early_stop | 0.953 [0.933, 0.968] | 514 |
| high | 0.940 [0.918, 0.956] | 794 |

`auto` vs `medium` (the cheaper fixed policy nearest in cost): +0.013, paired CI [-0.017, +0.045] (not significant).
`auto` vs `early_stop`: -0.035 [-0.063, -0.008] at 0.82x tokens. The router chose only medium/high (never none/low),
so it is a noisy medium/high mix. **Not justified.** Change: `IntelligenceEngine` no longer consults the router by
default; `effort="auto"` runs as `early_stop` unless `effort_router=True` or `VINCENT_EFFORT_ROUTER=1` (code kept).
Serving already mapped `auto` to `early_stop` and is unchanged. Caveat: simulated solver; repeat with a real
endpoint before drawing conclusions about real models.

## Commands

```
python -m vincent.evalsuite run --scripted 0.7 --n 8 --out runs/evalsuite/harness          # L0 harness validation
python -m vincent.evalsuite run --models configs/realeval/baseline_models.yaml --model-id ID --revision REV \
    --allow-provider-calls --max-requests N --max-tokens T --max-usd 0 --out runs/evalsuite/ID   # L1
python -m vincent.evalsuite perturb <same backend flags> --new-seed 1 --out runs/evalsuite/perturb
python -m vincent.evalsuite compare A/journal.jsonl B/journal.jsonl --before-model A --after-model B
python -m vincent.evalsuite router-eval --out docs/results/effort_router_eval.json
```

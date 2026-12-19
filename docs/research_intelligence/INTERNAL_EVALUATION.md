# Vincent internal paired evaluation

This branch is independent of Claude's neural architecture/training work. It is a development diagnostic, not protected scientific acceptance. All examples are deterministic, programmatically verified synthetic tasks. No sealed panels or private corpus text are accessed. Use a fresh private seed after a candidate is frozen to reduce test exposure; the publicly fixed reference seed is **development only**. No claim of proven absence of semantic leakage into unknown training corpora.

## What runs

24 tasks by default: six each in arithmetic, logic, instruction following and synthetic trading calculations. Four per skill measure development, two per skill measure retention. Retention means paired behavior preservation on these new probes, not existing historical knowledge. A task is correct only with the exact requested answer and a valid native end/EOS. Also report answer-only hits, stop counts, token-weighted CE, per-skill and per-split paired wins and regressions. Candidate eligibility needs at least one new correct development answer and zero lost previously correct answers. Reduced loss alone is not eligible. Code compares by IDs and checks matching panel, decoding settings and coverage. Tiny sample size is not an intelligence or financial benchmark.

## Claude integration

Use checkpoint frozen before benchmark generation. If candidate is compatible with existing native Unified scoped snapshot, supply private path, trusted SHA256, plan SHA256, ordered rank list, LR, byte cap, matching locked Torch and thread count; no named RNG streams in this entry. Standalone expanded checkpoint requires the existing sharded native format/immutable readback marker and pinned manifest SHA256 (existing 1 GiB loader cap). Any new architecture can invoke `evaluate_model(model,tok,tasks,model_sha256,guard)` on a CPU-compatible native forward/tokenizer interface. It returns an ID-keyed private score; `compare(tasks,baseline,candidate)` pairs scores. Alternatively use `prompt_panel(tasks)` (no answers) and `score_outputs(tasks, outputs, model_sha256=...)` with one {id,text,terminated} per task generated using the exact decode settings. That adapter's claimed model identity/output provenance must be established by the caller; it does not independently verify execution.

For same-model native checkpoints, private authorized read-only evaluation from repo root:

```bash
# Public development seed baseline (actual model only on private CPU)
python -m experiments.vincent_unified.internal_eval_native --kind parent --seed 202612190834

# Paired run with new process per model, fresh private seed by default
python -m experiments.vincent_unified.internal_eval_native --kind scoped \
  --path /Volumes/workspace/default/vincent_checkpoints/PRIVATE_CANDIDATE.snapshot \
  --sha256 TRUSTED_SNAPSHOT_SHA256 --plan-sha256 TRUSTED_PLAN_SHA256 \
  --lr 0.001 --ranks 4 --max-bytes 16777216

# Native standalone expanded model
python -m experiments.vincent_unified.internal_eval_native --kind expanded \
  --path /Volumes/workspace/default/vincent_checkpoints/PRIVATE_CANDIDATE_DIR \
  --sha256 TRUSTED_MANIFEST_SHA256
```

Commands are examples for a legitimately admitted candidate, not authority to launch compute or publish checkpoints. The scoped mode reconstructs a disposable promoted original engine; standalone expanded uses native restored weights. The parent is promoted for scoped compatibility. For substantially changed architectures, use the model interface and compare with an explicitly matched inference configuration. CE omitted from paired comparisons if tokenizers differ. Both models receive identical prompts and 8-token greedy budget. No private completions, task seeds or item scores exported by the CLI. Use official reviewed CPU entry for provider execution. No publication, optimizer updates or external API. All temporary state removed on exit.

## Evidence

## Verified actual baseline — 2026-12-19 IST

Source commit f7a7a77869ef3173631ae142cc1dfab722d5e25c; pinned review CI 50435784052, evaluation contract CI 50435784121, 9/9 tests passed (six new evaluator tests and three tokenizer/kernel/hash contracts). Registered CPU run 479012418021066, provider TERMINATED/SUCCESS, notebook INTERNAL_EVALUATION_BASELINE_COMPLETE, reconciled TERMINAL. Paid compute disabled and no quota signal. 112 pinned source files verified, 617,426,443 logical parameters, zero optimizer updates, original parent unchanged, zero remote bytes written.

| Skill | Correct | Valid termination | Tested |
|---|---:|---:|---:|
| Arithmetic | 0 | 5 | 6 |
| Logic | 0 | 5 | 6 |
| Instruction following | 0 | 6 | 6 |
| Synthetic trading | 0 | 4 | 6 |
| Total | 0 | 20 | 24 |

Development 0/16, new retention probes 0/8. All answer-only hits also zero. Token-weighted CE 5.714815844189037, elapsed 215.3 seconds (provider task duration 237s). This is a small, publicly seeded development diagnostic, not a complete evaluation of general capability. Use fresh post-freeze paired panels to assess Claude's candidate. Candidate comparison remains pending until Claude provides a compatible, authorized checkpoint or inference adapter. Paired retention on this zero-correct reference cannot establish preservation of earlier acquired knowledge; a wider authorized set with nonzero reference performance is needed for that claim.

No training, production changes, paid fallback or independent-verifier infrastructure. See [receipt](receipts/479012418021066-internal-evaluation-baseline.json).


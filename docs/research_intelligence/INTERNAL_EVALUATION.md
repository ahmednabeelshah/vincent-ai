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

CI and private reference baseline pending at initial commit. Claude's candidate has not yet been supplied or compared.

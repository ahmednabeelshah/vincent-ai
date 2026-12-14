# Brief for parallel R&D workstreams (read fully before starting)

> Historical CPU-only parallel R&D assignment brief. For current assignments, [AGENTS.md](../AGENTS.md) and the applicable HANDOFF.md are authoritative, including the current GitHub-first execution workflow. The environment, no-push rule, branch ownership, session trailer and CPU-only constraints below apply only to that historical workstream or an assignment that explicitly adopts them. Current executing agents commit and push authorized work and update handoffs; never touch main without authorization. Central normal ChatGPT executes requested work directly and verifies GitHub Actions results by default; historical local-test instructions below do not override the current policy.

## Environment
- Python with all deps: **`/opt/vvenv/bin/python`** (torch CPU, transformers, peft, numpy, sympy, scipy, pyyaml, fastapi, pytest). `pip install` into that venv is allowed for small pure-python dev deps.
- Machine: **4 CPU cores shared by ~17 concurrent agents**, 15 GB RAM, no GPU. CPU etiquette is mandatory:
  - Every script/test you write calls `torch.set_num_threads(1)` (and `os.environ.setdefault("OMP_NUM_THREADS","1")` before importing numpy/torch).
  - Run experiments with `nice -n 10`. Keep each experiment script under ~4 CPU-minutes, all of your experiments under ~15 CPU-minutes total. Keep your unit tests fast (< 30 s total).
  - Never run the full repo test suite in a loop; run your own tests, then the full suite once at the end (`/opt/vvenv/bin/python -m pytest tests -q -x`), which takes ~1–3 min under load.
- You are in your own git worktree on your own branch. Commit there (several incremental commits). **Do not push, do not touch `main`.** The coordinator merges your branch.
- Commit message trailer (required):
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_013u3m6u6bX78aXmboZoBSXc
  ```

## Hard constraints
No paid API calls, no GPU, no large downloads (> ~50 MB), no AWS, no changes to `web/`, `chrome-extension/`, `api/index.py`, `orchestrator.py`, `memory_store.py` (Vercel path), no secrets in code.
**Honesty:** synthetic/tiny-model results are mechanics evidence, not large-model intelligence. Never report a public-benchmark score that was not actually executed. Report negative and null results as such. Use multiple seeds (≥3) for any comparative claim and report mean ± std; call differences within noise "not significant".

## File ownership (avoid merge conflicts)
Create NEW files only inside your assigned directories plus:
`tests/test_<ws>.py`, `experiments/<ws>.py`, `docs/research/<ws>.md`, `docs/results/<ws>.json`.
Do not edit existing shared files unless your assignment explicitly says so. If you need a change in a shared module, implement it in your own module (subclass / wrapper) and mention it in your doc.

## Required deliverable per workstream
1. Working source code (typed, documented, no stubs/TODOs).
2. Mathematical justification (docstrings + `docs/research/<ws>.md`).
3. Automated tests (`tests/test_<ws>.py`) – fast, deterministic.
4. Reproducible experiment script `experiments/<ws>.py` (fixed seeds) writing `docs/results/<ws>.json`; run it and commit the JSON.
5. Baseline comparison, measured results table, known limitations, **GPU migration instructions** (how this would run on a 96 GB RTX PRO 6000 / Databricks with Qwen3-scale models) in the doc.
6. Final message to the coordinator: branch name, commit hash, files created, headline measured results (with seeds/std), what failed.

## Existing building blocks (reuse them)
- `vincent/training/tinylm.py`: `TinyLM(TinyConfig(d,layers,heads,ff,max_len,n_experts,top_k,aux_coef,grad_ckpt), seed)`, byte tokenizer `TOK`, `collate(pairs)->(ids,mask)` (mask=1 on completion tokens), `generate(model,prompts,max_new,temperature,n)->List[List[str]]`, `seq_logprob`, `token_logprobs`, `DEFAULT_CODEC`.
- `vincent/training/tasks.py`: `make(op, n, seed, hi=30)` -> [(prompt "a+b=", answer)] for op in `+ - *`; `correct(prompt, completion)`; `reward(prompt, completion)`.
- `vincent/training/recipes.py`: `fresh(seed, **TinyConfig kwargs)`, `sft(model, data, steps, lr, bs, seed, ...)`, `acc(model, op, n, seed)`, `batch_from(data, bs, seed)`.
- `vincent/training/algos.py`: `sft_loss`, `multi_teacher_kd_loss`, `teacher_weights`, `dml_loss`, `dpo_loss`, `dpo_step_loss`, `group_advantages`, `rollout`, `grpo_loss`, `rejection_sample`, `accuracy`. (Tiny 0.29M-param model learns 2-digit addition to ~100% in ~800 steps / ~15 s single-thread-ish.)
- `vincent/training/trainer.py`: `Trainer(model, loss_fn(model,batch)->(loss,metrics), batch_fn(step), TrainerConfig(...), ckpt_dir, eval_fn)` with resume/early stop.
- `vincent/training/lora.py`, `merge.py` (slerp, ties, dare, task_arithmetic, check_compatible), `curriculum.py`, `hpo.py` (successive_halving), `estimator.py` (ModelSpec, SPECS, TrainPlan, estimate_memory/time), `distill.py`, `hf.py` (HFLogits, HFCodec, load_model), `jobs.py`.
- `vincent/verifiers.py`: `verify_math`, `math_equal`, `verify_code`, `run_python` (sandbox), `verify_instructions`, `verify_factual`, `verify_hallucination`, `extract_final_answer`.
- `vincent/evalab/`: `Task`, `build_suite`, `run_eval`, `compare` (paired bootstrap), `regression_gate`, `ablate`, `routing_accuracy`, `expert_utilization`, `wilson`.
- `vincent/datafactory/`: `Deduper` (MinHash LSH), `Decontaminator`, `process` (resumable pipeline), `synth.generate`, `scoring`.
- `vincent/engine/`: `NeuralRouter`, `ModelSelector`, `HashEmbedder`, `HierarchicalMemory`, `adaptive_consistency`, `Calibrator`, `IntelligenceEngine`, `mocks.SimSolver`.
- `vincent/serve/`: OpenAI-compatible app, `ModelRegistry`, backends (mock/tinylm/transformers/upstream).
- `vincent/licensing.py` + `licenses.yaml` (fail-closed gate).
- Docs: `docs/CONCEPTS.md`, `docs/RESULTS.md`, `docs/ARCHITECTURE.md`, `docs/GPU_ESTIMATES.md`.

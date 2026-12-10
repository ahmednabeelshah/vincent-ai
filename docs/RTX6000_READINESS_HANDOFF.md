# RTX PRO 6000 / A10G final-readiness handoff

Branch `dev/rtx6000-final-readiness`. It was cut from `dev/vincent-training-ready` @ `72de5ef`, and the seven
frontier commits (`dev/claude-frontier-intelligence` @ `324316f`) were merged into it with no conflicts.
HEAD is given by `git rev-parse origin/dev/rtx6000-final-readiness`. The commit list is in §12.
Root `HANDOFF.md` and the other handoff documents are unchanged.

**No GPU, Databricks job, paid API or production system was used.** Every number below is either a CPU
measurement or is labelled ESTIMATE / SIMULATED / TEST DOUBLE. The GPU gates have never run.

---

## 1. PASS / FAIL / BLOCKED matrix

| # | Deliverable | Status | Evidence |
|---|---|---|---|
| 1 | Integrated implementation (frontier + training-ready) | PASS | merge `5586ee1`; full CPU regression §4 |
| 2 | Complete CPU regression | PASS with 5 known pre-existing failures | §4 |
| 3 | Intelligence evaluation on a real local model | **BLOCKED** | only the tokenizer is cached; weight download refused by the network proxy (§8) |
| 3b | Evaluation runner (8 families, direct/adaptive/verified) | PASS (test double only) | `vincent/evalsuite/local_model_eval.py`, 5 tests |
| 4 | Verified-learning integration | PASS | `vincent/training/replay_stage.py`, 5 tests |
| 5 | Agent / reasoning integration | PASS (from the frontier merge) | frontier modules plus their tests in the regression |
| 6 | Security audit | PASS: 1 confirmed defect fixed | §6 |
| 6b | Performance audit | PARTIAL | §7 |
| 7 | Conservative RTX PRO 6000 config | PASS (CPU-validated) | `configs/rtx6000/rtx6000_conservative.yaml` |
| 8 | Optimized RTX PRO 6000 config | PASS (CPU-validated; gated on receipts) | `configs/rtx6000/rtx6000_optimized.yaml` |
| 9 | Staged 15-gate GPU validation workflow | PASS on CPU (rehearsal + simulation); GPU gates NOT RUN | §3 |
| 10 | Training and recovery workflow | PASS on A10G path; RTX full training **BLOCKED** (no dual-GPU training notebook yet) | §5 |
| 11 | Termux scheduling controller | PASS (fake Jobs API and fake CLI) | `scripts/termux/gpu_controller.py`, 23 tests |
| 12 | Single-command launch | PASS | §2 |
| 13 | Deployment-readiness report | PARTIAL | §9 |
| 14 | AI Studio review package | PASS | §10 |
| 15 | This matrix | PASS | — |
| 16 | GPU-dependent checklist | PASS | §11 |
| — | Dual-GPU auto-detection, selection and fallback | PASS on CPU | `vincent/gpu_readiness/profiles.py`, 27 tests |
| — | Data audit (frozen-set guard, duplicates, leakage, labels) | PASS | `reports/rtx6000/data_audit.json` |
| — | CI extended | PASS (workflow edited; first CI run pending) | `.github/workflows/verified-coding-regression.yml` |

Not claimed: model training, GPU numerics, real-model intelligence, and parity with any frontier model.

---

## 2. Owner: one Termux command

Prerequisites, all one-time:
- The Databricks CLI is logged in on the phone (`databricks auth login`). The controller reuses that saved
  profile. It never asks for a token, and never reads, prints or stores one.
- The repo is a workspace Git folder.
- `~/.config/vincent/gpu.env` is copied from `scripts/termux/gpu.env.example`. It holds non-secret paths only.
  Anything that looks like a credential is refused.

```bash
cd ~/vincent-ai && scripts/termux/vincent_gpu.sh go --platform auto --mode conservative
```

What `go` does:
1. It syncs the local checkout to the branch tip. It refuses if the checkout is dirty or has unpushed commits.
2. It updates the workspace Git folder.
3. It runs `doctor`: CLI profile, settings, compatible node types, ML GPU runtime and notebook hash.
4. It shows the job plan and asks you to **type `I-AUTHORIZE-GPU-VALIDATION`**.
5. It creates or updates one job, `vincent-gpu-readiness`, and starts it.

To schedule it server-side in Asia/Kolkata time instead, so the phone may go offline, add:

```bash
cd ~/vincent-ai && scripts/termux/vincent_gpu.sh go --platform auto --mode conservative --at "2026-12-12 02:30"
```

Then: `vincent_gpu.sh wait` (stage-by-stage progress), `result` (consolidated verdict, saved under
`~/.local/state/vincent/gpu/results/`), `cancel` (cancels the run and pauses the schedule), and `recover`
(reconciles with the server after a phone restart).

Options:
- `--platform rtx6000|a10g|auto`
  - `auto` prefers RTX PRO 6000 and uses A10G when the workspace has no RTX node type.
  - `rtx6000` never falls back unless `--allow-a10g-fallback` is given.
- `--mode optimized` takes effect only after receipts exist (§3).
- `--stage train` (A10G only for now) adds the validated V7 training notebook as a dependent task.
  - It runs only if readiness returns READY.
  - It asks separately for the V7 phrase `I-RUN-THIS-ON-ONE-A10G`.

Durable scheduling:
- Databricks Jobs scheduling (Quartz cron with `timezone_id: Asia/Kolkata`, `max_concurrent_runs: 1`) runs the
  work server-side. Termux only submits.
- The authorization the job carries expires 6 h after the scheduled time (`AUTH_EXPIRES_UNIX`). The readiness
  notebook refuses after that.

Duplicate and replay safety:
- A submission key is sha256(commit, notebook sha, platform, mode, stage, time).
- An already recorded key is not resubmitted. The key is also sent as the Jobs API `idempotency_token`, so a
  retried run-now after a dropped connection cannot start a second run, even if the phone lost its state.
- A dropped `create` is re-listed by name before any retry.
- An armed schedule or an active run of the job blocks a new submission until it is cancelled.

Retries:
- Transient errors (timeouts, 5xx, 429, resets) get bounded exponential backoff.
- Permission and validation errors are not retried.

---

## 3. Dual-GPU readiness: detection, profiles, 15 gates

Package `vincent/gpu_readiness/`:

| module | role |
|---|---|
| `hardware.py` | Merges nvidia-smi and torch facts (a disagreement is an error). Classification: a10g (8.6, 21–24.5 GiB), rtx_pro_6000_blackwell (12.0, 90–100 GiB), rtx_6000_ada (refused). A name match with the wrong capability or memory is "inconsistent". The fingerprint carries no UUID. |
| `profiles.py` | Loads the **unchanged** recipe `configs/quant_a10g_32b_v7_quality.yaml` and refuses drift in the locked identity: Qwen3-32B, 32,762,123,264 parameters, NF4, BF16 compute, rank 64 / alpha 128, 448 targets, 536,870,912 trainable FP32. Forbidden keys (rank, alpha, …) cannot be overridden. `select()` does auto-selection, fallback and the train-purpose receipt requirement. `estimate_memory()` is an ESTIMATE. |
| `receipts.py` | Signed (sha256) measurement receipts bound to profile, hardware fingerprint and runtime-code digest, with a 14-day maximum age. Simulation receipts are rejected unless explicitly accepted. |
| `resident.py` | `ResidentRuntime(V7MemoryRuntime)`: GPU FP32 endpoints, a GPU AdamW master copy and no activation offload, behind `placement_equivalence()` (gradients and one optimizer step vs the validated V7 path). |
| `gates.py` | The 15 gates (below). Stops at the first FAIL. A GPU gate without a valid, unexpired, commit-pinned authorization is BLOCKED. |

Profiles in `configs/rtx6000/`:
- `a10g_v7.yaml`: the proven A10G placement, byte-for-byte the locked one.
- `rtx6000_conservative.yaml`: identical placement and limits to A10G, plus an sm_120 arch check and
  bitsandbytes ≥ 0.50.2. Seq 1024, micro-batch 1, guard 0.90.
- `rtx6000_optimized.yaml`: GPU-resident endpoints and optimizer, activation offload off, guard 0.85.
  - It needs receipts `stress:rtx6000_conservative` and `equivalence:rtx6000_optimized`.
  - The optional ladder is 2048 → 4096 tokens, stress only.
  - Rollback triggers: peak reserved > 80 %, step time over limit, or a non-finite value.
  - Excluded on purpose: micro-batch/accumulation changes, BF16 adapters, 8-bit/paged optimizers, FP8 and rank
    changes.

Memory ESTIMATES (CPU arithmetic from the measured A10G V6 adapter state, not GPU measurements):

| profile | estimate | limit |
|---|---|---|
| A10G | 18.20 GiB | 19.85 GiB |
| RTX optimized @1024 | 30.6 GiB | 81.3 GiB (0.85 × 95.6, assuming 96 GB; the real VRAM is read at gate 1/5) |
| RTX optimized @2048 | 32.1 GiB | same |
| RTX optimized @4096 | 35.1 GiB | same |

The gates:

| # | gate | runs on CPU rehearsal |
|---|---|---|
| 1 | hardware detect and profile select | yes |
| 2 | CUDA/torch arch | yes |
| 3 | BF16 | no |
| 4 | NF4 | no |
| 5 | memory | no |
| 6 | weights and tokenizer (meta-device param count = 32,762,123,264) | yes |
| 7 | checkpoint destination write probe | yes |
| 8 | mini forward/backward + equivalence | yes |
| 9 | full 32B load | no |
| 10 | gradient/loss equivalence | no |
| 11 | baseline stress | no |
| 12 | optimized stress + ladder | no |
| 13 | profiling | no |
| 14 | checkpoint save/restore | no |
| 15 | verdict | yes |

CPU evidence:
- `python -m vincent.gpu_readiness rehearse --platform rtx --mode optimized` returns REHEARSAL_ONLY, with gates
  1, 2, 6, 7 and 8 PASS.
- A simulated authorized RTX-optimized path passes all 15 gates as SIMULATED_READY (ladder to 4096, bitwise
  checkpoint roundtrip). It is tests only, never a GPU claim.
- On this GPU-less host, `run` returns FAIL at gate 1.

Databricks notebook: `notebooks/12_gpu_readiness.py`.
- Pip-installs the V7-pinned stack. Widgets include `CONFIRM_GPU`, `REPO_COMMIT`, `EXPECT_NOTEBOOK_SHA256`,
  `AUTH_EXPIRES_UNIX` and `FAIL_ON_NOT_READY`.
- Refuses on a HEAD or notebook-hash mismatch.
- Writes the report to `<CKPT_DEST>/reports/`.
- Raises unless the verdict is READY when it gates a training task.

---

## 4. Test results (CPU)

Full suite (CI environment variables, `--timeout=300`, Python 3.13, torch 2.15 CPU, transformers 5.26):
**2,078 tests: 2,068 passed, 6 failed, 0 skipped, 0 errors (22 min 48 s), on `ca87dd8`.** One of the 6 was
caused by this branch and is fixed in the commit that adds this line. The new readiness notebook did not honour
the repository's `DRY_RUN` notebook harness (`tests/test_notebooks.py::test_notebook_dry_run[12_gpu_readiness]`).
It now prints the gate plan and exits without CUDA, a destination or an authorization, and that test passes along
with the readiness and controller suites (45 passed). That leaves the 5 pre-existing failures below.
(For comparison, the run on the merge commit gave 1,963 passed, 5 failed, 0 skipped, 0 errors.)

The 5 failures are pre-existing. They fail identically on the untouched base `72de5ef` in this container:
`tests/test_quant_v7_memory.py` (4) and `tests/test_quant_v7_notebook.py` (1).
- With transformers 4.57.6 (the CI pin is `<5`), 27 of 28 of those tests pass.
- The remaining failure is a layer-profiler diagnostic counter (`backward_end` 4 vs 2) in the notebook stress
  test. The gradient-equivalence assertions before it pass.
- The V7 pipeline is outside this branch's change scope, so they are recorded, not edited.

New suites (109 tests) pass under **both** transformers 5.26 and 4.57.6:
- `test_gpu_readiness_profiles.py` (27), `test_gpu_readiness_resident.py` (8), `test_gpu_readiness_gates.py`
  (21), `test_termux_gpu_controller.py` (23), `test_evaluator_isolation.py` (16), `test_data_audit.py` (4),
  `test_local_model_eval.py` (5), `test_replay_stage.py` (5).

Numerical-correctness coverage:
- Most invariants were already covered on this branch: accumulation = full batch, clipping before the step, LR
  schedule values, packing isolation and position reset, SDPA mask, chunked loss value and gradient, bitwise crash
  resume with RNG, GradScaler overflow skip, LoRA init/merge, BF16 autocast vs FP32 (`test_ws_mathaudit.py`,
  `test_qlora_audit.py`, `test_quant_training_persistence.py`, `test_training_efficiency.py`).
- Added for the new runtime:
  - fresh-runtime resume is bitwise equal to an uninterrupted run (dropout on, RNG drift undone);
  - lost AdamW moments are detected (negative control);
  - NaN/Inf gradients are refused with weights, masters and optimizer state untouched;
  - the resident path is bitwise equal to the V7 path over 3 stress steps.

---

## 5. Training lifecycle

- **A10G** is unchanged and authoritative: the V7 notebook (`notebooks/vincent_quant_32b_a10_v7_memory.ipynb`)
  with `configs/quant_a10g_32b_v7_quality.yaml`. It already does LR grid on validation, early stopping,
  best-checkpoint selection, resume, adapter export, and frozen-test evaluation after selection.
  - The controller's `--stage train --platform a10g` runs it only after a READY readiness verdict in the same job.
- **RTX PRO 6000 full training: BLOCKED.** The V7 notebook deliberately refuses non-A10G hardware.
  - Next step: `scripts/build_quant_dual_v8_notebook.py` should render the V7 builder's notebook and replace only
    the `# V7-CELL: hardware` cell (`profiles.select(purpose="train")` against receipts) and the
    `# V7-CELL: runtime` cell (`resident.runtime_for_profile`).
  - It should be tested with the V7 CPU harness. Until then the controller refuses `--stage train` on RTX.
- **Verified learning between stages:** `replay_stage.build_stage` and `promotion_decision`.
  - Enabled by default (supported by the matched-budget CPU experiment): verified self-replay, rejection sampling
    (shortest verified trajectory), reward-hack screening and the protected-eval guard.
  - Refused without new evidence (negative results): Thompson band sampling for gold-label SFT, the
    failure-driven curriculum, hard-negative DPO, and DPO without NLL.
  - Promotion needs a dev-set gain AND no significant prior-skill regression (exact McNemar), never lower loss
    alone.

---

## 6. Security findings

1. **Fixed (confirmed defect): sandbox escape in the in-process code evaluator.**
   - The `comprehensive._safe_eval_pure_function` whitelist rejected only dunder names. Two bypasses worked:
     - `g.gi_frame.f_back.f_back.f_builtins` reached the real builtins (`open`, `__import__`);
     - `'{0.__class__}'.format(x)` resolved dunders inside the format string.
   - `score_item` also ran replies in-process with no time or memory limit, so an infinite loop hung the evaluator.
   - Fix:
     - Introspection attributes (`_*`, `gi_`, `cr_`, `ag_`, `f_`, `co_`, `tb_`), `format`, `format_map`, `mro`,
       and class/async definitions are rejected.
     - New `run_pure_function_isolated` runs the code in a forked child with a wall-clock timeout, RLIMIT_CPU, an
       address-space budget, no file writes and no core dumps.
     - `True` no longer satisfies an integer expectation.
   - All 81 comprehensive references and 48 frontier oracles still pass. Tests: `test_evaluator_isolation.py`.
2. **Reviewed, no change needed:** `vincent/code_checks.py` (prlimit, unshare, bwrap, seccomp, wall-clock
   timeout, NPROC 1).
3. **Termux controller:**
   - Uses the saved profile only. Credential-shaped settings are refused (the V7 checks are reused).
   - `set +x` in the wrapper.
   - The typed phrase is redacted from printed plans.
   - The authorization is pinned to commit, notebook hash and expiry.
   - Idempotency token against replays and duplicate runs.
4. **Receipts:** each is digest-bound to profile, hardware fingerprint and code. Stale, simulated, tampered or
   other-hardware receipts are rejected (tests in `test_gpu_readiness_profiles.py`).

Not re-audited in this pass: dependency CVEs (no network audit tool was run) and serving rate limits.

---

## 7. Performance

Measured on CPU, in this container:
- The data audit takes 2.5 s over 31,990 + 720 rows.
- The isolated evaluator adds one fork per code item (the evaluator-isolation and frontier suites, 29 tests,
  take ~10 s, dominated by deliberate timeouts).
- GPU throughput, checkpoint throughput and memory fragmentation can only be measured by gates 11–14 and are
  not claimed.

---

## 8. Blockers (exact)

| blocker | detail | what unblocks it |
|---|---|---|
| Real local-model inference | `~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct` holds the tokenizer only. The earlier weight download was refused by the network proxy (cas-server.xethub.hf.co 403). Not worked around. `reports/rtx6000/local_model_eval.json` records `status: BLOCKED`. | an environment with the weights cached, then `python -m vincent.evalsuite.local_model_eval --model <path> --out r.json` |
| GPU gates 3–5 and 9–14 | not authorized here; no GPU | the owner's command in §2 |
| RTX full training | no dual-GPU training notebook | §5 next step, after RTX readiness READY |
| Databricks details not verified against a live workspace | (a) a Quartz cron with a year field; (b) `data_security_mode: SINGLE_USER` on a job cluster without `single_user_name`; (c) node-type descriptions containing "RTX PRO 6000" (otherwise set `VINCENT_NODE_TYPE_RTX`); (d) `repos update <path>` | first `plan` / `doctor` on the phone; all are visible before any GPU starts |

---

## 9. Deployment readiness (audit only, nothing deployed)

- Present: the adapter checkpoint store with manifests and sha256 verification, merge/export tests, capability
  router with offline-default policy and provenance (`vincent/serve/capability.py`), reload tests.
- Gaps:
  - No dependency lock for the serving image. The training pins are only in the notebooks.
  - No rollback runbook beyond the checkpoint store's keep-last and best selection.
  - Health endpoints exist in `vincent/serve` but were not re-verified in this pass.

---

## 10. AI Studio independent-review package

Please review independently and try to break:
1. `vincent/evalsuite/comprehensive.py` `_ast_violation` / `run_pure_function_isolated`. Look for any remaining
   escape from the whitelist to real builtins, or a way for a child to forge a pass.
2. `vincent/gpu_readiness/profiles.py` `select()`. Look for any path that picks the optimized profile without
   valid receipts, falls back to A10G without authorization, or changes rank, alpha, parameters or quantization.
3. `vincent/gpu_readiness/gates.py` `run()`. Look for any way a GPU gate runs without authorization, a stale
   gate result is reused across hardware or plans, or a FAIL is followed by further gates.
4. `scripts/termux/gpu_controller.py` `submit()`. Look for duplicate runs after crashes or retries, a silent
   replacement of an armed schedule, or a credential leak.
5. `vincent/gpu_readiness/resident.py` `placement_equivalence`. Check that the tolerances (rel-L2 1e-3,
   control × 4, loss 1e-4) are meaningful and that the check detects a wrong head or optimizer (tests exist).
6. `vincent/data_audit.py`. Check that the re-audit is truly independent of the corpus builder.

Reproduction commands:

```bash
python -m pytest -q tests/test_gpu_readiness_profiles.py tests/test_gpu_readiness_resident.py tests/test_gpu_readiness_gates.py tests/test_termux_gpu_controller.py tests/test_evaluator_isolation.py tests/test_data_audit.py tests/test_local_model_eval.py tests/test_replay_stage.py
```

```bash
python -m vincent.gpu_readiness rehearse --platform rtx --mode optimized
```

```bash
python -m vincent.data_audit --out /tmp/audit.json
```

```bash
OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VINCENT_REQUIRE_NAMESPACE_TEST=1 python -m pytest -ra --timeout=300 tests
```

---

## 11. GPU-dependent checklist (none executed)

- [ ] Gate 1: the card reports RTX PRO 6000 Blackwell, cc 12.0, 90–100 GiB; nvidia-smi agrees with torch.
      Record the driver and CUDA versions.
- [ ] Gate 2: torch arch list contains sm_120.
- [ ] Gates 3–4: BF16 matmul and bitsandbytes 0.50.2 NF4 forward/backward are finite and within 1e-2.
- [ ] Gate 5: free VRAM ≥ estimate + 2 GiB, and host RAM ≥ 8 GiB.
- [ ] Gates 6–7: weights revision `9216db57…`, tokenizer chat template, checkpoint volume writable.
- [ ] Gate 9: full 32B NF4 load, 448 adapters, 536,870,912 trainable.
- [ ] Gate 10: activation-offload and placement equivalence within tolerance. An equivalence receipt is written.
- [ ] Gate 11: conservative stress passes and a stress receipt is written. **This is required before any
      training on that platform, A10G included.**
- [ ] Gate 12 (optimized only): resident stress, then the 2048 and 4096 rungs. Roll back on peak > 80 %, a slow
      step or a non-finite value.
- [ ] Gates 13–14: per-layer memory profile; checkpoint save/restore is bitwise and the resumed step matches.
- [ ] Then build the dual V8 training notebook (§5). Run baseline evaluation, then training, then selection on
      validation, then frozen-test evaluation once.

---

## 12. Commits on this branch (after `72de5ef`)

`5586ee1` merge frontier · `a5a3e27` detection/profiles/receipts/resident · `c4bc56e` gates/CLI/notebook ·
`da33abb` Termux controller · `b4b5870` evaluator escape and isolation fix · `ef71991` resident numerics ·
`8ac77c3` data audit · `d78342b`, `8b90e8e` local-model runner · `5a6f7b1` replay stage · `ca87dd8` CI.

Compatibility:
- Existing V6/V7 pipeline files, the A10G recipe, the frozen datasets and existing `scripts/termux/*` files
  are untouched.
- The only modified existing source files:
  - `vincent/evalsuite/comprehensive.py` (security fix; same signatures plus a new function);
  - `vincent/evalsuite/frontier.py` (`run_code_cases` delegates to it);
  - the CI workflow.

Recovery:
```bash
git fetch origin dev/rtx6000-final-readiness && git checkout dev/rtx6000-final-readiness
```

Next agent priorities:
1. The dual V8 training notebook.
2. Real local-model evaluation where weights are available.
3. A dependency lock for serving.

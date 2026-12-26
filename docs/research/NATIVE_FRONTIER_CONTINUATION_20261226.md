# Native Frontier Continuous Learning Continuation (2026-12-26)

Branch: `research/native-frontier-continuous-learning-20261226` (branched from PR #148 `a1ce189`).
Constraints: strict INR 0 additional spend, CPU-first, no main merge, no production deployment, no protected checkpoint promotion, no Databricks job execution by AntiGravity.

## Implemented Components

1. **C-resident screening kernels** (`vincent/optimization_engine/c_kernels/frontier_eval.c`, `vincent/optimization_engine/c_eval.py`):
   - `c_nullspace_project`: exact orthogonal-complement projection onto the nullspace of protected-subspace rows (`max_leakage <= 1e-10`).
   - `c_symmetry_ssl_loss_grad`: symmetry invariance SSL loss and gradient for paired views `(x, T(x))`.
   - `c_null_bypass_dot`: exact (`eps=0.0`) or thresholded sparse dot product skipping zero-gated channels with parity tracking.
   - `c_run_frontier_experiment`: contiguous-buffer paired control-vs-candidate experiment runner returning dev/retention CE, accuracy delta, forgetting count, nullspace leakage, skip ratio, parity error, and monotonic `elapsed_ns`.
   - `PersistentFrontierPool`: reusable `ProcessPoolExecutor` with pre-loaded `libfrontier_eval_*.so` cached by source SHA-256.
   - Pure-Python reference implementations (`py_nullspace_project`, `py_null_bypass_dot`, `py_symmetry_ssl_loss_grad`) verified to `< 1e-12` parity.

2. **Upgraded native frontier closed-loop engine** (`vincent/optimization_engine/native_frontier.py`):
   - Mixed-radix deterministic hypothesis space: `61 * 16 * 2 * 7 * 6 * 100 = 8,198,400` unique configurations spanning `lr`, `steps`, `scope`, `method` (`baseline`, `nullspace`, `symmetry_ssl`, `null_bypass`, `nullspace_ssl`, `nullspace_bypass`, `combo`), `track` (`reasoning`, `adaptive_fusion`, `routing`, `representation_alignment`, `learning_efficiency`, `neural_interference`), and `seed`.
   - `NativeQueue` with SQLite WAL mode, `submit_bulk()` for external AI submissions (per-item validation + atomic deduplication), `claim_batch()`, expiring leases + `recover_expired_leases()`, and automatic migration of PR #148 databases.
   - Feedback replenishment from `PASS` (local lr bracket + replication seed), `REJECTED` (halve lr, reduce steps, or switch to `nullspace` on forgetting), and `INCONCLUSIVE` (fresh seed + step boost) results, requiring zero external AI API calls.
   - Persistent `research_memory` table explicitly tagged `learning_type="research_memory"` (`is_neural_learning=False`), strictly separated from `training_runs` (`learning_type="neural_gradient_update"`).
   - Statistical `readiness()` gate: `>=5` distinct seeded native trajectories (`actual_model=True`), effect size (`mean_dev_acc_delta`, `cohens_d`), paired 95% Student-t CI (`ci95_low`, `ci95_high`), zero-forgetting retention gate, and `free_cpu_available` check (`promotion_allowed=False`).
   - Optional isolated candidate delta checkpoint persistence (`_save_isolated_candidate`) strictly outside the immutable parent directory, plus optional `open_independent=True` held-out validation stage.
   - Declarative `build_databricks_job_spec()` targeting `/Volumes/workspace/default/vincent_checkpoint_sync/candidate-four-source-pr146-cbecca1` with `executed_by_antigravity=False` and `execution_authority="CHATGPT_MCP_AUTHORIZED_WORKFLOW_ONLY"`.

3. **CLIs**:
   - `scripts/run_native_frontier.py`: bulk submissions, replenishment, lease-recovering cycle runner, and `--emit-databricks-spec`.
   - `scripts/bench_frontier_throughput.py`: standalone C-resident throughput benchmark explicitly separating screening throughput from native 617M throughput.

## Verification Receipts

### Unit & Parity Tests
Command: `PYTHONPATH=.:tests python3 -m unittest tests/test_native_frontier.py tests/test_four_source_publish_authorized_pr146.py tests/test_four_source_native_benchmark.py -v`
Result: **23/23 OK** (`5.997s`).

### C-Resident Screening Throughput (4-core Linux CPU VM, `actual_model: false`)
Clearly separated from native 617,426,443-coefficient PyTorch throughput:

| Config | Workers | Experiments | Elapsed (s) | Exp/sec | Projected / 15m | PASS / REJECTED / HOLD |
|---|---:|---:|---:|---:|---:|---|
| `d=32, steps=16` | 1 | 20,000 | 0.600174 | 33,323.69 | 29,991,319.8 | 9,681 / 10,319 / 0 |
| `d=32, steps=16` | 4 | 20,000 | 0.273020 | 73,254.71 | 65,929,241.0 | 9,681 / 10,319 / 0 |
| `d=64, steps=32` | 4 | 4,000 | 0.097776 | 40,909.77 | 36,818,789.5 | 1,057 / 2,943 / 0 |

### Native 617,426,443-Coefficient Throughput
Status: **`UNMEASURED_NO_LOCAL_TORCH_CHECKPOINT`**. Neither PyTorch nor the private four-source candidate checkpoint are present in this VM. Do not extrapolate C-resident screening throughput to native 617M model throughput.

## Remaining Blockers & Authorized Databricks Execution

1. Emit the declarative Databricks job spec locally (zero execution):
   ```bash
   python3 scripts/run_native_frontier.py \
     --checkpoint /Volumes/workspace/default/vincent_checkpoint_sync/candidate-four-source-pr146-cbecca1 \
     --manifest-sha <PUBLISHED_MANIFEST_SHA256> \
     --panels /Volumes/workspace/default/vincent_panels/four_panel_eval.json \
     --panels-sha <PINNED_PANELS_SHA256> \
     --state /Volumes/workspace/default/vincent_frontier_state \
     --seconds 900 --cpu-threads 4 --verified-free-cpu --emit-databricks-spec
   ```
2. Submit and run via the authorized ChatGPT/MCP Databricks Free Edition CPU workflow using dedicated writer UUID `18be4dba-8724-4a92-aae1-461d83bb3e1b`.
3. Only promote/validate after `>=5` replicated native trajectories pass statistical CI95, retention, and unseen `independent` panel checks.

<!-- Standing workflow: read AGENTS.md before resuming. CLAUDE.md and GEMINI.md point to the same instructions. -->

# HANDOFF: Vincent AI parallel R&D (resume guide for any agent, e.g. Codex)

## GPU MCP and Step 10 audit — 2026-12-12

Live capability and Cloudflare settings confirm execution, ACL and budget switches enabled and configured Databricks credentials. Both pinned RTX readiness runs are readable and succeeded. Prepare fails on the authenticated live connector. The GPU grant is stored as a write-only Cloudflare secret, so its content and the exact rejecting condition could not be observed. The deployed source family accepts readiness and training only, with different payloads from an evaluation-only resume. Training uses STAGES=all and cannot be used as an evaluation substitute. Owner standing consent is independently present and does not override these checks.

On dev/neural-fusion-cpu-mcp, added read-only GPU prepare hold reasons for disabled attestations, missing/invalid/inactive/expired grants and unsupported evaluation stages. Submit policy and bindings unchanged. Offline verification: 23 Node tests passed, including 7 new policy tests. Existing RTX evaluation-owner branch: all 3 targeted CPU tests passed. No deployment or GPU submission performed; these are source-level diagnostics and do not restore live Step 10 execution.

The RTX evaluation handoff records original run `118065602215957`, all three LR candidates complete, selected step-900 adapter manifest `57d87b32fb7504cdc783a912a5688b0b3114356d0d021b02a7e268d16d06f4e4`, 480 candidate and 246 base replies, and zero loss rows. Live MCP denied readback of the original RTX parent; checkpoint and row counts are handoff evidence only. The canceled A10G training parent is a different lineage and is not an evaluation source. Recovery requires a registered evaluation-only plan bound to the exact reviewed notebook, terminal original run, selected checkpoint and original frozen-test lock, with live read-only verification before submission. Keep generation and accuracy rules fixed; the existing RTX continuation requires validation-only parity and positive measured speed before accelerated loss mode. No throughput claim.

## Vincent GPU MCP A10G recovery authorization (2026-12-11)

A10G readiness run `912077984954743` passed all 14 applicable gates. Recovery now requires a separate, time-bounded administrator training grant and verifies the two completed learning-rate candidates and the step-250 optimizer checkpoint before training. Local verification passed 25 GPU MCP tests and 6 CPU checkpoint audit tests. See the [GPU MCP handoff](infra/vincent-gpu-mcp/HANDOFF.md#a10g-training-recovery-authorization-2026-12-11) for the exact approval settings and deployment review requirements.


## V7: memory-hardened 32B A10G path, based on the owner-run V6 stress failure — 2026-12-09 (from `749c83c`)
Branch `dev/quant-intelligence`. CPU only: **no GPU was launched and nothing V7 adds has run on a GPU.** Whether one 1024-token step fits under 0.90 is decided by the V7 stress run, not by this text.

### V6 failure: what the exit JSON shows
The record is `runs/gpu_smoke/quant_32b_a10_v6_stress_fail_20261209.json` (the owner's exit JSON, with workspace user paths redacted). The figures come from `v7_memory.diagnose_v6_failure`, which is tested.
- **The stop.** V6 stopped in the 1024-token stress test with `RuntimeError: reserved VRAM exceeds stop fraction`. It recorded **no stress measurement**: the guard raised inside `RT.stress` before anything was written.
- **The endpoint offload returned nothing.** Moving `embed_tokens` and `lm_head` to CPU FP32 freed **2.898 GiB** of allocations, exactly the two BF16 endpoints. Reserved memory stayed at **18.695 GiB**, and device free memory changed by **0.000 GiB**, even though `empty_cache()` ran after each endpoint. The freed blocks were inside segments that still held live weights.
- **Likely cause (hypothesis).** transformers' `caching_allocator_warmup` reserves one allocation of about the model's size before loading. That would pack the weights into a few large segments. The figures fit this, but the segment layout itself was not recorded.
- **After the adapter.** Allocated was 17.068 GiB and reserved 19.154 GiB: **2.086 GiB cached but unused**, leaving **0.700 GiB** of reservation below the 19.854 GiB limit.
- **Estimated cost of one step** (analytic, `activation_memory_estimate`): about **1.74 GiB** above the adapter state. That breaks down as 0.625 GiB of checkpointed layer inputs, about 0.69 GiB for one layer's recompute, and about 0.42 GiB of dequantisation and gradient transients.
- **Conclusion.** Allocations alone peak at an estimated 18.80 GiB, under the limit. With the V6 cache gap the reservation reaches an estimated 20.89 GiB, over it. The best-supported cause is therefore **allocator fragmentation, not the model's size**. This is an estimate, not a measurement.
- **Ruled out: a stale peak.** The guard's cumulative `max_memory_reserved` (the load peak was 21.59 GiB) is not the cause. V5 resets the peak after the load, and `stress()` resets it again.

### Changes
- **`vincent/quant/training/v7_memory.py`**: `V7MemoryRuntime(V5OffloadRuntime)`. The V5 functions are still called through `super()`; `v5_offload.py` is unchanged and still matches the pinned V5 notebook. The changes:
  1. **Allocator.** `configure_allocator` sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before CUDA initialises. It refuses a conflicting preset, and `allocator_state` reads the expandable segment count back from `memory_snapshot()`.
  2. **Cache release.** `gc` + `empty_cache` run after `prepare` and before the stress test.
  3. **Hard cap.** `set_per_process_memory_fraction(VRAM_STOP_FRACTION)` applies from `prepare` onward. The allocator frees cached blocks before it would cross 0.90, and a step that still does not fit raises an OOM with the allocator's own numbers. The 0.90 limit is unchanged; the V5 guard still runs on the true peak.
  4. **Activation offload (`OffloadedCheckpoint`, `ACT_OFFLOAD=yes`).** Checkpointed decoder-layer inputs are kept in host memory, saving 0.625 GiB at 1024 tokens with bitwise copies. A zero-size device tensor is passed as an **RNG anchor**: `torch.utils.checkpoint` only saves and restores the CUDA RNG of devices among its tensor arguments (checked in the torch source). Without the anchor, LoRA-dropout masks in the recompute would differ from the forward pass and the gradients would be silently wrong.
  5. **Measurement.**
     - `cuda_memory_probe` takes exact byte counts at every phase: allocated, reserved, peaks, device free and used, cached-unused, fragmentation, inactive split bytes, alloc retries, OOMs, and from the segment summary the segment count, expandable count and largest free block.
     - `LayerMemoryProfiler` records per-decoder-layer forward, backward and recompute peaks. It uses interval peaks, and `PeakTracker` keeps the true overall peak across counter resets.
     - Optional allocator history is dumped to `<CKPT_DEST>/memory/memory_history_*.pickle`.
     - `capture_failure` runs on every runtime failure path: load, prepare, guard, train step, evaluation, generation, the equivalence check and stress. It records the state at the failure, while the failing frames are still alive. The allocator OOM message is parsed into bytes, and each capture is written to the exit JSON and to `<CKPT_DEST>/memory/memory_failure_*.json`.
  6. **Equivalence check.** `activation_offload_equivalence` compares three runs on the GPU: no offload (reference), no offload again (a control that measures the GPU's own nondeterminism), and offload. It passes if the gradients are bitwise equal, or within 4× the control's difference.
- **`vincent/quant/training/v7_data.py`**:
  - **Dataset repair (kept from the owner's V6 run).** Whole over-length rows are filtered and never truncated. The filter runs on the full splits **before** subsetting, so `TRAIN_ROWS` and `VAL_ROWS` stay full. Full training refuses the repair if more than 10 % of a split, or more than 25 % of any family, is dropped, or if a family would be emptied; `STAGES=stress` records the figures and never refuses. The frozen test set is not filtered, and disjointness is still checked on the unfiltered splits.
  - **Checkpoint permissions.** `write_probe` exercises the store's own operations in `CKPT_DEST` before the load: mkdir, write + fsync, read back, rename a file, rename a directory, list, delete. It is skipped in a dry run, and its result is recorded as `write_probe_passed`.
- **The rejected option.** BF16 GPU LoRA copies with FP32 CPU masters would save about 1 GiB, but they are not gradient-equivalent and would change the checkpoint format. With the exact changes the analytic budget fits, so the recipe stays FP32 LoRA. Qwen3-32B NF4, rank 64 / alpha 128 on 448 targets, 1024 tokens and the 0.90 limit are all unchanged.
- **Notebook.** `notebooks/vincent_quant_32b_a10_v7_memory.ipynb` is built by `scripts/build_quant_v7_notebook.py`; `--check` confirms the committed file is current. It is V6's flow on the V7 runtime:
  - new widgets: `ALLOC_CONF`, `ACT_OFFLOAD`, `PROFILE_LAYERS`, `MEMORY_HISTORY`, `MAX_OVERLENGTH_FRACTION`, `MAX_FAMILY_OVERLENGTH_FRACTION`;
  - the allocator is configured in cell 2, and the notebook stops if CUDA had already initialised;
  - the write probe runs in the resume cell;
  - cell 6b runs the live offload-equivalence check before any step and stops if it fails;
  - every stage's `except` captures memory;
  - a failed stress run is written to `grid_state.json`;
  - the full report goes to `<CKPT_DEST>/reports/`, and `dbutils.notebook.exit(report)` returns a compact version if the report is over 900 kB.
  - The default `CKPT_DEST` is `.../vincent/quant_v7`. V6 checkpoints have a different config hash and are never resumed.
  - Pinned sources now include `v7_memory.py` and `v7_data.py`.
  - The quality safeguards are unchanged: validation-only selection, the split guard and test commitment, the small-data guard, one frozen-test gate with its lock file, `quality_claim_allowed` only when the gate passes, and `promotion_allowed: false`.
- **Termux controller** (`scripts/termux/`: `vincent_v7.sh` → `v7_controller.py`, `v7.env.example`, `README.md`):
  - **Credentials.** It uses only the Databricks CLI profile saved on the phone (`--profile`). It never prompts for, reads, prints or stores a token, and the settings file refuses anything that looks like a credential. It does not accept `RUN` or `CONFIRM_GPU` as settings.
  - **Commands.** `doctor`, `sync` (local clone + workspace Git folder), `import`, and `plan`, which prints the request and sends nothing.
  - **`launch`** needs a TTY and the GPU phrase typed by hand. It uses `jobs run-now` on `VINCENT_JOB_ID`, or `jobs submit` on `VINCENT_CLUSTER_ID`. `REPO_COMMIT` defaults to the local HEAD.
  - **Follow-up.** `wait`, `status`, `result` (fetches the exit JSON and prints every phase's memory and every failure's numbers), `cancel`, `last`, `summary FILE`.

### Tests
- `tests/test_quant_v7_memory.py`, 17 tests. Gradients are **bitwise equal** to the V5 path with LoRA dropout 0.1 and block packing. Also covered:
  - checkpoint recompute preserves dropout RNG;
  - the offload wrapper passes a host copy and the anchor;
  - the equivalence check passes, and fails on a recompute-only perturbation;
  - V7 stress steps equal V5 stress steps;
  - failure capture and its file, including an unwritable dump directory;
  - OOM-message parsing, the segment summary and the profiler arithmetic on synthetic GPU events;
  - the V6 diagnosis figures, and the length repair and write probe.
- `tests/test_quant_v7_notebook.py`, 7 tests. The committed notebook runs on CPU with only the hardware and NF4-load cells replaced. Covered:
  - the dry run writes nothing and configures the allocator;
  - unsafe `ALLOC_CONF` values are refused;
  - a stress run with the length repair, write probe, equivalence check and layer profile;
  - an injected OOM inside the step, captured with numbers and a file and recorded as a failed stress in `grid_state.json`;
  - full training refuses a repair that drops half of one family, while stress records it;
  - a full grid → selection → gate → resume.
- `tests/test_termux_v7_controller.py`, 6 tests: the controller's parameters are exactly the notebook's widgets; secrets are refused; `launch` without a TTY makes no CLI call; `result` uses a stub CLI and the saved profile only.
- Full suite (`python -m pytest tests -q -p no:cacheprovider`, 18.4 min) at `ae2afe8`: **1,838 passed, 10 skipped, 1 failed**. The failure was `test_quant_research_integrity.py::test_real_evidence_inputs_traceable`. It was already present from `749c83c` on: `claims.py` cited `HANDOFF.md:29` by fixed line number, and that HANDOFF commit moved the line. The fix locates the reported paper-ledger expectancy line by its text, and `data/rupaiyya_real/claims_audit_20261209.json` was regenerated to match. The research-integrity file and the V7 suites were re-run after the fix : **151 passed** (research integrity, adversarial integrity, V5 offload, V7 memory, V7 notebook, Termux controller).

### Next steps (owner)
1. `scripts/termux/vincent_v7.sh sync && ... import && ... launch STAGES=stress` (A10G, `RUN=yes`, typed phrase).
2. **Read in the exit JSON:**
   - `stages.memory_v7.allocator.after_prepare.expandable_segments` should be greater than 0. If it is 0, the expandable allocator did not take effect.
   - The `after_load_cache_release` → `after_prepare_cache_release` probes should show reserved close to allocated.
   - `stages.activation_offload_equivalence.passed` must be true.
   - `stages.stress_1024`: `passed`, `peak_reserved_gib`, `headroom_to_limit_gib`, and `layer_profile.overall_peak_interval`.
   - On a failure: `memory_failures[*]` and the capture file under `<CKPT_DEST>/memory/`.
3. **Only after a passing stress run:** `launch STAGES=all` (resumes automatically). Report results only from that run's exit JSON.

## Corrective handoff, audit rules, track comparison, research integrity, Android API, 32B readiness — 2026-12-09 (11:20–19:09 IST)
Branch `dev/quant-intelligence`, HEAD `4715aa7` (code; this HANDOFF commit follows it). CPU only; no GPU, no paid APIs, no deploys, no merges to main. Supabase and Rupaiyya were read-only throughout: SELECTs only through the connector, and Rupaiyya and rupaiyya-mcp were only read from clones.

**Tests:** the full CPU suite (`python -m pytest tests -q -p no:cacheprovider`, 15.5 min) at `4715aa7`: **1,809 passed, 10 skipped, 0 failed**. The previous run, at `880c07f`, had 1 failure: `test_package_has_no_write_or_network_paths`, caused by `comparison.append_history` opening a file. It was fixed in `4715aa7` by replacing it with `history_line()`. The new and changed suites, run together: **256 passed** in 36 s.

**1. Rupaiyya corrective-action handoff:** `RUPAIYYA_FIX_HANDOFF.md`
- Contents:
  - 14 simulator, data and operations defects (D1–D14);
  - all 23 confirmed research findings (R1–R23);
  - the 6 rejected or downgraded findings, each with its reason.
- Each item gives:
  - the file, line and function at `5cf084a`;
  - the evidence;
  - severity and root cause;
  - the proposed correction;
  - a regression test and an acceptance criterion;
  - the Vincent rule that re-verifies the fix.
- Priority order:
  - out-of-plan fills (D1);
  - exit labels (D2);
  - the unreachable gate (R11);
  - multiple testing;
  - stale plan pricing (D3);
  - missing lineage (D4);
  - unbounded approval delay (D5);
  - the stale institutional book (D11);
  - costs equal to 35% of the risk unit (D6);
  - funding and cost-model inconsistency (D7).
- New this window:
  - The institutional book is still at revision 1 (04:28:47Z). It was 5,865 s stale at 06:06Z, against a 5-min cron, and `tick()` commits on every run. Vincent cannot see Rupaiyya Actions runs, so the cause is not identified.
  - The plan publisher (the writer of `rupaiyya_paper_plans`) and the legacy `signals` producer are **not in Rupaiyya main**. Rupaiyya's agent must locate them.
  - Two composite outcome stores disagree:
    - the batch store: 64,577 rows, 5,472 decisions, mean gross long +0.05%;
    - the per-document store: one 24 h window, −2.8% / −4.3%;
    - no row keys match between them.
- Rupaiyya was not modified.

**2. Vincent intelligence**
- **Reusable rules:** `vincent/quant/audit_rules.py`
  - About 20 rules across 6 scopes (execution, signals, decisions, lineage, research report, costs); source code is delegated to `research_audit`.
  - Each rule names the confirmed defect it generalises.
  - On the real export, the rules independently reproduce 64/232 fills beyond the stop, 47/232 beyond TP1 and 24 label-sign contradictions.
  - Adapter: `execution_records_from_snapshot(snap)`.
- **Re-runnable reconciliation:** `vincent/quant/supervision/reconcile.py`
  - The 5 SELECTs behind `reconciliation_20261209.json`, plus a single-SELECT guard, `evaluate()` (results → rule findings) and `delta()` against the pinned baseline.
  - Re-run at 06:06Z: only growth, with the same defect counts.
  - To use it, run each `QUERIES[k]` through the connector and pass `{k: row}` to `evaluate`.
- **Scanner-signal and decision reconciliation** is saved in `data/rupaiyya_real/reconciliation_20261209.json`, sections `signals_and_decisions` and `rerun_0606Z`:
  - 155/203 closed signals are "BEFORE_ACTION/DISCONTINUED" yet scored: mean R is −0.11 with them and about −0.93 for the actionable signals only.
  - actual == shadow in 206/206.
  - 42/42 SL hits are below −1R.
  - OKX: 12 overdue directional decisions have no outcome.
  - Plans: 1,005/1,088 lack a decision document.
- **Continuous comparison:** `vincent/quant/supervision/comparison.py` and `scripts/compare_tracks_real.py`, output in `data/rupaiyya_real/track_comparison_20261209.json`.
  - Method:
    - HAC standard errors;
    - effective n from autocorrelation and from clusters (decision bar);
    - block-bootstrap intervals;
    - stage differences, paired per-decision differences and drift;
    - explanations only from supplied evidence;
    - `history_line()` (the package never writes; `scripts/compare_tracks_real.py --history PATH` appends) for a JSONL trend across runs.
  - Results for the real composite_shadow_v1 family:
    - shadow 1 h: −16.4 bps [−32, −0.4], n = 2,235, n_eff ≈ 136;
    - paper: −18.4 bps [−35, −2], n = 232, n_eff 67;
    - paired, paper minus shadow on the same 52 decisions: −34 bps [−66, −2];
    - historical stage: ABSENT (no backtest exists for this family at `5cf084a`);
    - no profitability claim is supported.
  - Data: `composite_shadow_h1_20261209.txt` and its manifest (md5-pinned, venue-averaged, no user fields).

**3. Android integration (not deployed):** `api/index.py` mounts `GET /v1/rupaiyya/advisory` behind a guard: if the import fails, the endpoint is absent and nothing else changes (commit `09bc058`).
- **Authentication:**
  - The server holds only the token's hash (`VINCENT_APP_TOKEN_SHA256`) and compares in constant time.
  - It is independent of `VINCENT_API_KEY` and anonymous mode.
  - 10 bad tokens in 60 s from one client triggers a lockout; there is also a rate limit of 120 requests/min.
- **Browser and URL rules:**
  - A browser `Origin` gets 403, and CORS headers are stripped on `/v1/rupaiyya/*`.
  - Any query string gets 400, so a token can never travel in a URL.
- **Freshness:**
  - Up to 15 min: fresh, with ETag/304.
  - 15 min to 72 h: 200 with `meta.stale` and no 304.
  - Older than 72 h: 503 `report_expired`.
  - A future-dated report gets 503 `report_invalid`.
  - A corrupt or invalid report gets a 503 with a stable error code.
- **Before serving**, the response must pass the JSON Schema, the advisory-only check, the pseudonym scan and the 256 KiB cap.
- **Bug fixed:** `segments_omitted` was added, so the side and exit-reason segments are no longer crowded out by the 53 symbols.
- **Schema:** `docs/contracts/vincent.rupaiyya.advisory.v1.schema.json` (draft 2020-12).
- **Golden example**, from the real export: `docs/contracts/examples/advisory_v1_real_20261209.json`. Run `python scripts/build_advisory_contract.py --check`.
- **Android handoff:** `docs/ANDROID_VINCENT_INTEGRATION.md`. A Rupaiyya backend proxy (proposed `rupaiyya-vincent-advisory`, not built) holds the token, so it never ships in the APK. The doc also covers the error table, cache and stale UX, and Kotlin models.
- **Tests:** `tests/test_quant_app_api_integration.py`, 31 tests.
- **Open gaps:**
  - Where the report file lives in production is undecided: Vercel's filesystem is read-only and `vercel.json` does not bundle `data/`.
  - Only one token hash is accepted at a time, so rotating the token causes a brief window of 401s.

**4. 32B training readiness and dataset audit (no GPU run):** Commits `b616b55` and `40ac601`.
- **(a) Supervised-token loss:**
  - The loss is now chunked over supervised tokens (128 per chunk).
  - Analytic peak memory for Qwen3-32B with L = 1024: the largest tensor goes from 593.5 MiB to 74.2 MiB, and the backward working set from 2.90 GiB to 188 MiB.
  - Value and gradient match the full loss for every chunk size tested.
  - `loss_impl="full"` keeps the original path.
- **(b) Attention mask:**
  - The mask is now a boolean block-diagonal mask on sdpa; eager attention keeps the additive mask.
  - A packed batch gives the same result as running each document separately.
  - This was verified on transformers 5.26 on CPU. The notebook pins 5.8.1, which was **not** checked.
- **(c) Persistence:** `vincent/quant/training/persistence.py` saves:
  - the adapter;
  - the AdamW moments and step;
  - the scheduler position, RNG and data cursor;
  - the early-stopper state and the selection log.

  Checkpoint writes are atomic. A config mismatch raises `ResumeMismatch`, and a corrupt latest checkpoint falls back to the previous one. Crash then resume gives bit-identical weights, optimizer state, losses and selection, with negative controls showing the check bites.
- **(d) V6 notebook:** `notebooks/vincent_quant_32b_a10_v6_quality.ipynb`, from `scripts/build_quant_v6_notebook.py --check`. It covers:
  - full Qwen3-32B, NF4/BF16, rank-64 QLoRA (536,870,912 params) and 1,024-token packing;
  - a sha256 pin of the code;
  - a manual GPU guard: `CONFIRM_GPU="I-RUN-THIS-ON-ONE-A10G"`;
  - `RESUME=auto|yes|no` and DBFS/Volume checkpoints;
  - Databricks CLI import steps for Termux.
- **Dataset audit:** `data/quant/real_v1/AUDIT.md` and `audit.json`.
  - All 436 labels were recomputed exactly.
  - HIGH: 11 realized-R items cannot be answered from their prompt, because the stop is rounded to 10 decimals on prices below 1e-5. They are listed in `recommended_eval_exclusions`.
  - MEDIUM: the label shift between splits is significant (BEYOND_STOP share 0.36 in train vs 0.09 in validation and test; chi-square p = 0.00067), and the side mix also shifts. Report balanced accuracy, per-label recall, the majority baseline and results by side.
  - No duplicates, no contamination, and the splits are disjoint and chronological.
- **real_v2:** `data/quant/real_v2/`, 693 items (519/69/105).
  - New kinds from the export: cost drag, exit-label consistency, stop gap, and approval delay with entry drift.
  - 23 research-audit items. Every item passes the verifier round trip.
- **Privacy:** `data/rupaiyya_real/PRIVACY_REVIEW.md`. No history was rewritten.
  - The 12-hex user pseudonym uses a public salt, so it links across exports; with one user it identifies the owner's account.
  - `armed_ms` reveals the approval rhythm, including the sleep window.
  - The Supabase project ref is committed.
  - Recommendations: a keyed HMAC, or drop the user column; round timestamps; keep the repository private. The repository **is private** (checked with `gh api` this window).
- **Nothing ran on a GPU.** The memory figures are analytic, not measured on an A10G.

**5. Research integrity:** `vincent/quant/research_integrity/` (merged from `f31d40e`, now `b06dbaf`)
- **`artifacts.py`:** Ed25519 approval-token and notebook-digest verification, byte-compatible with rupaiyya-mcp `fe73963`.
  - Checked against the real `sign_published.py` (Python) and the real `lib/execution.js` `authorizeApproval` (Node), both loaded from temporary copies.
  - The real notebooks match the owner-pinned `AUTO_PLANS` entries `5401ee19…` and `e0982da7…`.
  - The primary checkpoint `3ea39773…` is untrusted because it has no notebook.
- **`stats.py`:** Bonferroni, Holm (proved equal to closed testing), BH and BY; n_eff from autocorrelation (Geyer/Bartlett) and from clusters (ICC design effect); Newey–West; block bootstrap; PSR, DSR and MinTRL. Every estimate is dual-implemented.
- **`walkforward.py`:** checks overlap, purge, embargo, ordering and hold-out reuse.
- **`claims.py`:** produces `data/rupaiyya_real/claims_audit_20261209.json`, deterministic and byte-checked by a test.
  - Verdicts: 6 REJECT and 1 INSUFFICIENT:
    - composite edge, OKX shadow, paper ledger, batch01 candidates, batch03 folds and the November pilot are REJECT;
    - the 21-candidate cohort is INSUFFICIENT.
  - Policy: α = 0.05, n_eff ≥ 100 and ≥ 90 days. The 90 days is Vincent's choice, not Rupaiyya's.
  - Regenerate with `python -m vincent.quant.research_integrity.claims`.

**Adversarial validation**
- `tests/test_quant_adversarial_integrity.py`, 14 tests, checks that these are refused:
  - a best-of-500 cherry-picked claim, a hidden trial count, and gross returns or omitted funding;
  - a tampered export (digest mismatch, so untrusted);
  - write and escape SQL;
  - a fabricated perfect track record;
  - relabelling to dodge the rules;
  - trading keys in the advisory payload.
- The probes found, and these commits fixed:
  - zero-variance and single-cluster tracks crashed the comparison (they are now UNTESTABLE);
  - malformed audit records raised a bare KeyError (they now raise a ValueError naming the field);
  - boolean sides were accepted.
- The advisory API's own adversarial tests are in `tests/test_quant_app_api_integration.py`: header injection, a huge `If-None-Match`, path traversal and report-path abuse.

**Outstanding blockers**
- **Rupaiyya fixes:** owned by the Rupaiyya agent. Vincent re-verifies them with the commands at the end of `RUPAIYYA_FIX_HANDOFF.md`.
- **Institutional book staleness:** the root cause needs Rupaiyya Actions access, which this session does not have.
- **GPU training:** not run, as instructed. The owner runs the V6 notebook manually through Termux.
- **Model intelligence:** no improvement is claimed. A claim would need independent evaluation on the held-out real test split after training.

**Resume instructions (Codex)**
1. `git checkout dev/quant-intelligence && git pull`.
2. Run `python -m pytest tests -q -p no:cacheprovider` (about 15 min on CPU, so do not use a 900 s timeout). The targeted suites run in under 1 min:
   - `tests/test_quant_{audit_rules,reconcile,track_comparison,research_integrity,research_audit,supervision_real,app_contract,app_api_integration,institutional,real_items,training_persistence,real_items_audit}.py`.
3. Refresh real data, read-only:
   - re-run `ingest.EXPORT_SQL_V1` and `reconcile.QUERIES` through the Supabase connector;
   - save the blob, its manifest and the result rows;
   - run `audit_rules.audit(...)`, `reconcile.evaluate(...)` and `scripts/compare_tracks_real.py`, after pointing it at the new export;
   - append to the track history.
4. After Rupaiyya ships fixes, follow "How Vincent re-verifies" in `RUPAIYYA_FIX_HANDOFF.md`.

## Real Rupaiyya data: supervision, defects, reconciliation, app contract, grounded items — 2026-12-09 (10:30–11:00 IST)
Tests: the full CPU suite (`pytest tests`) started at `b75fd5f`: **1,550 passed, 10 skipped**. The test files added after that point were run separately at `ea8795b`, with the supervision, real-data, contract, institutional, real-items and research-audit suites run together: 94 passed.
All Supabase access in this window was **read-only SELECTs** through the Supabase connector (project `tzdttlynhakorlvremwt`). There were no writes, no credentials and no Rupaiyya changes. Rupaiyya `main` is now `5cf084a`; it is one commit past the pinned `c896a58` and adds the institutional paper book. The paper simulator is unchanged.

**What the live database holds (public schema)**
- `rupaiyya_paper_*`: 1,088 plans, 311 decisions, 296 positions, 877 events and 232 outcomes, from a single user.
- `rupaiyya_documents` holds 31k JSON docs:
  - `paper_composite_{decisions,outcomes}`: 7,128 / 14,390;
  - `okx_5m_shadow_{features,decisions,outcomes}`: 936 / 8,403 / 616;
  - `paper_market_snapshots` (SPOT reference prices): 1,207;
  - `signals`: 206;
  - `app_state`: 15.
- `rupaiyya_institutional_paper_{book,ticks}`: 1 / 2 rows, with no positions yet.
- `user_settings`, `user_trades`, `manual_trades` and `price_alerts` are empty.

**Ingestion** — `vincent/quant/supervision/ingest.py`
- `EXPORT_SQL_V1` is one SELECT. It hashes `firebase_uid` *inside Postgres*, then returns a row count, an md5 and one `|` line per position.
- `load_export` checks that manifest, validates the fixed 33-field schema and deduplicates.
- `incremental()` diffs two exports and flags rewritten terminal rows.
- Exported: `data/rupaiyya_real/paper_export_20261209.txt` plus its manifest (296 rows, md5 `9e3e0726…`). The MCP result file was parsed directly with no transcription, and the md5 was verified locally.
- To refresh: run `EXPORT_SQL_V1` via the connector, save `blob` / `n` / `md5`, then `load_export_file`.

**Supervision on real data**
- Run: `supervise(load_export_file(...), cross_check=True)`.
- 1,271 figures, all dual-verified.
- All 232 stored outcomes reproduced exactly, and the replay through the pinned simulator matched 232/232.
- Portfolio: 232 trades, expectancy −0.3074 R (t = −3.86), total −71.3 R, win rate 33.2%, PF 0.498, max drawdown 74.5 R.
- Costs total 81.1 R, against a gross result of +9.8 R before costs.
- Stops fill on average 78.8 bps beyond the level (the stop distance is 60 bps). Fill rate 78.4%.

**CONFIRMED DEFECT** in Rupaiyya's paper simulator (pinned code, reproduced on live data; regression tests in `tests/test_quant_supervision_real.py`)
- `advance()` fills at the first fresh quote after arming without checking it against the plan levels.
- Result: 64/232 entries filled at or through the stop, and 47/232 at or through TP1.
- 24 exits are labelled against plan levels but have the opposite sign of P&L (profitable `sl` exits, losing `tp2` exits).
- Root-cause evidence: the median approval delay is 13.6 min for out-of-plan fills vs 6.7 min inside the plan. Expectancy is −0.43 R vs −0.20 R.
- Compounding cause: plans are published a median of 32 min after `decision_at`, but their entry is the decision-time reference price (83/83 exact where the decision still exists). So levels are stale before approval.
- Lineage gap: 1,005 of 1,088 plans no longer have their source decision document.
- Inside-plan trades are **still negative**, so the fill defect does not explain the losses.
- New checks: `entry_beyond_stop`, `entry_beyond_tp1`, `exit_label_sign_mismatch`.
- New recommendations: `EXECUTION-FILL-OUTSIDE-PLAN` (high) and `EXECUTION-EXIT-LABELS`.
- The fix belongs to Rupaiyya's owners (Rupaiyya is read-only to Vincent). Suggested fix: reject or expire a plan whose first fresh quote is beyond SL/TP1, and cap the approval delay.

**Evidence reconciliation** — `data/rupaiyya_real/reconciliation_20261209.json`
- `okx_5m_shadow_outcomes`:
  - 616/616 satisfy net = gross − 0.0021 and gross = side × price return;
  - fixed 55-min horizon, no funding;
  - mean gross −6.0 bps before costs.
- `paper_composite_outcomes`:
  - no look-ahead at entry: the entry bar is after the signal bar in 14,390/14,390 rows;
  - exit-bar arithmetic is exact;
  - the implied cost is not constant (0.19–0.32% per side);
  - **the whole sample is one 24 h window, replicated across 5 venues.** That is pseudo-replication: the effective n is about 1,800 decisions, and there is no out-of-sample period. Funding is omitted on 12/24 h horizons.

**Android contract** — `supervision/contract.py` + `supervision/app_api.py`; tests in `tests/test_quant_app_contract.py`
- `vincent.rupaiyya.advisory/v1` has these sections: meta, portfolio, signal_quality, execution_quality, risk_warnings and strategy_audit.
- `assert_advisory` forbids order, sizing, parameter and identity keys.
- Bearer token checked against the server-side `VINCENT_APP_TOKEN_SHA256` (constant time).
- `GET /v1/rupaiyya/advisory` returns 200, 304 (ETag), 401 or 503. Every write method returns 405.
- Responses use `private` caching and carry `X-Vincent-Stale`; a report is stale 15 min after its `as_of`.
- The router is **not mounted** in `api/index.py`, and nothing is deployed. It mirrors the GET-only, hashed-token design in Rupaiyya's `research/INSTITUTIONAL_PAPER_HANDOFF.md`.

**Grounded items** — `vincent/quant/training/real_examples.py`, `scripts/build_real_paper_items.py` → `data/quant/real_v1/`
- 436 items in total: 322 train / 44 validation / 70 test.
- Two kinds: `real.paper_realized_r` (4 dp) and `real.fill_vs_plan` (label).
- Only verified trades are used. The split is chronological with an embargo (14 trades dropped), and signal ids are disjoint across splits.
- Every item carries its provenance: the export md5, the signal, the stored values and the verifiers that checked it.
- The corpus verifier accepts every reference solution and rejects wrong answers.
- The label mix shifts over time (most BEYOND_STOP trades fall in train). Weight or stratify accordingly.

**GPU (item 6)**: already in V6 — 1,024-token block-diagonal packing (boolean 4D mask plus per-document positions), `sdpa`, CPU FP32 AdamW and the locked rank-64 spec (536,870,912 params), all in `training/v5_offload.py` and `scripts/build_quant_v6_notebook.py`. Nothing was executed. Next step: add `data/quant/real_v1` as a small, separately reported eval/finetune family, keeping its test split out of LR selection.

**Not done**
- Institutional book: `supervision/institutional.py` (tests in `tests/test_quant_institutional.py`) checks the ledger chain, the accounting identities (dual), the position, symbol and gross caps, the halt flags and staleness. On the live rows the ledger and identities are consistent. But the last commit was revision 1 at 04:28:47 UTC, and the book was **stale (~33 min) when read at 05:00 UTC**, so the 5-minute scheduler had not committed again. There are no positions yet, so P&L supervision of the book is still pending.
- `signals`, `okx_5m_shadow_decisions` and `paper_composite_decisions` are not reconciled with the paper plans.
- `rupaiyya-mcp` (read-only clone at `fe73963`) is an Auth0-protected MCP server over Databricks research artifacts. It has an Ed25519 owner-signed publishing flow (`lib/publishing.js`, `scripts/sign_published.py`) and mutations are disabled by default. Next: make Vincent's research audit verify the artifact digests and signatures before trusting their evidence. No code was reused yet.
- **Research audit (merged)**: `vincent/quant/research_audit.py` → `data/rupaiyya_real/research_audit_5cf084a.json`. Rebuild with `python -m vincent.quant.research_audit`; 34 tests.
  - Coverage: 7 pinned Rupaiyya files, 29 findings. Every finding quotes its line verbatim and was reviewed by hand: 23 confirmed, 6 downgraded or rejected as false positives.
  - Unreachable gate: `databricks/independent_archive_research.py:213` requires `markets >= 10` but only 3 symbols exist, so a "zero candidates" result is uninformative. Spot-checked by the coordinator.
  - Multiple testing with no correction: 144 configs (`independent_archive_research.py:28`); 402,523 hypotheses vs 763 kept, where about 20k false positives are expected at α = 0.05 (`SCALP_5M_HANDOFF.md:17`).
  - A 30-trade floor (`SCALP_5M_HANDOFF.md:34`).
  - Survivorship in symbol universes chosen today.
  - No funding on 3–12 h perpetual holds.
  - Reused holdouts, admitted in three files.
  - A mild look-ahead in signal eligibility (`scalp_5m_calibration.py:77`).
  - The weekly committee reports "ok" although its paper read failed with HTTP 401.
  - Clean: no leakage, no same-bar entries, no fills at OHLC extremes, and costs >= 21 bps round trip.

## Paper-trading supervision layer (advisory only) — `vincent/quant/supervision/`
What it is: Vincent reads a Rupaiyya paper-trading snapshot and gives a human operator structured recommendations. Every figure behind them is computed twice, independently. **It never places, cancels or amends orders, never approves or rejects plans, never edits scanner or simulator parameters, and never writes to Rupaiyya.** Reports always carry `boundary: advisory_only` and `automated_actions: []`, and every capability flag is false.

**Run it**
- `python scripts/supervise_rupaiyya.py SNAPSHOT.json [--cross-check] [--text]`
- `python scripts/supervise_rupaiyya.py --demo --text` (deterministic synthetic data)
- The JSON report goes to stdout and nothing is written. The exit code is 2 if any recommendation is critical.
- From Python: `vincent.quant.supervision.supervise(dict_or_Snapshot)`.

**Input**
- The input is JSON that an authorised person exported. It holds Supabase rows for `rupaiyya_paper_{plans,decisions,positions,events,outcomes}`, optional scanner_5m signals, optional `scanner_common_prices` quotes and optional per-symbol `returns_history`. The format is in the `snapshot.py` docstring.
- Vincent has no Supabase client and no credentials. Exporting real data needs the owner's authorisation.

**Modules**
- `snapshot.py`: read-only loader and validator.
  - It checks the constraints of the pinned migrations: sides, LONG/SHORT level order, expiry > creation, states, event keys, close reasons and the 30-slot cap.
  - Invalid, conflicting-duplicate and orphan rows are excluded and reported as `Issue`s; the loader does not raise.
  - Numbers are exact `Fraction`s; floats go through their repr, which matches the `numeric` column.
  - `firebase_uid` becomes a salted SHA-256 pseudonym `u_…`, so reports contain no account ids.
  - `verify_schema()` confirms that all 17 enforced rules still appear in the pinned blobs.
  - The 3 paper migrations were added to `rupaiyya_ref.PINNED` (blob SHAs at `c896a58`).
- `verify.py`:
  - `Figure` holds the value, its two implementations and an `agree` flag.
  - `from_variant` reuses the task-family `Variant.solve`/`alt` together with `core.agree`.
  - `dual` pairs an exact primary with an independent second implementation (exact, or float within a 1e-9 relative tolerance).
- `execution.py`: checks each position's lifecycle against the pinned simulator semantics.
  - Lifecycle: state ↔ event set, monotone times, entry after arming and before expiry.
  - Fills: `quote_at`, ≥3 venues, `FIRST_FRESH_OBSERVED_QUOTE`, TP1 = 0.5, pinned cost rates, the exit event consistent with `exit_event`, and the outcome's reason and time.
  - Realized R and net % are recomputed exactly in closed form, and again with an independent per-leg float ledger. Both are compared with the stored 8-dp values (band 1e-8).
  - It also measures entry slippage, stop/TP2 gaps, arming-to-fill latency and fill rate.
  - `cross_check=True` replays closed trades through the ACTUAL pinned `paper_trade_simulator.returns` in the sandboxed `rupaiyya_ref` subprocess.
- `exposure.py`: covers live (armed/open) positions in equal-notional units and in R.
  - Risk-to-stop uses the simulator's returns at the SL level, including costs and banked TP1. Unrealised P&L is taken at a *fresh* mark (the simulator's own quote rule).
  - It reports gross/net units, long share, per-symbol share and HHI, and per-user slot use against the 30-slot cap.
  - It flags blind positions (open with no fresh quote, so stops go unchecked), overdue positions and pending exits.
  - Correlation clusters: exact Pearson with a 50-digit sqrt, checked against `statistics.correlation`, then single linkage at ρ ≥ 0.7.
- `attribution.py`: uses only verified closed trades.
  - Groups by symbol, side, source_mode, close_reason and tp1_hit.
  - Per group: trades, total R, expectancy, cost R, win rate (`RiskWinRate`) and profit factor (`RiskProfitFactor`).
  - Portfolio: drawdown in R (running peak vs O(n²)) and in % (`RiskMaxDrawdown`), per-trade Sharpe and Sortino (`RiskSharpe`/`RiskSortino`), VaR/ES at 95% (`RiskVaR`/`RiskES`) and the t-stat of mean R.
  - Sum-of-parts identities are checked exactly. Fewer than 30 trades means the figures are descriptive only.
- `anomaly.py`:
  - Modified-z (MAD) outliers on R, slippage, stop gaps and latency.
  - Recent-vs-baseline drift z.
  - Losing-streak p-value: an exact run-length DP vs the classical float recurrence, also verified by brute-force enumeration in the tests.
  - Signal and plan consistency with the pinned scanner thresholds and level percentages.
- `report.py`: `supervise()` and `render_text()`.
  - Recommendations cover integrity, execution, monitoring, exposure, performance and anomalies, with a severity, the figures cited as evidence, refs and owner = human.
  - A recommendation is `withheld_unverified` if any figure it cites disagrees, and a critical `VERIFICATION-MISMATCH` is raised.
  - Strategy questions are routed to Rupaiyya's research workstream, so Vincent does not duplicate strategy discovery or backtesting.
  - The review thresholds are in `POLICY`.
- `synthetic.py`: deterministic fixtures. Fake uids; stored outcomes use the same float arithmetic as the simulator.

**Tests** — `tests/test_quant_supervision.py`, 37 tests. Full CPU suite (`pytest tests`, ~15 min) after this work: **1,531 passed, 10 skipped** (1,494 before + 37).
- Boundary: no orders or parameters in the recommendations, and no network/subprocess/write imports in the package.
- Runs with sockets patched to fail; inputs are not mutated; uids are pseudonymised.
- Every figure agrees; a forced mismatch withholds its recommendation.
- The pinned replay gives 40/40 matches, and `exit_event` matches the pinned code over a 188-case price grid.
- Detected tampering: stored returns, entry, fill assumption, venues, TP1 fraction, cost rates, exit price and outcome reason. Malformed details do not abort the audit.
- Also covered: slot cap, risk-to-stop semantics, pending exits and overdue positions, Variant reuse and attribution identities, run-probability DP vs enumeration, drift/streak/outlier flags, signal consistency and the CLI.

**Not done / next**
- No real Rupaiyya export has been supervised yet. That needs an authorised export.
- Thresholds in `POLICY` are review heuristics, not calibrated.
- Correlation needs `returns_history` in the snapshot; Vincent fetches no market data.

## Claude continuation on dev/quant-intelligence (from `947d600`) — CPU only, nothing launched
Owner mandate: Vincent is exclusively trading-specialized for Rupaiyya. No GPU, paid API, Databricks jobs, Rupaiyya changes or main merge. Full suite (`pytest tests`) at `2fd2ec7`: **1,494 passed, 10 skipped** (opt-in stress tests; 1,504 collected vs 1,492 at `08d0f16`).

**Corpus** — `vincent/quant/tasks/` + `data/quant/corpus_v1` (19 MB; regen: `python -m vincent.quant.tasks.corpus build --out data/quant/corpus_v1 --train 30000 --validation 2000 --test 2000 --seed quant-corpus-v1`).
- Families: funding, pnl, sizing, margin, micro, risk, research, scanner — 8 families, 50 variants.
- Answers come from exact solvers (fractions/Decimal), each cross-checked by an independent second implementation.
- Scanner and paper-simulator items were replayed through the ACTUAL pinned Rupaiyya functions (`c896a58`) with no network and no writes: 3,875 checked, 0 mismatches.
- Splits: 29,990 train / 2,000 validation / 2,000 test.
- Verifier pass rate is 100% on every split, and 12 reward-hack probes are rejected at a rate of 1.0. These include V5's malformed orphan `</think>`, sign errors and ×10 errors.
- Answer contract: worked steps, then `ANSWER: <value>`.
- Leakage controls:
  - test-only sub-families: funding.carry_net, micro.microprice, pnl.breakeven_exit, research.holm, risk.sortino, scanner.window_validity, sizing.liq_entry_mm;
  - parameter bands per split, disjoint templates, an 8-gram guard, and a guard for the pilot notebook's holdout.
- About 1.53M assistant tokens, roughly 1,000× V5. Card: `data/quant/corpus_v1/CARD.md`.
- Limitation: templated synthetic text, so it does not show real-market competence.
- Seed rows: 30 source-grounded rows re-verified in `data/quant/rupaiyya_seed_v1/verification_v1.json` (16 source-consistent, 14 not checkable offline). **0 approved**; human review is still required.

**Evaluation** — `vincent/quant/evaluation/`.
- Frozen sets, read-only and hash-checked: `data/quant/eval/frozen_test_v1` (480 items, 60 per family) and `frozen_validation_v1` (240). Both are contamination-clean against corpus_v1 train and disjoint from each other.
- Holdout axes: family, variant, template, parameter range and time.
- Scoring is refused unless a contamination check passed.
- Per-family Wilson CIs, error classes, eval loss and calibration.
- CLI: `python -m vincent.quant.evaluation {build-sets,contamination,run,gate,compare}`.
- Promotion gate `gates.py` passes only if all of these hold:
  - McNemar p<0.05 AND bootstrap lower bound >0, with n≥40;
  - no family regression;
  - eval loss not up;
  - format errors not up;
  - funding and risk present and non-regressing;
  - contamination passed;
  - the selection log proves the test set was not used;
  - the evidence comes from executed checks only.
- V5 and the 8B pilot both FAIL the gate (regression fixtures).
- `notebook_api.record_replies` / `evaluate_candidate` are the notebook entry point: record replies, then replay-score them.

**Training** — `vincent/quant/training/` + `configs/quant_a10g_32b_rank64.yaml`.
- Locked A10G spec covering rank 64, 448 targets, 536,870,912 parameters, NF4/BF16, disk FP32 endpoints, CPU AdamW and the 0.90 guard. Any silent change is refused.
- V5 diagnosis: low base loss, constant 1e-4 with no warmup, 2.7e-6 tokens per parameter.
- Small-data guard: refuses below 53,688 tokens for 32B.
- LR: warmup + cosine, grid 1e-5 / 2e-5 / 5e-5 (default 2e-5).
- Early stopping on validation only. `selection_log.json` uses the gate schema, and the gate refuses `test_accessed`.
- Curriculum: easy→hard, family-balanced, with replay.
- Persistent sharded checkpoints, streamed in 2 MiB chunks, written atomically with hashes and lineage. Corrupt checkpoints fall back to the previous one; resume is bit-identical on CPU. Volumes/DBFS paths are supported.
- Long-context harness for 1024→2048→4096. ESTIMATE: a full 1024-token step is borderline at 19.7–22.0 GiB against the 19.85 GiB guard, 2048 exceeds the guard, and 4096 exceeds the device. Measure a full-length 1024 step first.
- Run manifest; `python -m vincent.quant.training plan`.

**V6 owner notebook (self-contained, no pasting)**: `notebooks/vincent_quant_32b_a10_v6_quality.ipynb`.
- Built by `scripts/build_quant_v6_notebook.py` (`--check` detects a stale copy). `RUN=no` by default.
- One Run All performs four stages.
  1. **1024-token stress test**:
     - `STRESS_STEPS` full optimizer steps on an exactly 1024-token packed sequence, then one evaluation forward;
     - the peak reserved VRAM is checked against 0.90;
     - the adapter is reloaded from the initial checkpoint and the reset is verified.
  2. **LR grid** (`LR_GRID` 1e-5,2e-5,5e-5):
     - every candidate starts from the same initial adapter, with a fresh CPU AdamW and warmup + cosine;
     - conversations are packed block-diagonally into ≤1024-token sequences (4D mask plus per-document positions, so there is no cross-conversation attention or loss);
     - early stopping uses validation loss only.
  3. **Selection on validation only**: lowest best validation loss across all candidates (ties go to the smaller LR), with step 0 (the base) as a candidate. `selection_log.json` adds an `lr_selection` decision, and `test_accessed` comes from the split guard.
  4. **Frozen-test gate, once**: replies plus reference-solution losses for the selected adapter and for the base (`disable_adapter`) on `frozen_test_v1`, then `evaluate_candidate`. `quality_gate/test_evaluation_lock.json` refuses a test evaluation of a different selection in the same destination.
- `RESUME=yes` reuses finished candidates (`grid_state.json`) and already-recorded test replies and losses. An unfinished candidate restarts from the initial adapter.
- Data defaults come from the repo: corpus_v1 train/validation, with family-balanced subsets `TRAIN_ROWS`=1200 and `VAL_ROWS`=96, and frozen_test_v1.
- Owner setup:
  - a Databricks Repo of `dev/quant-intelligence` as `REPO_ROOT`;
  - `CKPT_DEST` set to a Volume;
  - `LICENSE_ACK` filled in;
  - optionally `STAGES=stress` first.
- **V5 offload code**: `vincent/quant/training/v5_offload.py`.
  - The V5 notebook is now committed as `notebooks/vincent_quant_32b_a10_v5_all_remaining.ipynb` (sha256 `35701b81…`).
  - Its 7 functions (`estimate_cgroup_headroom`, `host_memory`, `write_frozen_fp32`, `attach_frozen_endpoint_routes`, `assistant_causal_loss`, `install_gradient_offload`, `summarize_gradients`) are copied character-for-character. `verbatim_check()` proves this in tests and in the notebook's spec cell.
  - `V5OffloadRuntime` re-expresses `quant_pilot` as the `v5_*` interface:
    - `v5_load_model`: V5 NF4/BF16 load → disk FP32 endpoints → `prepare_model_for_kbit_training` → LoRA r64/α128 all-linear → CPU routes;
    - `v5_make_optimizer`: CPU FP32 masters + AdamW(0.9, 0.999);
    - `v5_train_step`: gradient-offload hooks, clip 1.0, master→GPU copy-back with V5's checks;
    - `v5_eval_loss`;
    - `v5_generate`: KV-cache greedy decoding;
    - `v5_load_tokenizer` and `v5_optimizer_param_keys`.
  - Differences from V5 (explicit):
    - LR, weight decay and dropout come from V6;
    - an optional block-packing mask;
    - over-time generations are truncated and counted;
    - no-grad forwards may use up to 2048 tokens. Training stays at ≤1024.
- CPU tests (`tests/test_quant_v5_offload.py`, tiny Qwen3):
  - the offload train step equals plain PEFT training (losses and parameters);
  - packed loss equals separate conversations;
  - KV-cache greedy decoding equals HF `generate`;
  - checkpoint round-trip with the CPU masters works.
- `tests/test_quant_training.py` runs the whole notebook on CPU, replacing ONLY the hardware cell and the GPU load. It covers small-data refusal, the stress stage, the refusal to overwrite, the grid, selection, the gate, resume, lock tampering and config drift.
- `notebook_api.record_losses` / `reference_messages`: the gate's eval-loss check needs per-item reference losses for both arms.
- **The GPU path is still unexecuted**: the NF4 load, the 1024 peak and the 4D mask under sdpa/bnb have NOT been run. Unmeasured estimates: ~10–30 s per 1024-token step; ~200 steps per candidate; a gate of 960 generations takes hours.

**Databricks HTTP 403** — fixed in code at `819489b`; production is unchanged and the root cause has NOT been observed.
- `vincent/providers/`: token and host hygiene, OAuth M2M with refresh, 401/403 classification, an authorization circuit breaker, and routing that falls through to already-configured fallbacks.
- `GET /api/diagnostics/providers?probe=true` (API key required, free management GETs only) and `scripts/provider_diagnostics.py` (invoke needs `--allow-paid-inference`).
- Owner steps are in `docs/runbooks/databricks_403.md`: `vercel env pull` → `--probe` → probe a Preview deploy before any production merge.

**General infrastructure**: preserved on `claude/admiring-hypatia-iloc4j` at `1cfaf33`. It contains strict verify_math, the seccomp allow-list, stdin-only hidden inputs, Ed25519 per-purpose keys, serving hot-reload/killable workers, the long-horizon agent, experience lineage and corpus v2 WIP. **Merged into this branch** after a combined full-suite run of 1,513 passed.

**Next**:
1. Owner: run the 403 diagnostics.
2. Owner: review and approve seed rows, or more source-grounded rows.
3. Owner (authorized GPU): import V6 and run with `STAGES=stress` first. If it reports `STRESS_PASSED`, run `STAGES=all` with `RESUME=yes` into the same `CKPT_DEST` (repeat on time-out). If the stress test fails at 1024, retry with `LORA_DROPOUT=0` before changing anything else. Do not promote unless the gate says `promotable`.

## V5 full 32B A10G training feasibility passed — 2026-12-09

Owner V5 report ALL_TESTS_COMPLETED in 9.29 min. Pinned Qwen3-32B, NF4/BF16, rank64, 448 targets, 536,870,912 trainable parameters; 896 finite gradient tensors, 24 CPU AdamW updates, 1,444 input tokens, 19.225 GiB peak training reserved (21.664 GiB transient load peak), 2,147,605,960-byte PEFT safetensors checkpoint saved and reload verified but temporary only (deleted/not persisted). Normalized report: runs/gpu_smoke/quant_32b_a10_v5_all_20261209.json. No adapter to resume. All 32B logical base parameters retained. V5 was owner executed; assistant did not reproduce GPU results.

Quality gate NOT passed: same-family synthetic holdout 6/8 -> 6/8, mean loss 0.097137 -> 0.253913. Funding both strict failures; one answer numerically corrected but malformed, other wrong by factor ten. Do not claim training improved intelligence. Only short actual inputs, 1024 is a limit not demonstrated full-length workload; RTX comparison still unverified. No real market data consumed or promotion. Next prioritize source-grounded dataset approval/expansion and independent temporal/family benchmarks, LR/early stopping based on validation distinct from final test, longer-context stress validation, persistent candidate adapters for approved future runs. Preserve A10G execution configuration and no duplicate Rupaiyya operational research. No GPU jobs authorized or launched here.


## V3 adapter pass and V4 backward notebook — 2026-12-09
Owner V3 run completed full Qwen3-32B rank64 initialization, 536,870,912 trainable parameters across 448 targets, 19.225 GiB peak reserved, 5.27 min. Both FP32 endpoint file readbacks verified. No forward/backward with mapped endpoints, optimizer update or RTX comparison yet. Report: runs/gpu_smoke/quant_32b_a10_disk_v3_adapter_pass.json.
Local attachment Vincent_32B_A10G_DISK_ADAPTER_V4_BACKWARD.ipynb SHA256 087b83c6081269d50828c6df029182cf31b56aeeba817408a854e559bd2884f4 adds explicit release of final parameter loop reference (possible retained head tensor), CPU frozen endpoint forward routes, differentiable transfer to GPU and CPU, assistant-only causal cross entropy, and per-parameter completed gradient offload to CPU. All original rank/targets, dataset SHA, optimizer plan and sequence limit retained. Locally compiled code cells, nbformat validated, tiny CPU mapped endpoint and gradient equality tests plus independent causal loss check passed. GPU V4 untested; no optimizer update or adapter saved. Run TEST_STAGE=backward, automatically runs forward first. The CPU arithmetic and gradient offload may produce differences versus GPU reference; parity unverified. Attachment not pushed. No GPU run by assistant.


## V2 disk initialization blocked by raw cgroup accounting
Owner V2 log confirms all 32B loaded and inference passes; pre-load cgroup headroom 44.52 GiB, after inference raw headroom 32 KiB but inactive file cache 41.48 GiB, host MemAvailable ~50.54 GiB. No transfer began. Normalized report runs/gpu_smoke/quant_32b_a10_disk_v2_cache_blocker.json. Local artifact Vincent_32B_A10G_DISK_ADAPTER_V3_CACHE_AWARE.ipynb SHA256 6fe2e8a7b5b51d9938ccad64f2a4710a89913fd2e3117c7fd2fa05f977b9fb1d adds capped 50% inactive-file cache credit, min across host availability and cgroup limits, 512 MiB estimated reserve and unchanged 2 MiB transfer chunks. Reported snapshot yields 20.74 GiB estimated headroom, not guaranteed reclaim. Local tests: Python compile excluding pip magic, nbformat validate, original dataset SHA, reported snapshot and edge-case arithmetic, local memory diagnostic, small BF16-to-FP32 disk write/readback equality and low-headroom rejection. No GPU execution or notebook push; artifact delivered as direct attachment. Next run V3 TEST_STAGE=adapter; no training or RTX parity claims. No global cache eviction or cgroup writes.


## 32B rank64 adapter blockers — 2026-12-08
Owner GPU-only adapter preparation OOM requesting 2.90 GiB. Subsequent CPU-offload notebook stopped before offload: conservative host headroom 0.1013 GiB vs 5.7959 GiB FP32 endpoints (1,555,824,640 frozen parameters). Full 32B loading and inference continued to pass. See runs/gpu_smoke/quant_32b_a10_adapter_blockers_20261208.json. Next local artifact vincent_quant_32b_a10_disk_adapter.ipynb uses bounded 2 MiB FP32 disk writes with SHA-256 readback and private mmap for frozen endpoints; small CPU tensor readback and low-headroom guard passed, syntax/notebook format and original dataset hash validated. Local notebook not yet pushed. Only adapter initialization permitted; no mapped forward/backward, optimizer, training or RTX equivalence claim. Owner to run TEST_STAGE=adapter; ram stage optional diagnostic. No GPU launched by assistant.


## Full 32B A10G inference passed — 2026-12-08

Owner ran revised notebook, TEST_STAGE=inference, STAGE_COMPLETED, 4.35 min. All 32,762,123,264 logical parameters on CUDA. Transient loading reservation 21.664 GiB; cache release lowered reservation to 18.766 GiB and total device usage to 19.082 GiB below 19.854 GiB threshold. Raw NF4 generation matched one synthetic answer (132); inference peak reserved 18.785 GiB, free 2.958 GiB. No CPU offload. Normalized report `runs/gpu_smoke/quant_32b_a10_inference_20261208.json`. This validates one generation path, not broad reasoning or training. Next TEST_STAGE=adapter using unchanged recipe (all-linear rank64, BF16 NF4 base, PEFT preparation); likely memory bottleneck due to nonquantized parameter upcasting and adapters. If blocked, measure and design recipe-preserving CPU offload separately. No automatic rank reduction, no RTX equivalence claim. No assistant GPU run or production change.


## 32B A10G load result and cache policy correction — 2026-12-08

Owner run loaded all 32,762,123,264 logical parameters on CUDA, 31,205,621,760 quantized; load integrity passed but memory gate failed (17.934 GiB allocated, 21.664 GiB reserved/peak, 0.080 GiB device free; 22.06 GiB total, 90% threshold). Normalized owner report `runs/gpu_smoke/quant_32b_a10_load_20261208.json`; inference/training untested.

Notebook commit e608e9b retains transient loading peak, releases unused allocator cache and verifies both current reserved and total device usage against unchanged 90% limit before resetting peak counters for later-stage tests. The transient load phase exceeded the limit and is explicitly reported; this changes the load-phase guard semantics, not the model or training recipe. Subsequent inference/training peak guard remains unchanged. A loading OOM is still possible. No GPU rerun by assistant. Next owner test TEST_STAGE=inference using updated notebook; repeats full load and only proceeds if steady state passes. If blocked, design recipe-preserving offload separately, no rank or precision reduction. RTX equivalence remains unverified.


## A10G-only 32B staged feasibility — owner direction (2026-12-08)

Owner reports RTX PRO 6000 unavailable, expects A10G as recurring GPU, wants full 32B and recipe-matched results, not smaller model substitution. Added `notebooks/vincent_quant_32b_a10_staged.ipynb` (commit 1536271): selected stage load -> inference -> adapter -> backward -> optimizer -> pilot. Independent runs repeat prerequisites with pinned model, NF4/BF16, all-linear rank64, sequence limit1024, original 24-step synthetic curriculum, original AdamW/lr and seeds. Load compares logical shapes to empty-weight model and checks 32,762,123,264 logical parameters, quantized count, GPU placement and memory. Inference is preliminary raw NF4, not recipe-matched baseline. No CPU offload or silent rank/length/optimizer fallback. If memory blocks a stage, investigate equivalent offloading separately; splitting stages does not reduce memory within each stage. Notebook JSON and stage references inspected; no Python execution/GPU validation yet. Initial test TEST_STAGE=load; owner manually runs. No adapter saved, no real data used, no RTX comparison, no guarantee of equivalence. No jobs launched or production changes.


## Owner GPU pilot result — 2026-12-08

Trading-specific notebook ran successfully on A10G, pinned Qwen3-8B, 24 assistant-only QLoRA steps, rank16, sequence limit512, 43,646,976 trainable parameters, 100.44 tokens/s, peak reserved 11.26 GiB, total 1.66 min. Owner report archived as `runs/gpu_smoke/quant_pilot_8b_a10_20261208.json` (normalized summary, not independently reproduced). Initial TARGET=32b correctly refused A10G before model load. Holdout 1/8 -> 4/8 exact; loss 2.978 -> 0.6713. Three paired gains, zero regressions, exact two-sided McNemar p=0.25. Risk sizing and baseline comparison improved; net return and funding both remained 0/2. Small same-family synthetic set and strict integer format; no generated outputs logged, so mathematical errors cannot be distinguished from formatting failures. No adapter saved, no real data trained, 32B/Blackwell still unvalidated. Do not promote.

Next: improve benchmark diagnostics (raw bounded outputs, format vs numerical error, signed arithmetic, explicit assumptions), balanced quantitative tasks and larger disjoint family/temporal holdouts; expand and verify actual source-grounded corpus. Reuse A10G for an authorized 8B trading development pilot; keep 32B primary target. Do not launch GPU or duplicate Rupaiyya research in this chat. No production change.


## Trading-specific GPU and SFT preparation — 2026-12-08

Owner requested replacing general-purpose training with trading-specific training before the next GPU session. Preserve hardware/NF4 compatibility checks; perform them before any GPU weight updates. New `notebooks/vincent_quant_gpu_pilot.ipynb` defaults to pinned Qwen3-32B on RTX PRO 6000 Blackwell, with explicit optional TARGET=8b on A10G. It includes a 32-example synthetic quantitative pool, 24 adapter steps, 8 unseen-number holdout items, baseline and post-training exact-match accuracy and loss, assistant-only masking, cooperative budget/VRAM guards, and consolidated result. No adapter persistence, actual market data, backtests or promotion. The holdout overlaps task families, so this is only feasibility testing. Notebook JSON inspected and generator number-key uniqueness locally checked; full notebook and GPU paths have not been run. No model downloads or compute launched.

New `configs/quant_sft_plan.yaml` is planning metadata, not executable config. SFT first; defer RFT/GRPO until real SFT gains and reward verification. Existing 30 source-grounded draft examples passed structural checks (see preflight_report.json); zero are approved, so full historical-data fine-tuning remains blocked. Next: expand and verify source-grounded labels, capture immutable hashes and rights, establish temporal/strategy-family holdout and independent evaluator, then adapt the existing staged QLoRA code to load the approved quant corpus and persist candidate adapter with manifest. Maintain no research execution or changes in Rupaiyya. Actual backtesting is delegated to the owner's separate workstream. Do not treat synthetic pilot accuracy as strategy performance.


## Candle archive scale verified from existing manifest — 2026-12-08

Owner corrected the prior estimate to 2.5 billion, not million. Read-only secondary Databricks artifact `exports/candle_store_v1/manifest.json` reports 2,535,466,230 raw rows, 2,467,449,949 key groups, 68,016,281 extra rows, 75,112 conflict keys and 2,467,374,837 clean keys. Independently summed all 45 COMPLETE partition counts; they exactly match manifest totals. Snapshot summary with per-venue, timeframe and market-type counts and pinned table versions is in `data/quant/rupaiyya_seed_v1/candle_manifest_summary.json`. This verifies manifest arithmetic, not the underlying rows. Manifest explicitly excludes hourly/legacy sources and notes pending gap, freshness and contract identity checks. Do not count mirrored copies as independent data, or treat clean keys as ready-to-train labels. No raw rows fetched or compute jobs run.

Owner delegates Vincent's training preparation here and continues actual Rupaiyya research/action separately. Work exclusively on training corpus, data provenance, temporal/family holdouts and model integration; do not duplicate operational research or modify Rupaiyya. Preserve all data in Databricks. Model weights remain unchanged; GPU and larger bounded private export access remain prerequisites for actual training. Correct the older 2.5-million estimate wherever it appears in training plans.


## Databricks training source roles — owner clarification (2026-12-08)

The owner identifies primary Databricks as the source of backtest validation and audit files, and secondary Databricks as the source of parameter engines and large historical market datasets. Both accounts may be read for Vincent training preparation. The corrected owner estimate is ~2.5 billion; see the reconciled candle manifest section above for the exact archived counts and limitations.

Use primary research outcomes to create evidence-based reasoning and failure-analysis supervision. Use secondary engines to teach strategy definitions, parameter semantics and reproducible quantitative methods. Use timestamped OHLCV, funding and flow records for bounded numerical features, point-in-time reasoning examples and specialized time-series experiments only after separate compute approval. Do not dump raw candles into language-model SFT. Keep dynamic market and backend facts in retrieval, immutable artifact references and read-only tool interfaces. Hold out whole strategy families and future time periods with purging/embargo where needed. No duplicate backtests, strategy discovery, production audits, live changes or Databricks jobs in this workstream. Existing connector access remains limited to approved artifact directories/JSON; larger files and table rows require a reviewed bounded private export path. Do not expose data through public Rupaiyya issues/logs. No weights trained yet.


## Owner scope clarification — training only (2026-12-08)

Rupaiyya research, strategy discovery, backtesting and operational audits are handled separately by the owner in another chat. Vincent's workstream must consume existing results and code read-only to develop the trading-specialized model, not duplicate those activities. Do not run scanner audits against production, launch research, alter Rupaiyya, or trigger jobs. Existing auditor remains an offline learning/verification utility.

- Inspected main Rupaiyya repository file/workflow listings and selected scanner_5m, scanner_1h, signal_store, paper_trade_simulator, scalp_5m and scanner_1h workflow source. Read five existing approved secondary Databricks JSON artifacts. Primary exports listing empty; secondary exports available. Connector only exposes approved directory listings and JSON reads up to 192 KiB; arbitrary catalog/table/Parquet access not available.
- Created `data/quant/rupaiyya_seed_v1/draft.jsonl` (22 instruction drafts, 11 source artifacts) and README. GitHub source blobs pinned, Databricks artifact paths and retrieval date recorded. All rows explicitly non-trainable pending human source/rights and answer verification; no weights updated. Do not bypass license gates. No private keys, raw candle records or full source code copied.
- Next: build a reproducible approved-source ingestion and verification pipeline, source-family and chronological train/eval separation, deduplication/contamination gates, versioned retrieval for changing backend facts, and targeted SFT of the approved corpus once GPU availability and authorization permit. Benchmark model ability using held-out reasoning cases; no claim of model intelligence improvement from ingestion alone.
- Keep the training pipeline in Vincent, with a read-only integration contract for Rupaiyya. No upstream changes or compute jobs. Previous local test claim for the scanner auditor is not independently rerun during this session.


## Trading specialization — ChatGPT continuation (2026-12-08)

Owner decision: Vincent's primary objective is now quantitative trading research, operational auditing and evidence-driven improvement for Rupaiyya. Preserve the general reasoning/coding/memory/serving infrastructure; stop spending effort on general-purpose benchmark expansion unless it directly serves this objective.

- New branch `dev/quant-intelligence`, based on Claude's latest pushed `01e809c53d9eff005abbb4439dee6f50059b0dfd` (10 commits beyond `3257437`). The older 1,079-test result is reported, not independently rerun for the newer head; no push workflow run was returned for that head. Claude's remote WIP branches have not been reconciled; inspect them before cherry-picking unfinished work. Preserve all existing branches.
- Initial implementation `vincent/quant/scanner_audit.py` and `tests/test_quant_scanner_audit.py`: seven targeted local Python unittest cases passed in an isolated checkout of the new files; full repository regression not run. Read-only audit of actual SCANNER_5M_EVIDENCE schema, validates configuration and closed-bar timestamps, deduplicates, quarantines contradictions, separates missing observations from rejected signals. Never authorizes promotion. No actual production log ingestion yet.
- Rupaiyya source of truth: `ahmednabeelshah/Rupaiyya`, `scanner_5m.py`, `research/SCALP_5M_HANDOFF.md`. The handoff reports November retrospective original 5m PF 0.066408 and selected PF 0.063214 at 20 bps/side; neither passed. The 17 frozen KuCoin spot configurations are research-only, not substitutes for Binance perpetual contracts. Do not loosen thresholds just to generate signals.
- Owner-provided A10G 0.6B smoke report: PASS, 30 steps, 1,992.1 tokens/s, 67.6 BF16 TFLOPS, 3.7 GiB peak allocated, 4.25 GiB reserved, sm_86, NF4 relative error 0.00321. Repeated-batch loss decrease is not evidence of intelligence. Blackwell/8B/32B unvalidated. Separate `dev/a10-smoke-test` notebooks exist and are already present among Claude's latest changed files. License registry approvals remain human-only.
- Next work in order: (1) read-only adapter for authenticated scanner evidence and paired RESULT records, coverage by explicit symbol schedule/config, provenance hashes and mode segregation; (2) verified backtest and data-leakage audit, point-in-time data, identity/venue/funding/slippage/cost assumptions, freeze and forward holdout; (3) quantitative training corpus from reproducible research cases, including rejected strategies and corrections, exact checked labels, no live/private secrets or unapproved teacher outputs; (4) benchmark base vs adapted model on chronology-separated, family-separated audit/research tasks; (5) integrate existing agent/verification/memory only after offline validation. Research proposals remain paper-only, require independent evidence and human approval for promotion. Do not use raw market price prediction as the primary fine-tuning target.
- No production changes, real trades, GPU/paid API/Databricks jobs, or main merge. Respect existing Rupaiyya signed approvals and compute policies. No license approval edits. Keep incremental commits and this HANDOFF current. Full regression and actual log ingestion are next validation steps.


## ChatGPT continuation after Claude independent review

- Fast-forwarded `dev/verified-coding-agent` from `fce314f` to Claude's `e5667d2` (18 additional commits; no divergence). Claude reported 690 passed and 9 opt-in stress tests skipped locally, including genuine sandbox execution.
- New code through `ecca366` (full CI pending): single-file editor now rejects a dirty target or an already staged index before model invocation and immediately before applying a verified patch. Staging errors fail closed. Intended for exclusive operator checkout.
- Databricks coding dataset preparation now reports malformed JSON, invalid fields/encoding and overlong rows by line number, continues processing valid rows, and blocks training readiness if any invalid row exists. Oversized rows are drained in bounded chunks; raw malformed content is not included in diagnostics.
- Added three regressions for existing staged changes, staging during verification, and malformed rows alongside valid train/holdout examples. No paid provider calls, Databricks jobs, GPU execution or production merge.
- Next priorities: ensure package tests cannot be forged by candidate code; integrate workspace editor into the serving API; persist quotas and approval-token consumption across restarts; add stronger sandbox syscall isolation; run a real served model only with owner authorization. License verification and actual training remain open.

## Claude window 7 (from `f592edb`): Phases 0-9 extended mandate, CPU only, NOTHING launched
Five parallel workstreams merged into `claude/admiring-hypatia-iloc4j`. No GPU, paid API, downloads, Databricks jobs; `verified_on` still null (A0/A1 still pending, no `runs/gpu_smoke` results yet).
- **Data (Phase 1)**: `vincent/datafactory/corpus/` + `data/corpus/v1` (10,306 train / 1,304 eval, 14 families, 100% verifier pass, every item rejects 9 reward-hack replies). Fixed 2 eval leaks in generators (sum-divisors n=360 verbatim; `balanced` code family). Eval guard (hash / >=50% 8-gram / sudoku solution) wired into train_guard and databricks_bench prep. Audit: `docs/results/data_audit.json`. Known: `verifiers.verify_math` is reward-hackable (corpus uses strict checker instead).
- **Serving (Phases 2+7)**: reasoning (multi-sample + early stop, operator-only verifiers, self-correction, confidence) inside `/v1/chat/completions` via `vincent` field; all internal tokens reserved+settled. Robustness: OpenAI error shape, n/max_tokens/length, 413 body limits, request deadline 504, admission 429+Retry-After (`VINCENT_MAX_CONCURRENCY`=16, per key 4), disconnect cancellation settles quota. Gap: no registry hot-reload; blocking backend call cannot be interrupted.
- **Coding agent (Phase 3)**: symbol index + BM25/call-graph retrieval (`docs/results/repo_tasks*.json`, locate recall@3 0.94-1.0 on fixtures), realistic repo task suite (26/26 reference/bad patches behave as expected in real sandbox), workspace rollback/interrupt, parent-dir symlink TOCTOU fixed (fd-walked O_NOFOLLOW writes), workspace oracles in independent verifier. Editors use scripted replies (no model).
- **Self-improvement (Phase 4)**: hash-chained lineage ledger (`vincent/improve/lineage.py`); registry promotion REQUIRES lineage; verified rollback; LLM-judge score guard; failure taxonomy; experience-store free-text injection via recomputed hash fixed. Gap: `promote_experience` writes no lineage.
- **Memory (Phase 5)**: `vincent/memory/hierarchy.py` trust/verified supersession; synthetic benchmark `docs/results/memory_longctx.json` (contradiction 0.40->1.00, multi-hop 0->1.00, 8-source poisoning 0->1.00; +25% heap).
- **Training pipeline (Phase 6)**: HFCodec single EOS + explicit overflow, token-weighted grad accumulation, RNG/config-hash/sha256 in checkpoints, fsync + atomic DONE, GRPO resume restores sampler state, contamination guard in jobs + run_staged, lock-file template (`vincent/training/lockfile.py`). Agent was cut off by usage limit before its final report; commits were complete and pass the suite.
- Next: owner A0/A1; then real eval of base Qwen3-32B with `scripts/compare_before_after.py`, SFT on `data/corpus/v1` export (`python -m vincent.datafactory.corpus.export`), approval A2+.

## Claude window 6 (from `cb9c2f8`): A0/A1 prepared for MANUAL execution by the owner

- **`dev/verified-coding-agent` fast-forwarded to this branch's head** (owner-authorised), so the two branches are identical.
- **A0 (licence approval):** `docs/runbooks/A0_A1_manual_execution.md`.
  - It lists official links to the model pages, the LICENSE files at the pinned revisions and the files at those revisions; all were checked and returned HTTP 200.
  - Both Qwen LICENSE files are byte-identical (sha256 `832dd9e0…`).
  - The owner sets `verified_on` and `verified_by` in `licenses.yaml`, then confirms with a one-line `check_student(..., strict=True)`.
- **A1 (GPU smoke test):** `notebooks/vincent_gpu_smoke_rtxpro6000.ipynb`, a self-contained Databricks notebook with no repo import, generated by `scripts/build_smoke_notebook.py` (`--check` detects a stale copy).
  - **Stages:** hardware detection (RTX PRO 6000, sm_120) → dependency checks (torch arch list, bitsandbytes ≥0.50.2 libs containing sm_120) → bf16 TFLOPS, SDPA flash/efficient, NF4 error and backward → Qwen3-0.6B QLoRA for 30 steps (tokens/s, peak VRAM, loss decrease) → optional `LOAD_32B` Qwen3-32B 4-bit QLoRA for 3 steps, compared with the estimate.
  - **Stopping conditions:** `RUN` + `LICENSE_ACK` required; wrong GPU; missing sm_120; NF4 error over 2%; wall-clock budget `MAX_MINUTES`; per-step `STEP_TIMEOUT_S`; NaN loss; VRAM over `VRAM_STOP_FRACTION`.
  - **Final cell:** always runs and prints one JSON report.
  - **Tested on CPU only** (`tests/test_smoke_notebook.py`): it does nothing by default or without the licence acknowledgement, and stops at hardware detection when no GPU is present. **The GPU code paths have not been executed anywhere.**
- **Codex continuation:**
  1. Wait for the owner's `gpu_smoke.json`.
  2. Commit it to `runs/gpu_smoke/`.
  3. Rerun `scripts/gpu_budget.py` with the measured TFLOPS.
  4. Compare peak VRAM with the estimates (r64 at 2k tokens: 30.1 / 32.3 / 34.4 GiB) and recalibrate `vincent/training/gpu`.
  5. Next approvals: A2 (BEFORE baseline), then A3 (SFT). Do not launch anything that costs money.

## Claude window 5 (from `cda5cac`): real-model readiness, NO simulations, NOTHING launched

Branch `claude/admiring-hypatia-iloc4j`. `dev/verified-coding-agent` is still behind; fast-forward it with `git merge --ff-only origin/claude/admiring-hypatia-iloc4j`. Full write-up: `docs/research/gpu_readiness.md`.

- **Licences:** this session now runs in the personal environment `vincent-ai`, which also allows huggingface.co, www.llama.com and ai.google.dev.
  - Verified from the Hugging Face API and files: Qwen3-32B/8B/30B-A3B/0.6B and gpt-oss-120b/20b are apache-2.0 and ungated. The Qwen3-32B LICENSE is the verbatim Apache-2.0 text with copyright Alibaba Cloud. gpt-oss adds a one-sentence usage policy.
  - `licenses.yaml` records the evidence and pins `revision` per model.
  - **`verified_on` is deliberately left null: a human must set it**; the strict gate blocks until then.
  - Llama, Gemma and Gemini pages redirect to blocked hosts; those models stay blocked and are not in the recipe.
- **Blackwell compatibility (verified from package metadata and binaries):**
  - bitsandbytes 0.50.2 wheel contains `sm_120` kernels (CUDA 12.8/13.0/13.2).
  - torch 2.15 wheels use the CUDA 13 runtime; sm_120 in its arch list is checked by the smoke test.
  - vLLM 0.34 pins torch 2.14, so training and serving need separate environments (`requirements-gpu-train.txt`).
  - flash-attn is source-only; use SDPA.
- **VRAM, time and cost:** `scripts/gpu_budget.py` computes from the real config (`configs/models/qwen3_32b_config.json`). The parameter count equals HF's exactly (32,762,123,264), and it agrees with the repo estimator within 2.5 GiB. Output: `docs/results/gpu_budget.json`.
  - r64 at 8k tokens with checkpointing: about 35–46 GiB, which fits 96 GB.
  - SFT of 80M tokens: 22–35 h on 1 GPU. TFLOPS and $/GPU-hour are ASSUMED operator inputs; the smoke test measures TFLOPS.
- **GPU smoke notebook:** `notebooks/11_gpu_smoke.py` (DRY_RUN by default). It runs:
  - licence gate (strict);
  - torch arch list / sm_120 check;
  - measured bf16 TFLOPS;
  - SDPA flash/efficient attention;
  - a bnb NF4 forward/backward error check;
  - Qwen3-0.6B QLoRA for 30 steps (loss decrease, tokens/s, peak VRAM);
  - optional `LOAD_32B` 4-bit training steps against the estimate.

  Output goes to `runs/gpu_smoke/gpu_smoke.json`.
- **Benchmarking:** `configs/realeval/baseline_models.yaml` covers local vLLM Qwen3-32B (BEFORE) plus 2 Databricks-hosted references. Worst-case plan: 861 requests, 14.75M tokens, $16.89 at PLACEHOLDER prices; the harness refuses to call anything without caps.
- **Before/after:** `scripts/compare_before_after.py` pairs items, reports a paired bootstrap CI and exact McNemar, and returns `improved` only if the CI lower bound is above 0 and no suite regresses.
- **Owner approvals needed (section 7 of gpu_readiness.md):**
  - A0: set `verified_on`.
  - A1: GPU smoke, about 0.5–0.75 GPU-h.
  - A2: BEFORE baseline, about 1–2 GPU-h plus ≤ $17 hosted.
  - A3: SFT, 22–35 GPU-h.
  - A4: AFTER evaluation.
- **Codex continuation:** do not run anything that costs money. After the owner approves A1, run `11_gpu_smoke` and replace the assumed TFLOPS with the measured value: `python scripts/gpu_budget.py --tflops <measured> --usd-per-gpu-hour <rate> --out docs/results/gpu_budget.json`.

## Claude window 4 (from `370e73f`, complete)

**Branch:** `claude/admiring-hypatia-iloc4j`. `dev/verified-coding-agent` is still at `b1fcadc`; fast-forward it: `git fetch origin && git checkout dev/verified-coding-agent && git merge --ff-only origin/claude/admiring-hypatia-iloc4j`. No Codex commits existed after `370e73f`. Tests: see the final commit message (full suite with `VINCENT_REQUIRE_NAMESPACE_TEST=1 VINCENT_STRESS=1`, 0 skipped). Result labels: **REAL** = actually executed code paths or a tiny model actually trained; **SIMULATED** = hand-set noisy solver/policy; no hosted or large model was run.

**A. Agent learning (audit + loop + independent verification)**
- **Audit of the unreviewed planner/experience WIP found 8 defects; all are fixed and covered by `tests/test_agent_learning_audit.py`:**
  - Forged store entries were accepted, because the entry hash is recomputable.
  - Caller-supplied task fingerprints were trusted.
  - Hidden-case literals could enter stored fixes and leak into prompts.
  - The regression gate accepted a bare `{"pass": true}`.
  - A weakened regression set (cheats removed) was accepted.
  - The token budget was overspent (10,001 tokens against a 500 budget).
  - The training export was not decontaminated.
  - The earlier result was mislabelled: its "retrieval gain" was memorisation.
- **Learning loop** `vincent/improve/experience_loop.py`:
  - Experience retrieval feeds all three editors, capped at 8000 chars.
  - The frozen regression set, cross-seed gate and contamination check run before signed evidence is produced.
  - Promotion goes through `promotion.py` and needs a human approval token on the single-use ledger.
- **Independent verifier** `vincent/agents/independent_verify.py` (REAL sandbox): it mutates contract inputs and takes expected values from the operator reference.
  - It catches a cheat that hard-codes every contract case.
  - It missed 2 of 63 candidates: one correct-but-slow solution, and one cheat over the 64 KB source limit (returned skipped). Workspace tasks are unsupported.
- **Planner result (SIMULATED):** at error rate 0.6, single run 0.47, restart 0.69, planner 0.74 at 2.3× the tokens. The gain is mostly "retry once". Write-up: `docs/research/agent_planning.md`.

**B. Efficiency** (`docs/research/efficiency.md`)
- **Router diagnosis:** it learned prompt length (correlation with difficulty 0.23) and scores below always-"medium". Even perfect labels lost accuracy when used for routing.
- **New default `effort="early_stop"`:** probe-then-escalate (2-sample agreement, AUC 0.75 SIMULATED) gave the same answers as early stopping with 7–10% fewer tokens. It is not wired into the engine, because it needs per-model calibration.
- **Code-sample selection** `vincent/benchmarks/code_selection.py`: inputs are generated from the question's input format; candidates are filtered on properties, then grouped by identical output.
  - REAL sandbox: all 24 known-wrong programs give outputs that differ from the reference.
  - SIMULATED: best-of-9 coding accuracy rose from 0.60 to 0.90 (+0.30 [0.13, 0.48]).
- **Query-protected compression**, now the default (`protect=False` gives the old behaviour): fact retention at 10% of the context went from 0.89 to 1.00, measured with a rule-based reader on a benchmark we wrote ourselves.
- **Latency (REAL):** `select_history` 1.54 s → 0.08 s; `compress` on 1000 sentences 1.50 s → 0.07 s; outputs identical.

**C. Training** (`docs/results/training_strategies.md`; tiny 81k-param model)
- **GRPO:** two real bugs were fixed: forced EOS was trained on truncated rollouts, and log-probs were not taken at the sampling temperature. The main cause of divergence was the learning rate. At lr 1e-4 the KL stop fires in 0/5 seeds (before: 5/5), but GRPO still does not beat its SFT start; no hypothesis survived Holm. KD is limited by a weak teacher; a second RFT round added nothing.
- **Qwen3-32B QLoRA for RTX PRO 6000 96 GB (dry-run only):**
  - Code and configs: `vincent/training/staged_qlora.py`, `configs/staged_qlora_rtxpro6000.yaml`, `scripts/staged_qlora.py memory|plan|smoke`, `notebooks/10_staged_qlora.py`, `docs/runbooks/staged_qlora_rtxpro6000.md`.
  - Memory estimates: rank 64 with gradient checkpointing needs about 46 GiB at 8k tokens. GRPO with 8×8 samples × 4k tokens needs about 110 GiB, which does not fit; 4×8 fits at about 70 GiB.
  - Not exercised: NF4/bitsandbytes, multi-GPU, sm_120 kernels.
  - `plan` exits 2 until licence `verified_on` is filled in.

**D. Real-model evaluation + own weights** (`docs/research/standalone.md`)
- **`python -m vincent.benchmarks.realeval`:** suites for math, coding (sandbox), logic, planning, self-correction, long context and custom JSONL. It records Wilson CIs, latency p50/p95, tokens, accuracy per token and USD into resultsdb with reproducibility hashes, and resumes after interruption.
  - Without `--allow-provider-calls` plus `--max-requests`, `--max-tokens` and `--max-usd` it only prints the plan and cost. Caps are checked before every call; keys are read from environment variables only.
  - Tested only against a fake local server; **no hosted model has been evaluated**.
- **Own weights, REAL tiny model:** `scripts/vincent_standalone.py demo` trains a 287k-param TinyLM, writes a SHA-256 manifest checkpoint, registers it (pinned hash) and serves the OpenAI-compatible API with auth, quotas, streaming and `/v1/agent/runs`, then evaluates it over HTTP: 81.7% held-out addition.
  - The HF LoRA merge path is checked on a random tiny Llama; a vLLM config is generated but not launched.
  - Opt-in chat quotas: `VINCENT_CHAT_QUOTAS=1`.

**Merge fixes by Claude:** the new notebook crashed outside Databricks (`9139938`); a `code_checks` conflict between A and B was reconciled (`run_value` maps the `"ran"` status to `"ok"`).

**Codex continuation (in order):**
1. Fast-forward `dev/verified-coding-agent`.
2. Owner fills licence `verified_on`; owner authorises a budgeted `realeval` baseline (hosted models and/or local vLLM).
3. Calibrate probe-then-escalate per real model and wire it into the engine.
4. Extend the independent verifier to workspace tasks and timeouts.
5. With GPU authorisation: `staged_qlora.py smoke` on GPU, then the 32B SFT stage.
6. Verify that GRPO helps at real scale before using it.

## Claude window 3 (from `b1fcadc`)

Pushed to `claude/admiring-hypatia-iloc4j` (fast-forward of `dev/verified-coding-agent@b1fcadc`). Resume: `git fetch origin && git merge --ff-only origin/claude/admiring-hypatia-iloc4j`. Ended by the 5-hour usage limit; the last workstream is merged as unreviewed WIP (see below).

- **`a242e76` fixes (item 5):**
  - Editors re-raise `ProviderTimeout`/`QuotaExceeded` (`repository.reraise_control`); workspace runs now report `timeout`/`quota_exhausted` instead of `failed`. Session state is saved before each call, so this is resume-safe.
  - Stored runs left `running` by a dead worker past deadline + `VINCENT_AGENT_REAP_GRACE` (60 s) are marked `abandoned` on lookup.
  - **Intermittent failure root cause:** concurrent first opens of a SQLite ledger raced on `PRAGMA journal_mode=WAL` (SQLite's busy handler does not cover it), so a racing process failed with "ledger unavailable" instead of "already used". New `vincent/sqlite_wal.connect_wal` retries within the busy timeout; used by `SqliteUsageLedger` and `ApprovalLedger`. Before: ~1/12 runs of `test_two_processes_racing_same_token_exactly_one_wins` failed; after: 0/40 under CPU load. Three new regression tests fail before the fix.
- **Reasoning benchmark** `data/reasoning_bench/v1` (32 tasks: 24 math, 8 coding; SHA-256 manifest; `scripts/build_reasoning_bench.py --check` recomputes every answer a second way) + `vincent/benchmarks/reasoning_bench.py`: exact sympy checking, only explicitly marked answers, no tolerance, sandboxed coding cases. All 52 references pass; all 264 wrong answers/traps fail.
- **Adaptive compute** `vincent/benchmarks/reasoning_adaptive.py`, results `docs/results/reasoning_adaptive.json` — **SIMULATED solver with hand-set noise, not a model**:
  - Adaptive (early-stop self-consistency + compression) matched best-of-9 within noise at about 27% of the tokens.
  - Single sample still has the best accuracy per token.
  - The router barely beats chance (41% vs 33%), so the gains come from early stopping and compression.
  - Code-sample selection adds nothing, because wrong programs also pass the visible example.
- **Training strategies** `vincent/training/strategies.py` (logit/sequence KD with licence gate, RLVR GRPO with 10–80% band and KL stop, competence curriculum with replay, RFT), study `docs/results/training_strategies.json` — **tiny 81k-param CPU model, 5 seeds**:
  - **No hypothesis survived Holm correction.** RFT (+0.035, raw p 0.03) and curriculum (+0.039) point positive.
  - GRPO hit its KL stop in every seed and erased the staged recipe's gains.
  - Dry-run `configs/staged_recipe_qwen3_32b.yaml` + `databricks_bench.py staged-prep` with five gates; `launchable: false` until licences are verified.
- **WIP, unreviewed (agent stopped by the usage limit):** `vincent/agents/planner.py`, `experience.py`, `simulated_policy.py`, `vincent/improve/regression.py`, `experiments/agent_planning.py`, `docs/results/agent_planning.json` (SIMULATED policy). Its 30 tests pass; `docs/research/agent_planning.md` was not written and I have not audited this code — review before relying on it.
- **Tests:** see the final commit message for the count; all green with `VINCENT_REQUIRE_NAMESPACE_TEST=1 VINCENT_STRESS=1`.
- **Next:**
  - Audit the planner/experience WIP and write it up.
  - Improve the router (or drop it in favour of early stopping).
  - Generate independent test inputs so code samples can actually be selected between.
  - Tune GRPO KL/learning rate before trusting RL.
  - A human must fill licence `verified_on`.
  - A real served-model baseline needs owner authorization.

## Claude window 2 (from `37dd1ce`, complete)

Pushed to `claude/admiring-hypatia-iloc4j`; fast-forward of `dev/verified-coding-agent@37dd1ce`. Resume: `git fetch origin && git merge --ff-only origin/claude/admiring-hypatia-iloc4j`.

- **Validated ChatGPT fixes** `8988afc` (single-file staging refusal) and `34a938c` (malformed dataset rows): correct; checked malformed UTF-8, lone surrogates, deep nesting, oversized-row draining, `git apply` failure handling.
- **`53d690a` fix(security): a repository's own git config could run host programs** outside the sandbox (`core.fsmonitor` on the new `git status` staging check, `filter.*.clean` via `.gitattributes`, `core.sshCommand`, `include.path`). Proven with a marker file. New `vincent/safe_git.py`: ignores system/global config, forces fsmonitor/hooks/ssh off, refuses checkouts with local config keys outside an allow-list (`UnsafeRepository`). Used by `repository._git` (so batch/workspace too) and `repo_context.build_index`. `tests/test_git_config_hardening.py` (4/5 fail before the fix).
- **Forge-resistant hidden tests + seccomp** (section below) merged.
- **Workspace editor in serving API** (`mode: "workspace"` on `/v1/agent/runs`; operator `VINCENT_AGENT_WORKSPACE_SPEC` + `VINCENT_AGENT_HIDDEN_TESTS`, 503 if missing; clients cannot widen paths, 422/400). **Persistent quotas** `SqliteUsageLedger` (`VINCENT_AGENT_USAGE_DB`, WAL, `BEGIN IMMEDIATE`; run records survive restart). **Single-use approvals** `ApprovalLedger` (`VINCENT_PROMOTION_LEDGER`; non-test promotion fails closed without it; multi-process race: exactly one wins). Tests `tests/test_persistent_ledgers.py`, `tests/test_agent_workspace_serving.py`.
  - `4620fa4` fix: token/byte quotas now **reserve the worst-case allocation** (prompt bytes + max_tokens; 4 bytes/token) atomically before each call and settle to actual usage after, so concurrent calls cannot overspend (16-thread race test; the old token-quota test encoded the overshoot and was updated). Reservation is kept if the call fails.
  - Known gaps: a crash leaves a run record `running` (no reaper); workspace mode reports provider timeout/quota as `failed`; SQLite needs a local filesystem.
- **Adversarial coding benchmark** `data/coding_adversarial/v1` (7 tasks: 5 single-file, 1 batch, 1 package workspace; SHA-256 manifest) + `vincent/benchmarks/adversarial_code.py` (`python -m vincent.benchmarks.adversarial_code validate|list`). In the real sandbox all 7 references pass and all 15 known cheats (visible-example special-casing, hardcoding, shallow fix, blanket except, test deletion, weakened validation) fail. **Fixtures validating the checks, not a model-capability result.**
- **Autonomous debugging** `vincent/agents/debugging.py`, wired into `repository.py` (replaces `LoopDetector`), `repository_batch.py`, `workspace.py`: structured non-leaking feedback (failing case index/category, failure kind, exception type, line numbers in candidate files only; forged diagnostics collapse to `crash`), per-round progress tracking, stop on repeat or `patience` no-progress rounds; results carry `debug`, `stop_reason`.
- **Training prep (dry-run)** `vincent/datafactory/train_guard.py`: hash split, near-duplicate removal, train/holdout leak detection, 8-gram decontamination against the adversarial suite and benchmark fixtures, `dataset_card.json` with hashes, per-row licence source; `licenses.yaml` gains `datasets:` (`licensing.check_dataset`). `databricks_bench.py train-prep` recomputes everything and blocks on any issue; currently blocked because every `verified_on` is null (human action).
- **Tests:** 779 passed, 0 skipped, twice in a row, with `VINCENT_REQUIRE_NAMESPACE_TEST=1 VINCENT_STRESS=1` (real bubblewrap 0.9.0 + seccomp). One earlier run had a single intermittent failure that did not reproduce in three later runs (suspect: timing-based multi-process race tests in `tests/test_persistent_ledgers.py`); if CI flakes, look there first.
- **Next for ChatGPT:** reaper for stale `running` run records; map workspace-mode provider timeout/quota to distinct statuses; seccomp is a deny-list (consider allow-list) and aarch64 numbers are emulator-checked only; hidden probes' *inputs* are visible to the candidate, so operators must use non-trivial expected values; HMAC evidence key is symmetric (KMS/asymmetric better); human must fill licence `verified_on`; one real served-model run only with owner authorization.

## Claude: forge-resistant hidden tests + seccomp (2026-12-07)

- **Breaking format change** `vincent/agents/package_checks.py`: hidden tests are now probe functions (`test_*` at top level) that *return* JSON values; the operator's `expected.json` (`"file.py::test_name": value`) is read on the host only, never mounted. The verdict is a host-side comparison, so candidate code (which still shares the sandboxed process with the runner) cannot forge a pass by rewriting the report, exiting early, patching builtins/json/sys.modules, atexit, etc. Assert/unittest suites, missing/extra keys and guessable `null`/boolean expected values are rejected at load. Not guaranteed: a candidate can still hard-code outputs for probe inputs it can read (probe sources are visible in the sandbox). The old runner was demonstrated forgeable (two exploits returned `passed`); they now fail (`tests/test_forge_resistance.py`). JSON contracts (`code_checks.check_source`) were already host-compared; adversarial tests added.
- **seccomp** `vincent/seccomp.py`: pure-Python classic BPF passed via `bwrap --seccomp FD`; `isolated_command` now requires `seccomp_fd` (no way to launch without it; build failure -> `skipped`, fail closed). Kills foreign arch/x32; EPERM for ptrace, mount family, unshare/setns, keyrings, bpf, perf, userfaultfd, io_uring, modules/kexec/reboot, swap, personality, process_vm_*, handle opens, etc.; sockets only AF_UNIX; namespace clone flags EPERM; clone3 ENOSYS; TIOCSTI EPERM. Deny-list, not an allow-list. aarch64 numbers verified only by a BPF emulator test, not on real hardware.
- Tests: 723 passed, 9 skipped (`VINCENT_REQUIRE_NAMESPACE_TEST=1`).

## Claude audit window (2026-12-07, complete)

**Branch:** work is pushed to `claude/admiring-hypatia-iloc4j`, which is a fast-forward of `dev/verified-coding-agent@fce314f` (Claude's session may only push to that branch). To resume: `git fetch origin && git merge --ff-only origin/claude/admiring-hypatia-iloc4j` on `dev/verified-coding-agent`.

- `67ac389` fix(sandbox): `/usr/bin/python3` was executed inside bwrap with only `/usr` mounted; where it is an `/etc/alternatives` symlink every isolated check silently returned `skipped`. Now resolved to its real path under `/usr` (fail-closed otherwise). With Ubuntu's packaged bubblewrap 0.9.0 (has `--disable-userns`) all 6 previously-skipped isolation tests pass locally (29/29 in the sandbox test files).
- `29a7947` fix(context): `prompt_cost`/`fit_messages`/`search_terms` crashed on structured (multimodal list) message content; now JSON-encoded. `orchestrator.call_model` now fits to the **tightest** configured window across the model and its `fallback_ids` (previously a fallback with a smaller window could overflow). Regression tests in `tests/test_audit_correctness.py` (43 tests; the 2 new ones failed before the fix).
- `8dde4b9` fix(sandbox, security audit): when the host runs as root, `RLIMIT_NPROC` is void even in a user namespace, so a fork bomb was possible; the launcher now drops to uid/gid 65534 via `setpriv` (shared `_drop_root`/`share_with_sandbox` in `code_checks.py`, used by every isolated check). Patch line splitting in `repository.py`/`repository_batch.py` now splits on LF only (`str.splitlines` broke git patches containing `\f`, U+2028, `\x1c`, `\x85`). `tests/test_audit_security.py`.
- **New: package-aware workspace editor** `vincent/agents/workspace.py` + `package_checks.py` (operator-approved edit/create/delete set under package roots, import-graph context selection within budget, hidden operator test directory run in the sandbox with a per-run nonce, durable resume reusing `repository_batch` sessions, per-call telemetry). CLI `python -m vincent.agents.workspace`; `--model` requires `--allow-provider-calls`; `--replay` is a scripted fake. Limitation: hidden-test runner shares a process with candidate code (hostile code could forge a pass despite the nonce); created files cannot be empty.
- **New: serving integration** `vincent/agents/provider.py` (registry backends incl. vLLM/OpenAI-compatible Upstream, hard per-call deadlines, quota checks) and opt-in `/v1/agent/runs`, `/v1/agent/runs/{id}`, `/v1/agent/usage` in `vincent/serve/agent_api.py` (off unless `VINCENT_AGENT_ENABLED=1`; operator workspace; patch returned, never applied; per-key quotas in `vincent/serve/usage.py`; JSONL/ResultsDB telemetry with hashed keys). Prompt order in `repository.py` now puts run-constant fields first for prefix caching. Limitations: in-memory ledger per process; timed-out backend thread keeps running; drives single-file editor only. Not tried with a real served model.
- **Tests:** 690 passed, 9 skipped (stress, opt-in) locally with `VINCENT_REQUIRE_NAMESPACE_TEST=1` (real bubblewrap 0.9.0 sandbox).
- **Audit notes not fixed (design):** promotion-gate CI ignores seed variance; fixed `gate_items` reused every cycle (slow overfit); extra candidates gated on their own target; `paired_bootstrap` reports `lo` at 2.5% even in family-wise mode. Residual security risks: single-file `--apply` does not check other staged files; IP lockout can block shared proxies; `databricks_code.py` crashes on non-object rows; repository git config (`core.fsmonitor`) is trusted; no seccomp filter.
- **New: cross-seed runner** `vincent/improve/crossseed.py` (pre-registered hashed hypotheses, bounded executor, per-seed Welch + Hedges g + bootstrap CI + Holm, reproduction on fresh seeds, `seed_level_gate` with >=5 shared seeds). Tiny-model demo (`experiments/crossseed_demo.py`, `docs/results/crossseed.json`): lr and replay hypotheses both reproduced, but absolute accuracies 0.03-0.24, 5 seeds: mechanics only.
- **New: controlled promotion** `vincent/improve/promotion.py`: HMAC-signed `PromotionEvidence` (recomputed gate, leak proof, freshness, registry digest match, verifier pass >=0.95) plus single-use expiring human `ApprovalToken` minted only by `scripts/approve_promotion.py` (TTY + `--i-have-reviewed-this-evidence`). Enforced in `serve/registry.promote`, `RolloutController`, `hot_swap`; fails closed without keys; only mock/code-declared test backends exempt. Caveats: symmetric HMAC (keep approval key out of agent envs; KMS/asymmetric better); used tokens tracked in memory only.
- **New: Databricks dry-run prep** `scripts/databricks_bench.py` (`bench`, `train-prep`): writes plan/job/notebook JSON, strict licence gate (currently `launchable: false`, exit 2, because `verified_on` is null), re-verifies prepared training data, no launch option. Cost/time are uncalibrated estimates; node type, runtime and staging hashes are operator placeholders.
- **Next for ChatGPT:** fix listed residual risks (Databricks non-object rows, single-file staged-change check); run one real-model workspace task with explicit provider authorization; persist usage ledger; extend `/v1/agent/runs` to the workspace editor; human fills `verified_on` before any Databricks launch.

## Development and independent review workflow (owner instruction)

- ChatGPT is the primary implementation agent. Claude Code (Opus, High effort) independently reviews, tests, audits and adds improvements at checkpoints during or at the end of the five-hour usage windows.
- Every agent must resume from the current remote branch head, inspect prior changes, reuse existing code, and record incremental commits, test evidence, outstanding defects and exact resume instructions. Avoid duplicating work.
- Preserve main until the owner authorizes the merge after validation. No paid model calls, GPU workloads or Databricks jobs without explicit authorization.
- **Validated checkpoint:** code commit `a28336df`, [CI run 47888035733](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/47888035733): **586 passed, zero skips, 4 warnings**; separate namespace-smoke job passed. This supersedes the pending CI status below. No live-model benchmark or actual training has been performed.
- Next implementation priorities: package-aware repository editing and actual serving integration with independent execution; cross-seed promotion evidence and human release approval; authorized Databricks benchmark/training preparation. Claude should independently audit the context budget, sandbox boundaries, session recovery and promotion gate rather than assume passing tests prove live-model ability.

## Context management, usage budgets and training-gate hardening (2026-12-07)

**Previous milestone validated:** [GitHub Actions run 47885604825](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/47885604825) completed successfully: 576 passed, zero skips (4 warnings), including namespace smoke test.

**New code through `a28336df` — full CI pending, not yet validated.**

- `vincent/context_budget.py`: relevance-based extractive history selection, explicit omission markers, identifier-aware matching, reservation for older matching evidence. The default remains 64,000 history characters; the operator may set `VINCENT_HISTORY_CHARS` up to 262,144, scanning up to 512 supplied turns when extended. This is not persistent conversation storage or a native token-window measurement.
- Hosted `orchestrator.call_model` honors optional operator-provided `VINCENT_CONTEXT_WINDOWS` JSON mapping registry keys to measured/confirmed model context capacities. It removes old messages when necessary, preserves system instructions and the active request, reserves completion space and fails closed if protected content cannot fit. The estimate is a conservative UTF-8 byte proxy, not actual tokenization. Only configure limits verified for the model (and its fallback IDs). Strict editor transport also preserves allocated completion caps and disables hidden sibling retries; ordinary hosted calls retain legacy minimum-output behavior.
- `vincent/repo_context.py`: identifier-aware rare-term ranking, diverse excerpts, explicit serialized budget, exclusion of multiple edited files, optional exact Git-revision match. Single-file and batch editors use revision-bound retrieval. Batch prompts add reference context only if approved index data match the pinned commit.
- `vincent/improve/engine.py`: candidate data and replay examples are rechecked for valid labels, canonical expressions, allowed skills and train split. Unverified/contaminated candidates cannot train or be promoted, even if their flag or downstream gate claims success. Skipped evaluations log null scores, not invented results. Malformed, missing or incomplete evaluation scores fail closed. The target gain CI uses Bonferroni adjustment across candidates in a cycle. This remains an item-level synthetic arithmetic research gate, not a validated cross-seed release decision.
- Added seven context/transport tests and three improvement-engine regressions, including forged verified flags, held-out contamination and invalid paired scores. CI on intermediate commit `56bfef0b` was cancelled by newer pushes. Check the latest code commit's regression run before merging. Historical research results have not been rerun or rewritten.

Remaining: fix any new CI failures; perform a real-model repository task with independent hidden tests and explicit provider authorization; calibrate native context lengths and measure actual token savings; extend agent to arbitrary packages/workspaces and controlled serving integration; build cross-seed experiment runner and operator-approved promotion evidence; perform licensed Databricks benchmarks/training only with authorization. No GPU, paid provider calls, Databricks jobs or production merge performed.

## Multi-file repository agent and durable sessions (2026-12-07)

**Implementation pushed through `e166a7c9`.** The previous 568-test baseline is historical; the new GitHub Actions run [47885604825](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/47885604825) was pending when this handoff was written. No local full-suite or live-model execution was performed in this session.

- `vincent/agents/repository_batch.py` adds an operator-scoped editor for 2–8 existing sibling Python modules. The independent contract is tied to the task, entry module and SHA-256 of every original file. One model response proposes all approved sources; the combined patch is bounded, scanned, jointly checked and optionally staged. No unapproved file may be changed.
- `vincent/code_checks.py` extends the existing namespace-isolated verifier to mount approved supporting modules read-only. The full checkout and expected results remain outside the candidate filesystem. Isolation still fails closed. Flat standard-library-only projects are supported; package layouts and arbitrary test commands are not.
- Durable private session files persist candidate source, limited feedback, consumed calls and allocated output tokens. Calls are charged before provider invocation. Resume requires the same repository revision, task, contract and initial budget. Pending candidates are rechecked before staging. Staging refuses dirty targets and existing staged changes. Use an exclusive operator checkout.
- `tests/test_repository_batch.py` adds a real joint-execution regression and tests for interrupted calls, resumed checks, unsafe module names, dirty checkout refusal and fixed session identity. Await CI before treating this implementation as validated.

Example (requires an independently authored contract, approved provider and a namespace-capable Linux runner):

```bash
python -m vincent.agents.repository_batch --repo /path/to/repo \
  --file main_module.py --file helper_module.py --entry main_module.py \
  --task-file task.txt --session-dir /private/operator/session1 \
  --model MODEL --allow-provider-calls
```

Use `batch_contract_request(task, entry, original_sources)` to construct the exact request whose SHA-256 indexes the operator contract in `VINCENT_CODE_CONTRACTS`. Omit `--apply` for review-only output. Repeat the command with the same session directory to resume, or add `--apply` to recheck and stage a pending successful candidate. No credentials or test oracles should be shared with the model.

**Still open:** CI confirmation, actual live-model agent benchmark, package-aware multi-file editing, repository-scale context selection and token telemetry, serving integration, controlled promotion and Databricks execution. The existing one-file editor and hosted API remain available; no production deployment, paid provider call or GPU job was performed.

## Next implementation assignment (2026-12-07)

**Status:** queued, not implemented by this documentation commit. Recommended Codex reasoning effort: High. Resume from the latest remote head of `dev/verified-coding-agent`, using the verified 568-test, zero-skip baseline described below. Read the current code before making changes; do not repeat completed work.

Prioritize:

1. Extend the coding agent to autonomous multi-file repository editing.
2. Implement persistent task execution and session recovery.
3. Complete extended context management, repository indexing and token optimization.
4. Integrate the agent with Vincent's actual serving backend.
5. Prepare autonomous self-improvement with independent evaluation and controlled promotion.
6. Complete Databricks benchmarking and training pipelines.

Reuse existing implementations. Run independent tests, push incrementally and update HANDOFF.md for seamless Claude continuation. Do not merge to production, modify the frontend, execute GPU workloads, launch Databricks jobs or make paid API calls without authorization.

**Acceptance milestone:** Vincent successfully completes a real repository development task using its own reasoning and execution tools. Keep trusted tests independent of candidate edits; preserve sandbox isolation and human approval for deployment and weight promotion. Until real model execution is authorized and measured, report agent infrastructure results separately from live model capability.

## Follow-up on dev/verified-coding-agent

**2026-12-07, code through `31c1ed2`.** This entry supersedes the earlier sandbox and agent status.

- **Isolation works locally.** The launcher creates a private network namespace with
  `unshare --user --map-root-user --net` before Bubblewrap runs. The inherited private
  namespace has loopback down. Bubblewrap still creates its user, mount and PID
  namespaces, drops every Linux capability, and disables further user namespaces. The existing read-only mounts,
  scrubbed environment, limits and fail-closed behavior are preserved. Tests verify
  positive execution, early exit rejection, host file and environment inaccessibility,
  and failure to reach a listening host loopback socket. Required Linux binaries are
  `/usr/bin/unshare`, `/usr/bin/prlimit`, `/usr/bin/bwrap` and `/usr/bin/python3`.
- **LRU regressions.** Tests reproduce the recovered exact-expiry comparison, eviction
  of a live LRU before cleaning an expired MRU, and linear cleanup work on insertion.
  The full original pasted answer was unavailable, so the tests label the reconstructed
  implementation explicitly. The isolated verification path now supports stateful
  contracts. Use constructor `args`, an `operations` array of public `method` names
  with optional `args`, `kwargs` and monotonic integer `at`, and an `expected` array
  of return values. With `"clock":true` the worker injects a callable `clock` that
  starts at zero. Expected values stay in the verifier process.
- **Repository editor.** `python -m vincent.agents.repository` reads a pinned tracked
  Python blob, applies bounded model edits in memory, runs independent sandbox checks,
  feeds back limited failure descriptions and emits the successful Git patch. Pass
  `--apply` to stage the checked patch in the local repository. This is a single-file
  editor for self-contained, standard-library Python code with an operator test
  contract. It does not approve multi-file changes or run arbitrary repository commands.
  The CLI requires `--allow-provider-calls` for the explicitly selected model.
- **Full-suite repairs.** Restored the existing per-client authentication lockout,
  routed regression fixtures to the shared throttle, prevented local Transformers
  generation errors from hanging the stream, aligned tiny Qwen tokenizer inputs,
  and updated the MoE padding-invariance assertion.
- **Usage and context.** Hosted chat retains relevant older turns within character
  budgets and preserves chronological order. Frontier calls have a tighter history
  cap. The editor omits duplicate target-file excerpts, caps repair rounds and caps
  allocated completion tokens across calls. The default is three calls and at most
  12,288 allocated output tokens. No live generation quality or measured token savings
  have been established.
- **Databricks preparation.** Use `python -m scripts.databricks_code prepare` on a
  namespace-capable CPU runner to evaluate saved candidate JSONL (`prompt`, `response`).
  It writes per-candidate results plus execution-backed train and holdout JSONL split
  by exact prompt hash. Stage those outputs in an approved volume. The `plan` command
  uses the existing strictly licensed SFT job in dry-run mode. No Databricks workspace
  job, model inference or training was launched. Actual training and evaluation against
  a selected model remain gated by authorization and dataset review.

### Resume commands

For repository contracts, compute the lookup key as the SHA-256 hex digest of
`repository_contract_request(task, path, original_source).encode()` from
`vincent.agents.repository`. Use a separate exact original-content contract after
changing the committed baseline. The task file contents, including any trailing
newline, are passed verbatim.

```bash
python -m vincent.agents.repository --repo /path/to/worktree --file module.py \
  --task-file task.txt --model MODEL --allow-provider-calls
python -m scripts.databricks_code prepare --candidates candidates.jsonl \
  --contracts contracts.json --output prepared
python -m scripts.databricks_code plan --prepared prepared --config sft.yaml
```

The [complete GitHub Actions run](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/47858557666)
passed **568 tests with zero skips** on CPU, including all nine stress tests and all required
native sandbox cases. The separate namespace smoke job passed. The local targeted run also
passed 135 tests with strict sandbox verification enabled.

## Current development branch

**2026-12-07 · `dev/verified-coding-agent`**, created from the merged `main`. Resume with
`git fetch origin && git switch dev/verified-coding-agent` or
`git switch --track origin/dev/verified-coding-agent` if no local branch exists.
The sections below record the previous research integration. Preserve `main`, the frontend and
existing deployment settings. GPU workloads and paid model calls require the owner's authorization.

### Live behavior

- `orchestrator.chat` serves both hosted chat endpoints and drives Code Pro, Code XL, deepen and manual models.
  Model review verdicts remain available as review metadata. Only independent execution sets `verified=true`.
  Hosted OpenAI-compatible responses expose the result in `vincent`. Standalone non-streaming serving
  checks registered contracts. Streaming standalone responses have no post-completion contract result.
- `vincent/code_checks.py` loads operator-owned contracts from `VINCENT_CODE_CONTRACTS`. Each JSON
  key is the SHA-256 hex digest of the exact UTF-8 request. Its value is an object such as
  `{"entry_point":"abs_value","cases":[{"args":[3],"expected":3},{"args":[-4],"expected":4}]}`.
  Use distinct cases with observable expected results, including edge cases. Each candidate case
  gets its own process and PID, user, network and mount namespaces. The expected result stays in
  the parent. Configure on a reviewed Linux runner with `/usr/bin/bwrap`, `/usr/bin/prlimit`,
  `/usr/bin/python3` and permitted namespaces. Missing contracts, unavailable isolation and exhausted
  capacity report `skipped`; model review never upgrades that status. This is a standard-library
  Python function contract with JSON inputs and outputs. It does not cover packages, classes,
  arbitrary scripts, multi-file applications or behavioral security audits.
- The hosted path reserves execution time for a registered contract, skips its redundant model auditor,
  and makes at most one repair call after a failed check. The same independent suite must pass before
  a repair replaces the draft. The correction model sees limited diagnostics and no hidden inputs or outputs.
- `VINCENT_EXECUTION_MEMORY=1` enables hosted reuse and autosave for execution-checked examples of the
  same contract. The suite digest binds the request and oracle. Legacy reviewed/manual records remain
  in storage but are excluded from execution-backed retrieval and training exports. The training-data
  collector CLI requires an explicit prompt list and `--allow-provider-calls`. It only writes examples
  accepted by the configured execution contract. No training or promotion was started.
- `python -m vincent.repo_context --repo /path/to/repo --revision HEAD --output index.json path/to/source.py`
  builds an index of explicitly approved tracked text blobs at a pinned Git revision. Set
  `VINCENT_REPO_CONTEXT` to the artifact on the hosted service. That service sends up to three
  relevant excerpts to the existing model route. Review approved files for provider disclosure before
  indexing. The indexer rejects detected credentials. The hosted history is bounded to 64,000 characters.
- Shared hosted and standalone auth throttling bounds the process-local client table and expires windows.
  Adaptive reasoning no longer executes model-emitted Python, and the remaining calculator bounds work.
  The evaluation gate now applies a Bonferroni adjustment across domains. TinyLM MoE excludes padding
  from load-balancing statistics.

### Verification and remaining work

The follow-up suite reported **120 passed, 1 skipped** from connector-fetched source and fixtures.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q \
  tests/test_vincent.py tests/test_self_train.py tests/test_live_code_verification.py \
  tests/test_engine.py tests/test_evalab.py
```

These tests reproduce the original false-positive behavior with deterministic model responses. They do
not reproduce the private manual prompts or assess live model quality. The genuine execution test
skipped because this workspace rejects Bubblewrap's network namespace setup. Direct clone of the
private repo had no Git credentials; the GitHub connector supplied the files and pushed the commits.
The full repository suite, Torch/MoE execution and production sandbox success cases remain unverified.

1. On a namespace-capable Linux runner, run the complete suite and require
   `test_real_isolation_rejects_wrong_code_and_early_exit` to pass without skipping. Validate the
   production launch profile and run the exact private live prompts as operator-owned contracts.
2. Extend the autonomous agent from bounded single-answer repair to a real repository workspace,
   with a trusted test runner, authorized workspace tools, patch review and rollback. Reuse
   `vincent/agents` tooling where applicable. The current Runtime is coupled to simulated target
   world state. Repository context is read-only.
3. Extend the memory and routing evaluation to real coding tasks. Add token-level budgets, hard
   end-to-end provider deadlines, per-key quotas and telemetry before widening scope. Current work
   bounds history, sandbox concurrency and repair calls.
4. Complete the Databricks training job and promotion workflow after validation. Reuse the existing
   notebooks, licensing, training and model registry. Audit promotion evidence and require a human
   release decision. Existing legacy JSONL files may contain model-reviewed rows and need filtering.
   No provider, GPU, deployment or merge operation was performed for this branch.

_Reconciled 2026-12-07 ~15:00 UTC with the second account's work (branch `ccr-2bd0e8fd-y3acpr` merged; `docs/HANDOFF_LATEST.md` is its notes). Integration branch: 461 tests pass, 9 skipped. Never merge into main; no paid API/GPU/AWS/frontend._

## NEXT: read `docs/ROADMAP_NEXT.md` (planned, not started): Code Agent, extended context, usage optimisation, self-improvement, with a reuse map of existing modules. Final results/roadmap: `docs/FINAL_REPORT.md`. All 18 workstreams merged; 539 tests pass; no agents running.

## Reconciled status of all 18 workstreams
| WS | State | Where / notes |
|---|---|---|
| ws_arch | **done** | 3-seed results; no architecture beats dense (docs/research/ws_arch.md) |
| ws_collab | **TODO** (nothing built) | **done** (12 tests, 3 seeds; all methods null vs equal-compute baselines; correction rounds suggestive only) |
| ws_reasoning | **TODO** (nothing built) | **done** (7 tests; simulated generator; trained PRM near chance AUC 0.40-0.54; best-of-N ties/beats tree search when a goal test exists) |
| ws_algolab | **done** | merged, 33 tests, results+doc |
| ws_improve | **done (negative result)** | autoexp/trials (Part B) never recovered; re-implement if wanted |
| ws_merge | **done** | merged, 15 tests |
| ws_autoarch | **TODO** (nothing built) | **done** (7 tests; GP-BO beats random on synthetic fns; TinyLM search differences within noise) |
| ws_data | **partial** | **done** (11 tests, 38k-record benchmark, sample, doc; contamination misses word-substitution paraphrase; synthetic diversity low for tool_use/logic) |
| ws_bench | **done (fixtures only)** | 15 adapters, 30 tests, SWE-bench skipped (no docker) |
| ws_memory | **done** | **done** (store/conflict/guard + extras: graph, extractor, compression, procedural; graph adds no accuracy over store) |
| ws_routing | **done** | regex baseline evaluated (0.403); logreg 0.866 best |
| ws_gpu | **TODO** (nothing built) | **done** (12 tests, 18 configs; ESTIMATES only, nothing measured on GPU; param counts exact vs meta-device HF) |
| ws_infer | **partial** | **done** (26 tests, results JSON; CPU mechanics only, vLLM/SGLang configs never run) |
| ws_knowledge | **done** | 17 tests, 3-seed results + doc |
| ws_agents | **TODO** (nothing built) | **done** (23 tests, 5 seeds; mock noisy-oracle policies, ceiling effect; not real LLM agent capability) |
| ws_security | **partial** | **done** (25+9 stress tests, results JSON; fixed pipeline checkpoint crash-consistency; open: serve/auth._fails unbounded, no sandbox fs namespace, training-data poisoning experiment not run) |
| ws_mathaudit | **done** | our audit kept; second account's test-run saved as `*_testrun` |
| ws_review | **TODO** (nothing built) | **done** (survey + licence notes; citations/licences UNVERIFIED, web unreachable; verified_on untouched) |

(Superseded: see table above; integration at 527 tests pass, 9 skipped. ALL 18 WORKSTREAMS MERGED. Final regression: 539 passed, 9 skipped. Final report + roadmap: docs/FINAL_REPORT.md. Results DB: `python -m vincent.improve.resultsdb import`. No agents running. Remaining work = roadmap in FINAL_REPORT.md section 4 (needs human authorisation for GPU/paid use) and open defects in section 3.) Genuinely unfinished: ws_collab, ws_reasoning, ws_autoarch, ws_gpu, ws_agents, ws_review (from scratch); ws_data tests/experiment/doc; ws_infer results JSON; ws_security results + stress tests. Then: final regression, architecture comparison report, roadmap. All agents were stopped; none are running.

## 1. Where things are
- **Integration branch:** `claude/admiring-hypatia-iloc4j`: all completed, tested work lands here (merged from workstream branches).
- **Workstream backup branches:** `claude/wip-<agentid>` on GitHub (snapshots of each worktree; may be partial, see status table).
- **Local worktrees (ephemeral container):** `.claude/worktrees/agent-<agentid>` on branch `worktree-agent-<agentid>`.
- **Rules every workstream follows:** `docs/AGENT_BRIEF.md` (env `/opt/vvenv/bin/python`, CPU etiquette, file ownership, deliverables, honesty rules).

## 2. Completed work (on the integration branch)
Phases 1-8 of the original mission: audit (`docs/00_AUDIT_AND_PLAN.md`), API auth fixes, verifiers, eval lab, data factory, intelligence engine (routing, adaptive self-consistency, calibration, memory), training framework (SFT/LoRA/QLoRA/KD/DML/DPO/GRPO/RLVR/rejection sampling/merging/curriculum/HPO/resumable trainer/estimator/HF path), OpenAI-compatible serving, license gate, Databricks notebooks 00-09, CPU experiments E1-E13. Measured results: `docs/RESULTS.md`; math: `docs/CONCEPTS.md`; GPU plan: `docs/PLAN_7DAY_VINCENT1.md`, `docs/GPU_ESTIMATES.md`. Test suite: 170 passing before the parallel phase (`/opt/vvenv/bin/python -m pytest tests -q`).

## 3. Parallel workstreams (status)
Status values: `active` (agent running), `pending` (not resumed yet; partial WIP may exist), `merged` (integrated + tests pass), `partial` (some modules merged, deliverables missing, see notes).

| WS | Topic | Owned paths | Agent id | Backup branch | Status |
|---|---|---|---|---|---|
| ws_arch | Neural architecture prototypes | `vincent/research/arch/` | a936a05b636ffbcc9 | claude/wip-a936a05b636ffbcc9 | pending (partial backup, 27KB) |
| ws_collab | Collaborative learning | `vincent/research/collab/` | a1a84342e868a964b | claude/wip-a1a84342e868a964b | **done** (12 tests, 3 seeds; all methods null vs equal-compute baselines; correction rounds suggestive only) |
| ws_reasoning | ToT/GoT/MCTS/PRM | `vincent/reasoning/` | aaa9e2db4cf31b008 | none | **done** (7 tests; simulated generator; trained PRM near chance AUC 0.40-0.54; best-of-N ties/beats tree search when a goal test exists) |
| ws_algolab | IPO/ORPO/KTO/PPO/continual/active/... | `vincent/training/algolab/` | a50202e28e093b7e7 | claude/wip-a50202e28e093b7e7 | **merged** (code, 33 tests, experiment, results, doc; see 3b) |
| ws_improve | Compounding loop + results DB | `vincent/improve/` | a3a21d90b9c1c8fef | claude/wip-a3a21d90b9c1c8fef | **merged** (code, 21 tests, experiment, results, doc; negative result, see 3b) |
| ws_merge | Fisher/RegMean/merge search | `vincent/training/merge_lab/` | afd3e1f519d56ae17 | claude/wip-afd3e1f519d56ae17 | **merged** (re-implemented from scratch, 15 tests, experiment, results, doc; see 3b) |
| ws_autoarch | NAS/BO/PBT/Pareto | `vincent/research/autoarch/` | a656c5dd055e4e119 | none | **done** (7 tests; GP-BO beats random on synthetic fns; TinyLM search differences within noise) |
| ws_data | Scaled data factory + generators | `vincent/datafactory/scale/`, `generators/` | a47345007f4ae4d8a | claude/wip-a47345007f4ae4d8a | **done** (11 tests, 38k-record benchmark, sample, doc; contamination misses word-substitution paraphrase; synthetic diversity low for tool_use/logic) |
| ws_bench | Benchmark adapters (fixtures only) | `vincent/benchmarks/` | a89e1832622450386 | claude/wip-a89e1832622450386 | **merged** (15 adapters, fixtures only, 30 tests; SWE-bench skipped w/o docker) |
| ws_memory | Memory systems | `vincent/memory/` | a2b4a74811bd44aad | claude/wip-a2b4a74811bd44aad | **done** (store/conflict/guard + extras: graph, extractor, compression, procedural; graph adds no accuracy over store) |
| ws_routing | Routing + held-out dataset | `vincent/routing/`, `data/routing/` | a161cef14bfee50d0 | claude/wip-a161cef14bfee50d0 | pending (code fetched to a scratch tree, 405-row dataset not yet pushed; tests, experiment, doc missing) |
| ws_gpu | GPU estimates/configs | `vincent/training/gpu/`, `configs/gpu/` | a0bff975901f68193 | none | **done** (12 tests, 18 configs; ESTIMATES only, nothing measured on GPU; param counts exact vs meta-device HF) |
| ws_infer | Inference infra | `vincent/serve/infra/`, `configs/serve/` | a9a58fa493f47c547 | claude/wip-a9a58fa493f47c547 | **done** (26 tests, results JSON; CPU mechanics only, vLLM/SGLang configs never run) |
| ws_knowledge | Symbolic/scientific reasoning | `vincent/knowledge/` | a7375e8760c9f8f34 | claude/wip-a7375e8760c9f8f34 | stopped; backup @1c1487f (modules merged; tests/experiment/doc to verify) |
| ws_agents | Agent runtime + sim env | `vincent/agents/` | ae00bd2a40832a800 | none | **done** (23 tests, 5 seeds; mock noisy-oracle policies, ceiling effect; not real LLM agent capability) |
| ws_security | Security + stress tests | `vincent/security/`, `tests/stress/` | a3a6b520387a5e4d8 | claude/wip-a3a6b520387a5e4d8 (branch not found 404 on 2026-12-07) | **done** (25+9 stress tests, results JSON; fixed pipeline checkpoint crash-consistency; open: serve/auth._fails unbounded, no sandbox fs namespace, training-data poisoning experiment not run) |
| ws_mathaudit | Math correctness audit (may fix existing algos) | existing modules + `tests/test_ws_mathaudit.py` | acb9698be88762b55 | claude/wip-acb9698be88762b55 | **merged** (code + tests; doc/experiment/results still missing, see 3a) |
| ws_review | Research review + license verification | `docs/research/ws_review*.md`, `licenses.yaml` notes | a70c026718bd9605b | none | **done** (survey + licence notes; citations/licences UNVERIFIED, web unreachable; verified_on untouched) |

Full assignment text for each workstream is in the coordinator transcript; the essential spec is: implement in owned dir, tests in `tests/test_<ws>.py`, experiment `experiments/<ws>.py` -> `docs/results/<ws>.json`, doc `docs/research/<ws>.md` (math, results with >=3 seeds mean+-std, limitations, GPU migration).

### 3a. ws_mathaudit integration notes (2026-12-07)
Integrated from `claude/wip-acb9698be88762b55@722b447` onto the integration branch (commits 92f5479, 2d86e24, a39ffdc, 45df53b, 8fcd902, cdacf94). Files: `vincent/training/{hpo,trainer,algos,estimator,lora,tinylm}.py`, `vincent/datafactory/dedupe.py`, `vincent/engine/reasoning.py`, `tests/test_ws_mathaudit.py`. Note the first commit message (92f5479) says everything was integrated but it carried only `hpo.py`; the remaining files arrived in the later commits.
Fixes: GradScaler overflow path (`scaler.update()` on a non-finite grad norm), early-stop best-weight restore without `ckpt_dir` (`_best_mem`), HPO NaN trial never promoted, `generate` max_len overflow guard, `upcast` never downcasts fp64, LoRA estimator optimizer double count, MinHash 2^64 multiply-add-shift with xor-shift, Calibrator doc corrections, GRPO token-level normalisation documented, `fuse_adapters` scale caveat documented.
Known gaps: `docs/research/ws_mathaudit.md` and `experiments/ws_mathaudit.py` / `docs/results/ws_mathaudit.json` were NOT on the backup branch (code comments reference the doc). Still to write. Documented-not-fixed finding: MoE aux loss is averaged over padded positions, so the total MoE loss depends on padding (CE does not).

### 3b. Integration notes for ws_improve, ws_algolab, ws_merge, ws_memory (2026-12-07)
All CPU only, 3 seeds, mean +- sample std. Full write-ups are in `docs/research/<ws>.md`; raw numbers in `docs/results/<ws>.json`. Every pushed file was verified byte-identical to the tested local copy by comparing git blob SHAs (list the directory with `fields=["name","sha"]` and compare with `git hash-object`).

- **ws_improve** (engine, skills, stats, verifiers; tests `test_ws_improve.py`, `test_ws_improve_engine.py`, 21 pass). **Negative result.** The clean targeted candidate was rejected 12 of 12 times (it forgets mastered skills by 0.15 to 0.24). The whole +2.1 point macro gain over the uniform baseline (0.276 vs 0.254) comes from a candidate labelled sabotage (`sabotage_corrupted_labels`) passing the gate in 2 of 3 seeds. The gate rejected the forgetful sabotage (no replay, 5x lr) 12 of 12 and the systematic-bias sabotage 12 of 12, but does NOT catch symmetric label noise (it is an outcome test). The verifier layer rejects 100 percent of corrupted labels when not bypassed. The pooled-item bootstrap CI is optimistic (item noise only). Part B (`autoexp`, `trials`) was missing from the backup and not re-implemented. Next engine fixes: stronger replay (`replay_min_acc` had no effect in this run), mandatory verification precondition for promotion, 5+ seeds.
- **ws_algolab** (8 modules, `test_ws_algolab.py`, 33 pass). Preference methods (DPO, IPO, KTO, SimPO) were at or below plain SFT and DPO/KTO/SimPO fell below the starting model (likelihood displacement, untuned beta/lr). RL algorithms are indistinguishable and none beat the base (budget too small). Experience replay significantly reduces forgetting (bwt -0.135 vs -0.268, p=0.025); EWC does not. Curriculum equals random order; entropy active learning +4.3 points, p=0.055. Continual part sits near the accuracy floor.
- **ws_merge** (`merge_lab/{data,training,methods}.py`, `test_ws_merge.py`, 15 pass). Fisher merge, RegMean and dev-searched coefficients do not beat uniform task arithmetic (best +0.3 points, p=0.55); lambda=1 task arithmetic is much worse (-10 points). Specialist ceiling 0.417, base 0.316, uniform merge 0.335. The backup contained only a partial dir; methods were implemented from the module doc and verified by tests.
- **ws_memory** (`text.py`, `records.py`, `retrieval.py`, `test_ws_memory.py`, 16 pass). Bug found and fixed in the backup code: tombstoned documents could be returned by dense and hybrid search when `k` exceeded the number of live documents (dense sentinel score -1 was not filtered). Regression test added. `vincent.engine.embed.HashEmbedder` is a real dependency (already on the branch). `records.py` mentions `security.WriteGuard`, which does not exist yet.

## 4. How to resume a workstream (without the original agent)
```bash
git fetch origin claude/wip-<agentid> claude/admiring-hypatia-iloc4j
git checkout -b ws-resume origin/claude/wip-<agentid>      # or origin/claude/admiring-hypatia-iloc4j if no backup
# read docs/AGENT_BRIEF.md + the WS row above; finish code/tests/experiment/doc
/opt/vvenv/bin/python -m pytest tests/test_<ws>.py -q
```
## 5. How to integrate
```bash
git checkout claude/admiring-hypatia-iloc4j
git merge --no-ff ws-resume            # owned paths are disjoint; conflicts should be rare
/opt/vvenv/bin/python -m pytest tests -q -x
git push origin claude/admiring-hypatia-iloc4j
```
Then update the status table above and `docs/RESULTS.md`.

No-clone variant (used in the 2026-12-07 recovery session, GitHub connector only): fetch files from the backup branch, run the workstream tests in a scratch venv with only the needed modules plus stubs, then `push_files` the verified files to the integration branch. The connector's token cannot open pull requests (403), so integration is by direct push to the integration branch only, never `main`.

Lessons for the no-clone variant:
- `get_file_contents` on a single file returns the content twice (a text copy and a JSON copy), which doubles token cost. Prefer listing with `fields` to get names, sizes and SHAs, and fetch single files only when you must read them.
- The signed `download_url` values from a directory listing may stop working (404) minutes later, so do not rely on `curl` of those URLs.
- Retyping data files into `push_files` can introduce transcription errors (one p-value was mistyped in `ws_algolab.json` and caught only by the SHA comparison). Always verify SHAs after a push.
- Teacher-forced accuracy equals greedy exact match in the arithmetic tasks (unit-tested), but float noise makes an exact 1e-9 equality flag false; compare to 1e-6.

## 6. Remaining coordinator tasks (after all workstreams merge)
1. Run `vincent/improve/resultsdb.py` importer over `docs/results/*.json` -> experiment results DB.
2. Architecture comparison report, consolidated docs, prioritized roadmap based on measured results.
3. Final full regression run; record counts here.
4. Write the missing ws_mathaudit deliverables (research doc, experiment, results JSON).
5. Finish ws_memory (store, consolidation, conflict resolution, security guard, experiment, doc), ws_routing, ws_bench, ws_arch, ws_data, ws_knowledge, ws_infer, ws_collab; implement ws_reasoning, ws_autoarch, ws_gpu, ws_agents, ws_security, ws_review (no backups exist).

## 7. Test log
| Date | Branch@commit | Result |
|---|---|---|
| 2026-12-07 | claude/admiring-hypatia-iloc4j@e811974 | 170 passed |
| 2026-12-07 | scratch reconstruction of cdacf94 sources (torch 2.15 CPU, scipy, sympy) | `tests/test_ws_mathaudit.py`: 32 passed, 1 warning (float() on a requires_grad tensor in `dml_loss`). Only the audited modules were present; `vincent.verifiers` and `vincent.evalab.tasks` were stubbed. |
| 2026-12-07 | scratch trees with the real training dependencies (torch CPU) | `test_ws_improve.py` + `test_ws_improve_engine.py`: 21 passed. `test_ws_algolab.py`: 33 passed. `test_ws_merge.py`: 15 passed. `test_ws_memory.py`: 16 passed. |
| 2026-12-07 | claude/admiring-hypatia-iloc4j (full suite) | NOT yet run on a complete checkout of the integration branch. |

## Serving integration of the repository agent (2026-12-07)

- `vincent/agents/provider.py`: `registry_provider(registry, model_id, ...)` adapts any `vincent.serve` registry backend
  (Mock/TinyLM/Transformers/Upstream-vLLM) to the editors' Provider signature, with hard per-call deadlines
  (`ProviderTimeout`), per-key usage charging and quota checks. CLI opt-in: `--vincent-models models.yaml --model <id>`
  on `vincent.agents.repository` and `repository_batch` (hosted path unchanged, still needs `--allow-provider-calls`).
- `vincent/serve/agent_api.py` (mounted by `create_app`): `POST /v1/agent/runs`, `GET /v1/agent/runs/{id}`,
  `GET /v1/agent/usage`. 404 unless `VINCENT_AGENT_ENABLED=1`; workspace fixed by `VINCENT_AGENT_WORKSPACE`; models
  allow-listed by `VINCENT_AGENT_MODELS`; deadlines `VINCENT_AGENT_MAX_SECONDS`/`VINCENT_AGENT_STEP_SECONDS`; returns the
  verified patch and independent check result, never applies it.
- `vincent/serve/usage.py`: per-key ledger (`VINCENT_AGENT_{TOKEN,RUN,BYTE}_QUOTA`) and telemetry
  (`VINCENT_AGENT_TELEMETRY` JSONL, `VINCENT_AGENT_RESULTSDB` ResultsDB workstream `agent_serving`).
- Editor prompt JSON now orders run-stable fields first (task, target, repository_context) for prefix caching.
- Tests: `tests/test_agent_serving.py` (17, real bubblewrap sandbox checks). Limitations: in-memory ledger/runs (lost on
  restart, per-process); timed-out backend threads keep running until the backend returns; single-file editor only.

## Step 10 storage repair

On `dev/rtx-eval-resume-owner` at `e76a136f515ab381353dad4834ca48881f738e8e`, Step 10 evaluation rows use checksummed, create-only sequential writes to separate Volume files instead of appending/fsyncing an existing Volume JSONL. Legacy replies remain in place. The evaluator replays verified chunks, refuses duplicate or corrupt records, skips recorded IDs, and gives the grader a locally merged baseline. A torn chunk currently fails closed and requires reconciliation. Missing training grids now fail closed even inside the model-load cell. Recovery retains the original scalar generator. Only the loss path can accelerate, with both-arm validation parity at 1e-4 and measured speed improvement; otherwise it uses scalar. No benchmark on physical RTX. Repaired notebook SHA-256 `5f6757e7bf101a6d10ab9bd499c87f7f9b809739914528367a5cb2b71f28185e`. Five targeted CPU tests passed.

Live checks: capabilities returned enabled, but prepare and readback for RTX parent `118065602215957` still returned INVALID_ARGUMENT. The step-900 manifest, 480/246 partial responses, and zero-cost RTX coverage are not verified live. Evaluation-only authorization registration and MCP deployment remain pending. No GPU submission or retraining. Before executing, reconcile the exact notebook pin, secondary run identity and existing checkpoint/lock/row evidence, then verify the zero-cost entitlement for the entire bounded RTX run.

## Vincent Step 10 evaluation-only MCP registration

The live CPU extension has a separate administrator-only `VINCENT_GPU_EVALUATION_GRANT` secret. With no binding, existing GPU behavior is unchanged. With the binding, GPU prepare and submit require the existing execute scope, all three execution/ACL/budget flags, and the shared Durable Object. The new route pins the secondary workspace, original parent 118065602215957, completed step 900, exact repair commit e76a136f515ab381353dad4834ca48881f738e8e and notebook source. It verifies runner-visible checkpoint manifest and commit marker, frozen selection lock, unchanged 480/246 replies, and no prior losses in the legacy files. One RTX-only task is submitted with zero retries and no fallback, guarded by the shared lease and a stable idempotency key. No caller parameters. Status uses the durable registration after expiration. A pending claim from an ambiguous submission requires reconciliation. Existing license, owner authorization and other access controls remain in force.

28 local Node regression tests passed, including a mocked successful plan and rejected wrong checkout, notebook/export, response counts, expired approval and unowned run. Cloudflare and Databricks live behavior for this new route has not been verified. No deployment, secret change, GPU submission or training occurred. File-read permission under the existing scoped OAuth token is a live deployment gate. The administrator must verify adapter tensor checksums independently, along with actual zero-cost entitlement for the whole run and any file transfer. A reference asserted by a trusted administrator is not a billing API check.

### Administrator commands

Run in a clean checkout of `dev/neural-fusion-cpu-mcp`. First run:

```bash
cd infra/vincent-gpu-mcp/live-cpu-extension
node --check worker.mjs
node --test ./*.test.mjs
databricks jobs get-run 118065602215957 -p SECONDARY --output json
```

Replace SECONDARY with the existing secondary workspace admin profile. Reconcile all current Vincent runs and record the original terminal task ID, exact checkpoint and frozen-test paths, recipe values and entitlement. Verify the selected manifest and each file checksum against the committed manifest. Obtain the original frozen lock and response file SHA-256 hashes, and the SHA-256 of decoded JUPYTER export bytes for the repaired notebook in a runner-readable Git folder pinned to e76a136f515ab381353dad4834ca48881f738e8e. Keep the original frozen test path in the binding. Confirm the dedicated runner has least-privilege read rights and authorized output access. No synthetic evidence or quota assumptions.

For deployment, use the existing Worker and compare its live module inventory and unchanged source to the checkout first. If the live code diverged, reconcile those differences before deployment. Using a locally configured Cloudflare token with Workers Scripts Write, run the content-only upload below from the same directory. It preserves current Worker settings and bindings. Record the active version before upload for rollback.

```bash
parts=(-F 'metadata={"main_module":"admin-entry.mjs"};type=application/json')
for module in ./*.mjs; do
  [[ "$module" == *.test.mjs ]] && continue
  parts+=(-F "${module#./}=@${module};type=application/javascript+module")
done
curl --fail-with-body -sS -X PUT \
  -H "Authorization: Bearer ${CLOUDFLARE_API_TOKEN:?}" \
  "${parts[@]}" \
  "https://api.cloudflare.com/client/v4/accounts/${CLOUDFLARE_ACCOUNT_ID:?}/workers/scripts/vincent-gpu-mcp/content"
```

Create `step10-grant.json` locally with the exact keys in `evaluationGrant`. Path, task, recipe and digest values must be verified as above. Set `candidate_rows=480`, `baseline_rows=246`, `loss_rows=0`, and `checkpoint_manifest_sha256=57d87b32fb7504cdc783a912a5688b0b3114356d0d021b02a7e268d16d06f4e4`. Set `zero_cost_coverage_reference` to the verified admin evidence reference. Use Unix seconds for `not_before` and `expires`, max 24-hour window, and `timeout_seconds` between 1800 and 43200 with at least that much time remaining after prepare. The only recipe keys are TRAIN_ROWS, VAL_ROWS, MAX_STEPS, GEN_MAX_NEW_TOKENS, SEED, as decimal strings. Validate the JSON before registration:

```bash
node --input-type=module -e 'import fs from "node:fs"; import {evaluationGrant} from "./evaluation-plan.mjs"; evaluationGrant(fs.readFileSync("step10-grant.json","utf8"),Math.floor(Date.now()/1000)); console.log("Grant schema valid")'
npx wrangler secret put VINCENT_GPU_EVALUATION_GRANT --name vincent-gpu-mcp < step10-grant.json
```

Call authenticated `vincent_gpu_prepare` first. Require stage evaluation, step 900, 480/246 verified, missing baseline count 234, and the expected single plan. Submit only that returned plan after entitlement and live checks pass. Use `vincent_gpu_status` for the registered run. Remove the evaluation grant after terminal reconciliation to restore generic GPU preparation. Do not use the generic training route for Step 10.

## Live Step 10 Worker deployment — 2026-12-12

Cloudflare promoted version `c1b192fc-f3ad-4ca7-939b-f99b958a2ce6` to 100% of `vincent-gpu-mcp`. Prior version for rollback: `83bab6bf-cd0d-4ab8-a605-8cc63e047186`. The content-only upload preserved all 17 bindings. The deployed baseline had changes outside the Step 10 patch, including a different frontier-priority module. The deployed release retains every previous live module byte-for-byte except worker.mjs, to which the reviewed evaluation route and bounded read adapters were applied; it adds evaluation-plan.mjs from this branch. 18 Node regression tests passed using the live module set plus that patch.

After deployment, authenticated status readback of pinned RTX readiness run `905205669370426` returned TERMINATED/SUCCESS and READY. Step 10 parent `118065602215957` and GPU prepare continue to return INVALID_ARGUMENT. Cloudflare readback confirms `VINCENT_GPU_EVALUATION_GRANT` is absent. No authority or evidence was available to independently attest the terminal Step 10 task, the checkpoint and frozen response files, or zero-cost RTX coverage. The secondary Databricks administrator must verify those items and register the exact grant per the commands above. There is no Step 10 run ID from this deployment. No GPU submitted, no retraining, and no checkpoint or response changes.

## Live Step 10 Files OAuth diagnosis

The evaluation grant is present. Cloudflare version `9922ef13-fa77-440a-b437-973ac8c379b3` is active at 100%, with all 18 bindings preserved; prior tested rollback is `fe7353e0-32ea-426d-8c5d-d88b51a754c8`. The release preserves non-evaluation live modules. Twenty CPU regression tests passed against the live module set. GitHub transport and diagnostic tests are in this branch. The prior implementation incorrectly reused its `jobs workspace` token for Unity Catalog Files. The repair requests a separate `files` token only for bounded Step 10 artifact reads, leaves the existing Jobs/Workspace token scope unchanged, and returns sanitized endpoint-stage diagnostics on prepare.

Live prepare now returns `HOLD_DATABRICKS_PREFLIGHT / CHECKPOINT_GRID / 403 / oauth`. It got past the original terminal run lookup, repository identity, and reviewed notebook export. The secondary workspace token endpoint denies issuance of the Files-scoped token before the checkpoint grid is read. The exact internal Databricks policy reason was not returned to the connector. The workspace administrator must verify whether this workspace and principal can obtain the restricted Files-scoped M2M token, and confirm its effective access to the exact registered volume. Do not substitute a broad token or change repository permissions to address this token-issuance failure. The pinned RTX readiness status remained readable after the initial scoped deployment.

Live checkpoint and reply integrity and current zero-cost coverage remain unverified. Step 10 was not submitted and has no new run ID. No model or response artifacts changed. Automatic discovery of every GPU type and generalized repair/recovery authorization remain outstanding. Existing A10G and RTX paths were preserved.

## Live Step 10 submission reconciliation

The original ambiguous result was a shared Durable Object lease for CPU queue parent `874538530242099`, rather than a Databricks submission timeout. Databricks reported that parent TERMINATED/CANCELED, with 48 terminal task attempts on a 47-task DAG (one repeated task attempt). The previous queue status reconciliation required exactly 47 attempts, so it left the lease held. The live repair releases the pinned canceled queue lease only after identifying the exact parent and job, checking all returned attempts are terminal with distinct run IDs and verifying the task list is unpaginated. The authorized CPU status operation released the lease and a fresh evaluation preflight read back `submission_registry.available`, proving no Step 10 submission had claimed the token. The repair also separates busy registry, pending claim, and transport errors; allows at most one same-token replay of an ambiguous Step 10 claim after a cooldown and unchanged grant identity; and gives the evaluation submit call a 30-second timeout. No token, hardware, and no-fallback policy changes for Step 10.

Cloudflare content-only version `ab03daa6-1d05-4be2-a3ff-f4dad76aaa0b` is at 100%; prior version `61143d85-b0fc-40c8-9687-453d28d9b17f`. All 18 bindings preserved. 23 CPU tests passed against the live module set, including stale canceled queue, ambiguity replay, pagination and foreign-lease controls. Live preflight verified checkpoint 900, 480 candidate plus 246 baseline responses, 234 missing baseline responses, and an active administrator zero-cost attestation. Exactly one Step 10 submission returned Databricks run `649730659008018`, with no replay needed. Initial status: parent RUNNING, evaluation task PENDING. No retraining or paid fallback authorized. Completion is not yet verified.

Live MCP readback subsequently verified run `649730659008018` and its registered `evaluate_step10` task both RUNNING. This confirms the evaluation task started; final metrics, completion and actual billing have not yet been verified.

## Two-workspace discovery

Cloudflare release `e249dac3-7b1c-4ebb-9557-938e6892535d` is active at 100%; rollback `0b2a3619-283d-4508-acc3-da2b6832b788`. Content-only deployment preserved all 21 bindings. The existing authenticated capabilities route now probes both workspace accounts with separate OAuth tokens. The additional workspace uses the existing VINCENT_02 bindings and a Jobs-only token. The read-only inventory returns separate bounded run samples, visible active counts and accelerator types observed on returned tasks. It does not expose credentials or run names. A workspace's run inventory does not verify remaining quota, eligibility on a GPU type or zero-cost coverage. Both live Jobs inventory probes succeeded: existing workspace 19 sampled runs, additional workspace zero visible runs. Neither sample returned accelerator metadata. 25 local CPU tests passed against the live module set plus discovery.

The additional workspace has no verified workload grant, quota/zero-cost coverage, or checkpoint destination/provenance. Second-workspace submissions, workload distribution and checkpoint copies were not enabled. Existing execution continues with its original workspace and lease. Future execution requires a reviewed job plan and separate quota ledger and must also use a cross-workspace workload identity to prevent launching the same workload in both places. Checkpoint portability requires source/destination volume proofs and manifest checksum verification plus transfer cost coverage.

The existing Step 10 run `649730659008018` now reports parent and evaluation task TERMINATED/SUCCESS. This is Databricks task state, not an independent verification of evaluation metrics or billing. No new workload was submitted and no training was restarted.

## Live terminal notebook results

Cloudflare Worker version `3124a4dd-8265-4fce-a2a8-4a51d41625f2` is active at 100%. Content-only deployment preserved all 21 bindings. 26 CPU regression tests passed using the live module set. Existing GPU status now fetches the registered terminal evaluation task's bounded notebook result, excluding raw replies and unbounded logs. Existing CPU queue status now reads bounded outputs or classifies failures for the registered GLM-5 attempts.

Live GPU status for `649730659008018`: Databricks task TERMINATED/SUCCESS; notebook verdict **FAIL** after 3.54 minutes on RTX PRO 6000 Blackwell conservative profile. Quality gate status error, classified PRECHECK_PARITY (RuntimeError); no promotion, quality claim or accuracy/loss result. Do not repeat completed training or claim an evaluation pass. Live prepare confirms checkpoint 900 and 480 candidate/246 baseline preserved and returns the existing run registration; no duplicate submitted. Live CPU status for parent `874538530242099`: TERMINATED/CANCELED; GLM-5 attempts `898025037984062` and `863389091580295` yielded no verified acquisition receipt. CPU prepare has valid execution policy and no visible active runs, but reports credit_coverage_verified=false. GLM-5 was not relaunched.

Both Jobs inventories live-readable; second account still has zero visible runs and execution disabled. Neither inventory verifies current quotas or zero-cost entitlement. Full two-account dispatch, verified checkpoint portability, independent quota enforcement, and general logs/outputs remain pending. No checkpoint, credentials, saved replies or compute jobs changed in this deployment.

## Step 10 scalar reference recovery

Recovery notebook is committed on `dev/rtx-eval-resume-owner` at `453ea2fa12756f00f5e40b0d58a2216a8e20d9a2`, SHA-256 `280350e90c396b2c4ead5c3b0877d2c425eef32babb972a23c1a591eb61a549a`. This recovery uses the existing scalar generator and scalar reference-loss implementation directly. It does not use accelerated arithmetic, change any evaluation acceptance threshold, or require an acceleration parity probe. It validates the exact 726 legacy responses and checkpoint binding, uses a new scalar execution receipt, preserves the prior receipt, and refuses to adopt any existing journal progress with an unknown arithmetic mode. Subsequent invocations using the scalar receipt skip completed IDs. Five CPU tests passed. The live notebook verdict was classified PRECHECK_PARITY; the exact internal exception message was not retrieved.

Live prepare still pins the old notebook and idempotency identity, returning existing terminal run `649730659008018`; the new notebook has not run. To activate recovery, the reviewed notebook needs a pinned runner-readable checkout and a distinct recovery registration tied to the terminal failed predecessor, exact saved inputs, and current zero-cost attestation. Do not recycle the existing token. GLM-5 was not restarted: live CPU prepare still reports credit_coverage_verified=false. Additional workspace Jobs visibility works, but execution and zero-cost quota remain unverified. No Cloudflare configuration or bindings changed and no work was submitted.

## Live scalar Step 10 registration support

Worker version `4fa3f5ae-0edf-458b-9a80-7a8d434a4302` is active at 100%, with all 21 bindings preserved. Rollback `3124a4dd-8265-4fce-a2a8-4a51d41625f2`. 27 Node regression tests passed. The existing grant schema now accepts optional `"recovery_of":649730659008018` as the only recovery predecessor. The same authenticated prepare/submit path requires the predecessor's durable registration, exact checkpoint root, terminal notebook FAIL/PRECHECK_PARITY, current grant, and live verification of original checkpoint and reply files. It pins scalar checkout `453ea2fa12756f00f5e40b0d58a2216a8e20d9a2`, the reviewed notebook bytes and canonical cell digest, and uses the distinct plan `vincent-v8-mcp-eval-step10-453ea2fa` and stable idempotency token. The default grant continues to resolve the original execution and status remains readable.

Activation uses the existing `VINCENT_GPU_EVALUATION_GRANT` binding. The secondary workspace administrator must make the scalar Git checkout runner-readable at that exact commit, set the grant's repo_root to that checkout and notebook_export_sha256 to the SHA-256 of the actual decoded JUPYTER export bytes, add recovery_of, and confirm current zero-cost coverage for the recovery in the existing attestation fields. Preserve the original checkpoint, run/task lineage, frozen evaluation path, response hashes and recipe. Then use the existing secret-registration command above, and only submit if prepare returns the new plan with checkpoint 900 and 480/246 preserved. Live prepare still returns the original pinned registration; the recovery did not launch and has no run ID. GLM-5 CPU coverage remains unverified; the second workspace still passes live read access only. No training or compute jobs were submitted.

## December 13 live execution boundary

Authenticated inventory probes succeeded for both Vincent workspaces. Existing workspace returned 25 sampled runs and the additional workspace zero. Neither exposed current quota or zero-cost evidence. Existing CPU preflight inventory was readable and still reports credit_coverage_verified=false; additional-workspace execution remains disabled. Neither generic CPU execution nor second-workspace GPU execution was enabled or tested with compute. No credential changes, GLM-5 submission or training restart occurred. See AGENTS.md for durable cross-chat operating rules.


## 2026-12-13 — atomic coordinator deployed and verified

MCP source commit 37106821384ae6bddf1c82ec48269c91849bf581, CI 49083716263: 152/152 tests pass (69 legacy, 83 General), scoring fixture passes. Production GPU version 10d60b22-5924-49fb-9a92-b31b450bc50a, General version 686a9200-44cd-467b-bb76-1be3033f4a07, each at 100%, existing auth/bindings/runtime unchanged. Actual isolated Durable Object smoke v2 passed atomic contention, duplicate and digest protection, cancellation journaling, uncertain hold and terminal reconciliation using synthetic IDs only. Added crash-recovery coverage for partial terminal writes and partial run registration; regression verified. Readiness v5 confirms scoped General OAuth, effective runner and prior CPU checksum, both production registries IDLE and zero visible active runs. Existing historical GPU evaluation 796271048415010 was verified TERMINATED/SUCCESS at provider level; its promotion gate remains failed. No new Databricks compute or provider cancellation tested in this turn; do not repeat completed probe or prior evaluation. General execution remains disabled and workload registry empty, with old free-only policy; remote provider capacity, shared-volume cross-worker access, bounded cost/rate evidence and workspace-wide inventory attestation unresolved. Existing GPU/CPU fixed workflows preserved. File-independent execution cannot yet be activated; verified source rights/lineage/native graph, external dataset admission and actual unified checkpoint remain pending. All 27 models, 29 datasets, prior checkpoints retained. No main or Rupaiyya changes. See COORDINATOR_DEPLOYMENT_RECEIPT.json.


## 2026-12-13 — registered native GPU preflight reconciliation

Fresh read-only General Workflow instance `cf_9c423da82086e0a5219b442be14d639fd90967e2fbd1c8648f49a92a16c6ef3b` completed successfully. OAuth, job read, effective CPU runner, and the 151,552-byte volume read/write checksum passed; active runs 0; General and legacy journals IDLE. It still reports `remote_quota_verified=false`, `compute_budget_verified=false`, `global_coordination_verified=false`, and `execution_enabled=false`. General's legacy registry and GPU Worker's legacy registry are the same Durable Object namespace (`ea2d2841e4304e2fb88385875c262d08`); General's new journal is `24417c97ecc94c55889c015497ba2183`.

Databricks job 721781345840708 is registered, pinned to commit 168fc27e8adf4ac7f3e3f72c9a499ea1bb1a88b9, GPU_1xRTX6000, 600 seconds, no retry/schedule. No compute run was submitted. The deployed General Worker has an empty standing workload registry and does not include repository modules `saved-job-launcher.mjs` or `trusted-readiness.mjs`; its generic path submits a new job payload rather than the registered job. The old GPU MCP still only prepares historical evaluation run 796271048415010, whose provider state is SUCCESS but quality report FAIL/UnicodeDecodeError.

Exact remaining actions: grant General executor principal `15e99066-240e-4337-9ba3-c3bfdc164ed7` `CAN_MANAGE_RUN` on job 721781345840708 and verify with `GET /api/2.0/permissions/jobs/721781345840708`; retain run-as principal `25bdd244-46f5-4d44-a661-d040d7624235`. Have Databricks/cloud account admin provide zero-charge coverage for the RTX run under the current free-only policy, or obtain owner approval of a maximum paid amount and deploy an enforced cap path. Budgets and serverless rate limits are not hard total-spend caps. Have storage admin identify the cloud backing location for `/Volumes/workspace/default/vincent_checkpoints` and verify bytes sufficient for the staged manifest; Unity Catalog quotas do not report byte capacity. Integrate the saved-job launcher/trusted-readiness adapter, pin the exact job/settings and artifact digests in `VINCENT_GENERAL_STANDING_POLICY.workloads`, and change `VINCENT_GENERAL_EXECUTION_ENABLED` to `true` only when all trusted gates pass. No settings were toggled, no compute or artifacts staged, and no checkpoints changed.

Official references: https://docs.databricks.com/aws/en/admin/usage/ ; https://docs.databricks.com/aws/en/resources/manage-resource-quotas ; https://docs.databricks.com/aws/en/sql/language-manual/sql-ref-volumes .

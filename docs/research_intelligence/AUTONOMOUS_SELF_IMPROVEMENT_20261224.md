# Autonomous Intelligence and Controlled Self-Improvement (2026-12-24)

## Owner Authorization

Permanent owner authorization (2026-12-24) activates:
- **PR #102** (`98bd71e`, CI run `51624521781`) merged to `main` (`ee2ddaa`), establishing Inferaft (`https://inferaft.com/v1`, `deepseek-v4.1-flash`) as Vincent's primary external intelligence engine.
- **Controlled autonomous source modification** on non-protected public Python modules under `vincent/`, using the existing 5-minute `vincent-autonomous-controller.yml` cron and `workflow_run` continuation (zero new schedulers, zero GPU, zero paid inference, zero additional Databricks jobs, zero Vercel deployment).

## Implemented Safeguards and Architecture

- **Strict free-only provider routing (`vincent/external_coding/providers.py`, workflow)**:
  - `build_default_coding_client(..., require_verified_free=True)` defaults to `True`.
  - Unverified fallback providers (`gemini`, `groq`, and unconfirmed `databricks`) are disabled by default.
  - `external-coding-propose` receives only `INFERAFT_API_KEY` and `OPENROUTER_API_KEY` (strictly `:free` / `openrouter/free` models).
- **Exact cross-run concurrent quota accounting (`vincent/external_coding/quota.py`)**:
  - Schema v2 (`inferaft-quota.json`) preserves backward compatibility with schema v1 and upgrades cleanly without losing usage.
  - Tracks per-run buckets (`run_usage`) so distinct concurrent workflow runs sum accurately instead of undercounting via `max()`, while re-merging the same `run_id` remains idempotent.
  - Preserves 5,000,000 daily free allowance (UTC `00:00` reset), 3,000,000 Vincent daily cap, 2,000,000 personal reserve, sticky `billing_blocked`, and conservative expiry charging.
  - `ensure_safe_to_claim()` fails closed before claiming tasks when quota state is corrupt, billing-blocked, malformed, or exhausted.
  - `worker.command_record` fails closed (`QUOTA_STATE_UNAVAILABLE`, exit 1) on quota merge errors instead of swallowing exceptions.
- **Real AST weakness discovery (`vincent/external_coding/discovery.py`)**:
  - `scan_weaknesses()` detects `mutable_default_arg`, `bare_except`, `except_pass`, `nested_loop`, `open_call_review`, `assert_in_prod`, and `nan_equality` without executing untrusted code.
  - Ranks novel experiments using weakness severity alongside complexity, test association, and prior outcomes.
- **Controlled auto-merge and rollback (`vincent/external_coding/automerge.py`, `worker.py`)**:
  - Protected paths requiring human approval: `.github/`, `vincent/external_coding/`, `vincent/security/`, `vincent/neural_fusion/`, `vincent/checkpoint_sync.py`, `vincent/native_expansion.py`, `vincent/progressive_unfreeze.py`, `scripts/vincent_native_v9b*`, `scripts/vercel_release_guard.py`, `scripts/vincent_autonomy.py`, `scripts/vincent_controller.py`, `tests/`, `configs/`, `data/`, `deploy/`, `AGENTS.md`, `CLAUDE.md`, `HANDOFF.md`, `vercel.json`, `owner-policy.json`, `inferaft-quota.json`, `requirements*.txt`, and weight/secret extensions (`.pt`, `.bin`, `.safetensors`, `.gguf`, `.npz`, `.ckpt`, `.onnx`, `.pem`, `.key`, `.env`).
  - Independent blind acceptance test generation runs *before* `pipeline.propose()` so the acceptance test never sees the candidate patch; AST-validated via `validate_acceptance_test_source()` and executed against both unmodified baseline and patched candidate inside `docker-network-none-read-only`.
  - Auto-merge requires enabled v3 standing policy (`auto_merge_low_risk: true`), zero protected paths, patch line limit, `review_verdict == "PASS"`, exact receipt digests, OS isolation (`docker-network-none-read-only`), safe quota snapshot, and measurable improvement (blind acceptance baseline FAIL to candidate PASS, `REPRODUCIBLE_REGRESSION_FIXED`, `MEASURED_TEST_WORKLOAD_SPEEDUP`, or benchmark throughput gain >= 2%).
  - Merges via `--no-ff` with audit trailers (`Vincent-Auto-Merge`, `Task-ID`, `Patch-SHA256`, `Base-SHA`, `Candidate-Commit`, `Parent-SHA`, `Provider`, `Improvement-Evidence`).
  - `worker monitor` verifies unverified auto-merge commits on `main`; on failure, runs `rollback_commit()` (`git revert --no-edit -m 1`), records `AUTO_ROLLED_BACK`, and permanently blocks re-merging the same `patch_sha256`.
- **Standing Policy v3 (`vincent/external_coding/standing.py`)**:
  - Supports `schema_version: 3`, `policy_id: vincent-external-research-20261224-v2-deepseek`, `billing_status: VERIFIED_FREE`, `auto_merge_low_risk: true`, and `ignore_legacy_databricks_holds: true` so historical Databricks holds stay preserved without blocking Inferaft DeepSeek V4.1 Flash.

## Preserved Work and Boundaries

- Native 617M weights, original checkpoints, Claude Databricks research, Free ChatGPT `vincent/neural_fusion/` work, and `vercel.json` (`git.deploymentEnabled: false`) remain untouched.
- External personal usage on Inferaft is still not exposed in HTTP response headers (`telemetry_present: false`, `quota_basis: LOCAL_ACCOUNTING`); local durable `inferaft-quota.json` enforces the 3M Vincent cap strictly.

## Live Verification Receipts (2026-12-24)

- PR [#102](https://github.com/ahmednabeelshah/vincent-ai/pull/102) (`98bd71e`, CI `51624521781` SUCCESS) merged to `main` at `ee2ddaa`.
- PR [#104](https://github.com/ahmednabeelshah/vincent-ai/pull/104) (`086d12e`, CI `51636460964` 6/6 jobs SUCCESS, incl. Docker `network=none` read-only sandbox) merged to `main` at `18679d4`.
- Live-run fixes pushed to `main`: `c30c3e6` (verification `max_tokens: 12_288`, `openrouter/free`, single-scope structured marker parsing, meta-test exclusion) and `411578d` (wall-clock SSE stream deadline, 90s blind acceptance budget, 15m propose job timeout).
- Controller run `51635359209` (`ee2ddaa`): SUCCESS.
- Live DeepSeek cycle `51637109915` (`18679d4`): `auto-research-89185d26b90c5c7822fe466877959bbb` (`vincent/reasoning/reward.py:RewardModel`), 7 Inferaft calls, `62,212` tokens, `PATCH_TRUNCATED_RESPONSE` (fixed in `c30c3e6`).
- Live DeepSeek cycle `51637948681` (`c30c3e6`): `auto-research-9ff38595189af65bd17999acb1688ad9` (`vincent/research/collab/correction.py:run_rounds`), 10m SSE stream hang (fixed in `411578d`).
- Live DeepSeek cycle `51639887774` (`411578d`): `auto-research-77d9e5bd319fc1c1aa1e7031acdffe8e` (`vincent/datafactory/generators/checks.py:balance`), SSE timeout cleanly bounded (`22,062` uncertain tokens charged), valid structured patch `90e6e14aa451...` on first attempt, blocked fail-closed by `SECURITY_VALIDATION` at `static_validation`.
- Durable quota ledger (`inferaft-quota.json` schema v2): `135,868` used, `2,864,132` safe remaining (3M cap, 2M personal reserve untouched), `billing_blocked: false`, `quota_merge_error: null`.

## Remaining Limitations and Owner Action

- First live auto-merge on `main` is pending: `51639887774` triggered a fail-closed `SECURITY_VALIDATION` hold on `auto-research-77d9e5bd319fc1c1aa1e7031acdffe8e`, which paused standing auto-research (`PROVIDER_OR_SECURITY_HOLD`). Review and clear that hold to let the next scheduled cycle proceed to the first live auto-merge.
- Inferaft response headers do not expose external personal token usage (`telemetry_present: false`).

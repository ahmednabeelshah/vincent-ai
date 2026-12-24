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

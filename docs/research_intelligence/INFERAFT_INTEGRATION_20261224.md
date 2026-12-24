# Inferaft Primary External Coding Integration (2026-12-24)

## Summary

Integrated Inferaft (`https://inferaft.com/v1`, model `deepseek-v4.1-flash`, checkpoint `DeepSeek V4.1 Flash 1214`, context `1,048,560`, max output `393,216`) as Vincent AI's primary external coding, reasoning, debugging, verification, and research provider, reusing the existing autonomous controller and GitHub Actions workflow infrastructure with zero additional scheduler and zero paid compute.

## Components

- `vincent/external_coding/quota.py`: Durable `DailyTokenLedger` backed by `inferaft-quota.json` with `fcntl.flock` advisory locking and atomic temp-file replacement. Enforces 5,000,000 daily free allowance (UTC `00:00` reset), 3,000,000 Vincent cap, and 2,000,000 personal reserve. Supports atomic reservations, conservative expiry charging, shared external usage reconciliation from numeric rate-limit/quota headers, sticky billing-block persistence, and fail-closed handling for malformed telemetry or corrupt ledger state.
- `vincent/external_coding/inferaft.py`: `InferaftClient` supporting task-dependent `REASONING_PROFILES` (`high` for reasoning/debugging/research, `medium` for coding, `low` for verification), non-lossy `optimize_context_messages`, SSE streaming (`parse_sse_stream`) with hidden reasoning stripping, structured JSON `response_format`, safe bounded read-only `SafeToolExecutor` (`list_public_files`, `read_public_file`, `inspect_ast_symbols`), bounded HTTP 429 retry with `Retry-After`, graceful compatibility fallback for optional request parameters, and HTTP 402 billing fail-closed blocks.
- `vincent/external_coding/providers.py`: `FallbackCodingClient` and `build_default_coding_client` routing `inferaft` first, then existing authorized fallback providers (`databricks`, `openrouter` restricted strictly to `:free` / `openrouter/free`, `gemini`, `groq`). Never falls back across `request_guard` revocation or secret-detection errors. Never initiates paid inference or upgrades plans.
- `vincent/external_coding/pipeline.py`: Requests `response_format={"type": "json_object"}` during the independent review stage when supported by the provider while preserving all patch validation, AST, static check, regeneration, and correction gates.
- `vincent/external_coding/standing.py`: Recognizes `deepseek-v4.1-flash` and approved free fallback models in `live_verified`, adds `QUOTA_UNKNOWN_FAIL_CLOSED` and `QUOTA_STATE_UNAVAILABLE` hold codes, and prevents Databricks-only model routing overrides from firing when Inferaft is primary.
- `vincent/external_coding/worker.py`: Wires `build_default_coding_client` into `command_propose` while keeping `DatabricksClient` compatibility for existing offline mocks; adds `quota-status` subcommand; persists `primary_provider`, `fallback_events`, and `quota_snapshot` in candidate/failure/receipt metadata; merges exported `inferaft-quota.json` conservatively during `command_record`.
- `.github/workflows/vincent-autonomous-controller.yml`: Fixes the YAML syntax error on line 110 (`cancel-in-progress: false # The reusable workflow`) that caused recent controller runs to fail, and adds `test_external_coding_inferaft.py` to contract checks.
- `.github/workflows/vincent-unified-experiment-queue.yml`: Adds `INFERAFT_API_KEY` and authorized fallback secrets to `external-coding-propose` only (keeping `external-coding-test` credential-free), persists `inferaft-quota.json` on `research/vincent-external-coding-state` in `external-coding-publish`, and adds the PR-branch-gated `inferaft-live-verification` job.
- `scripts/verify_inferaft_integration.py`: Bounded, sanitized live verification harness testing authentication, free-plan eligibility, streaming, structured output, reasoning, read-only tool calling, and a genuine isolated coding task (independent baseline failure followed by candidate pass in Docker `network=none` read-only sandbox).
- `tests/test_external_coding_inferaft.py`: Comprehensive offline test suite covering quota exhaustion, UTC midnight reset, shared external telemetry, malformed/corrupt fail-closed handling, concurrent reservations, streaming SSE, reasoning stripping, structured JSON, tool calling, auth failure, HTTP 429 retry, timeout, HTTP 402 billing block, fallback routing, guard non-bypass, paid-model rejection, standing activation, and worker quota merge.

## Safety and Isolation

- Native 617.43M architecture, original checkpoints, Claude Databricks research, `vincent/frontier_autonomy/`, and `vercel.json` (`git.deploymentEnabled: false`) remain untouched.
- No new scheduler created; existing 5-minute `vincent-autonomous-controller.yml` cron and `workflow_run` continuation are reused.
- No auto-merge of unreviewed generated code; candidates stop at `AWAITING_HUMAN_REVIEW`.
- No API keys, prompts, hidden reasoning traces, or private checkpoints are written to logs, receipts, or artifacts.

## Live Verification Receipts

- PR: [#102](https://github.com/ahmednabeelshah/vincent-ai/pull/102), branch `research/inferaft-integration-20261224`, verified code commit `90ea4d2`.
- GitHub Actions run [51624230298](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51624230298): all 7 jobs SUCCESS (`contracts` 50s, `inferaft-live-verification` 57s, `external-coding-offline-output` 4s, `external-coding-offline-isolation` 52s, `external-coding-offline-admission` 37s, `external-coding-offline-publish` 8s, `external-coding-offline-receipt` 4s).
- Artifact `inferaft-live-verification-51624230298` (`inferaft-verify-receipt.json`):
  - Auth and free-plan eligibility: `authenticated: true`, `free_plan_eligible: true`, HTTP 200, `/models` OK, `deepseek-v4.1-flash` found (0.674s).
  - Capabilities: streaming `ok: true` (0.823s, reasoning stripped), structured JSON `ok: true` (`structured_valid: true`, 2.633s), reasoning `ok: true` (1.066s), read-only tool calling `ok: true` (`tool_calls_executed: 2`, 3.157s).
  - Isolated E2E coding task (`inferaft-live-clamp-001`): baseline FAIL (`returncode: 1`, `docker-network-none-read-only`), candidate PASS (`returncode: 0`, `docker-network-none-read-only`), `main_unchanged: true`, `primary_provider: "inferaft"`, `patch_sha256: 68c3b04c15416a462cd81ec7bc84ee1ed7f6f5b0d0884282edcb607d0dd0da1f`, `published_commit: 328c8eb6393ae048289c1a19cf16f98ee157baa4`, `receipt_status: AWAITING_HUMAN_REVIEW`.
  - Total tokens consumed across capability probes + E2E task: 7,717 (3,769 probes + 3,948 E2E).
- Provider telemetry note: Inferaft HTTP responses omitted numeric rate-limit/quota headers (`telemetry_present: false`, `quota_basis: LOCAL_ACCOUNTING`). Vincent therefore enforces its 3M daily cap strictly via durable local `inferaft-quota.json` with atomic locking, conservative expiry charging, UTC `00:00` reset, and HTTP 429/402 guards; external personal usage is not exposed by Inferaft response headers.
- Existing controller bug fixed: `.github/workflows/vincent-autonomous-controller.yml` line 110 (`cancel-in-progress: false # The reusable workflow`) restored valid YAML so scheduled 5-minute continuation and `workflow_run` continuation execute after merge.


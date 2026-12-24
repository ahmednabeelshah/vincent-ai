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

To be populated after PR CI run completes.

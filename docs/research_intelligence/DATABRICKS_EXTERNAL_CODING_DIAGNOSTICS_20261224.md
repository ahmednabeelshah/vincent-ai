# Databricks External Coding Diagnostics Repair

Date: 2026-12-24

## Change record

- PR: [#64](https://github.com/ahmednabeelshah/vincent-ai/pull/64)
- Merge commit: `af341892bb78f424cb52ccec6763f4c8b2e770f0`
- CI: [51491985457](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51491985457), success.
- Final test counts: external coding engine 36/36, workflow gate 4/4, evolution 9/9, native feedback 1/1, autonomy 13/13, frontier autonomy 8/8.

## Diagnostic schema

Each Databricks request is recorded with only:
- `stage`: analysis, context_summary, generation, review or correction.
- `model`: exact registered model identifier.
- `http_status`: integer when an HTTP response exists, otherwise null.
- `input_tokens`, `output_tokens`: provider-reported counts where available, otherwise conservative input estimate / zero.
- `completion_status`: COMPLETED, CONTINUATION_REQUIRED, NO_FINAL_TEXT_CONTINUATION or FAILED.
- `error_category`: bounded category, never raw exception text.

Failure artifacts aggregate request count and token totals, and record whether generation, review and correction completed. Candidate metadata carries the same successful request diagnostics.

Categories distinguish QUOTA, AUTH_OR_PERMISSION, CONTEXT, MODEL_RESPONSE, MODEL_UNAVAILABLE, PROVIDER, TRANSPORT, PATCH_VALIDATION, REVIEW and ENGINE. HTTP 429 is terminal. Quota, authentication, permission and transport errors do not invoke fallback models.

## Security boundaries

Diagnostics do not serialize prompts, user task content, model outputs, response bodies, reasoning fields, exception messages, credentials, private checkpoints or neural-bank content. The existing public-context and editable-path allowlists remain in force. Model routing, fallback semantics, provider-native continuation and cumulative token usage are preserved.

## Offline regression evidence

The final CI run exercises malformed JSON response, empty output, HTTP 429, timeout, invalid patch category, review failure category, review-driven correction, and length continuation with cumulative usage. The request-receipt tests assert model identity, HTTP status, error category, and completion state. No provider request occurs during these tests.

## Existing task recovery

Task `fpoc-persist-compiled-artifacts-001` is now `REPAIR_PENDING`. The queue retains its previous `ENGINE_FAILURE` code and records prior run IDs `51489479617` and `51489727468`. The journal is also `REPAIR_PENDING` with no active lease. Previous receipt artifacts were preserved, including `receipts/51489479617.json`.

## Live execution status

No additional live Databricks request was submitted by this session. The connected GitHub tool supports Actions run and log reads but exposes no workflow_dispatch operation. The owner must manually dispatch `Vincent Unified continuous research` from main and provide the run ID for independent verification. Keep `VINCENT_DATABRICKS_OWNER_AUTHORIZED=true` and `VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED=false`. Stop on quota exhaustion or billing/auth/permission failures. Do not enable recurring inference until generation, review, correction, independent CPU testing and candidate publication all succeed.

Claude's controller, completion watcher, native checkpoints, neural banks and production deployment were not modified.

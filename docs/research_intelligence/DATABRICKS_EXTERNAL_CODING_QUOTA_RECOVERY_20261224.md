# Databricks External Coding — Quota Recovery and Activation Gate

Date: 2026-12-24 IST  
Branch: research/quota-aware-external-coding-20261224  
Base: 962d775a198fb10c5a22aab21bf73de89c8aedf1

## Implementation

The optional Databricks lane now persists retry eligibility instead of retrying provider requests in-process.

- HTTP 429, quota and RESOURCE_EXHAUSTED responses are classified as quota responses. Automatic cooldown is permitted only when the provider gives retry/reset timing or clearly identifies a short-term REQUEST_LIMIT_EXCEEDED/rate-limit condition. RESOURCE_EXHAUSTED without a reset remains PROVIDER_HOLD; it is not blindly retried.
- HTTP 503 and TEMPORARILY_UNAVAILABLE are treated as temporary provider outages. Databricks API guidance identifies 503 as transient and recommends exponential backoff, honoring RetryInfo.retry_delay where present.
- 401/403, 404 except the existing registered model-not-found fallback, 504, ambiguous timeouts/transports, and other provider errors do not trigger quota fallback or blind retries. 404 keeps its prior role-specific allowlisted fallback. 429/503 never switch to another model.
- The worker records PROVIDER_COOLDOWN only for retry-eligible 429 responses and documented 503 outages, storing the eligible resume status (QUEUED or REPAIR_PENDING), provider retry/reset metadata, and attempt number. Exhausted quotas without a reset remain on PROVIDER_HOLD. Queue entries and prior CPU-repair files are retained; the active lease is released.
- The next claim checks the persisted deadline. It does not claim before the provider reset and resumes the original status after the deadline. If the provider gives no reset instruction, deterministic exponential backoff starts at 15 minutes and is capped at 24 hours. The 15-minute minimum also aligns short Retry-After values to the existing cycle cadence and avoids request storms.
- No request loop sleeps or retries. No quota response triggers model fallback. Existing single-task lease, fingerprint deduplication, concurrency serialization, separate credential-free CPU test, and isolated candidate publication gates remain in place.
- Existing role-based reasoning/coding model selection and model-not-found-only fallbacks remain unchanged. No new provider or model route is enabled.

The cooldown state resumes when the external-coding claim stage is invoked after its retry deadline. It is now invoked through workflow_call by the existing five-minute vincent-autonomous-controller.yml schedule; no new scheduler or cron is created. The separate 15-minute Databricks completion watcher owned by Claude is not edited or reused. The reusable call skips the unified workflow's native cycle job and runs alongside the controller's independent scan.

## Zero-cost gate

The workflow requires VINCENT_DATABRICKS_OWNER_AUTHORIZED == true and an explicitly configured VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED value (true or false); an unset value blocks. True is the owner's zero-cost attestation. False records unverified pricing and is accepted only when the exact queue task carries owner_authorized=true, an exact authorized_task_id, cost_risk_accepted=true and maximum_live_cycles=1. The owner explicitly accepted possible primary Databricks inference charges for one live test task; this is not a claim of zero cost or a standing cost waiver. The billing variable remains false.

Databricks Free Edition is documented as a no-cost workspace subject to fair-use quotas, but that documentation does not promise that Foundation Model API inference tokens are free. Foundation Model APIs offer pay-per-token and provisioned-throughput modes. The published price table lists positive pay-per-token rates for the configured Qwen 3.5 122B, GPT-OSS and Llama model services. The API's quota guidance also distinguishes throttling from quota exhaustion; 429/RESOURCE_EXHAUSTED can take hours to recover and may have billing implications.

Official references reviewed:
- https://docs.databricks.com/aws/en/getting-started/free-edition-limitations
- https://docs.databricks.com/aws/en/machine-learning/foundation-model-apis/
- https://docs.databricks.com/api/account/errors
- https://docs.databricks.com/aws/en/machine-learning/foundation-model-apis/limits
- https://www.databricks.com/product/pricing/foundation-model-serving

No available repository or connector evidence proves that all configured model input/output tokens, inference SKUs, Gateway features, taxes or other charges are offset to ₹0. The current one-shot owner authorization explicitly accepts that uncertainty for the primary Databricks models only. No account upgrade, external paid fallback provider, or quota bypass is allowed. Future tasks require their own task-scoped owner authorization; the current task is limited to one logical cycle, including provider cooldown recovery.

## Controlled verification

Offline test coverage added for:
- HTTP 429 extraction of Retry-After and quota classification.
- HTTP 503/TEMPORARILY_UNAVAILABLE extraction and terminal behavior without model fallback.
- Structured RetryInfo retry_delay parsing.
- Persisting a provider cooldown and refusing early claims.
- Resuming the same REPAIR_PENDING item only after its recorded reset while retaining patch and feedback.
- A mocked model-backed proposal followed by the existing credential-free isolated CPU test, isolated candidate push, and human-review receipt.

The deterministic tests use synthetic fixtures and a mocked model pipeline; they do not consume Databricks inference tokens. Final branch CI on code head 6d93de11364565c2359589a88128245e94c18175 passed:
- Controller run 51520790778: 109 tests (15 + 13 + 14 + 6 + 54 + 7).
- Unified run 51520790549 and duplicate run 51520799106: 92 tests each (9 + 1 + 13 + 8 + 54 + 7).
- Reusable-workflow wiring run 51520357160 successfully invoked the unified workflow from the existing controller; caller contracts passed 106 tests and reusable contracts passed 89 tests. The native cycle and external claim/propose/test/publish jobs were skipped by feature-branch/main-only guards.
No Databricks inference was invoked by any feature-branch CI run. The live claim remains main-only and is scheduled by the existing five-minute controller after merge.

## Boundaries and activation decision

No live Databricks inference has been invoked in this activation attempt yet. No provider settings, native checkpoints, neural banks, Claude controller/watcher or production deployment have been changed. The existing controller cadence is reused; no new scheduler was added.

The existing GitHub CPU/native research path remains independent and unchanged. External coding is an optional reusable job in the existing five-minute controller. The current queue authorizes only external-coding-cooldown-inspection-001 for one logical live cycle. After success or terminal failure, the task is held for human review; future tasks need their own owner authorization. No separate scheduler is added.

Pre-merge safety: main remains unchanged until PR #69 is merged. Feature-branch CI runs offline contracts only; the live external claim is restricted to main and the existing controller schedule/manual dispatch. The queued task is stored on the persistent state branch and cannot be claimed from this feature branch.

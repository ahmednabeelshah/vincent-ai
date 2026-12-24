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

The cooldown state resumes when the external-coding claim stage is invoked after its retry deadline. The repository currently has no separate non-Claude 15-minute dispatcher for this lane. The only */15-minute workflow is the existing Databricks completion watcher owned by Claude; it was not edited or reused. Therefore this change does not claim that a recurring wake-up trigger has been activated.

## Zero-cost gate

Live inference remains disabled. The workflow now requires both:
- VINCENT_DATABRICKS_OWNER_AUTHORIZED == true
- VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED == true

The second value is an owner attestation and must be backed by account-level evidence. It is not inferred from a Free Edition account label, model catalog visibility, endpoint discovery, or a successful read-only Gateway request.

Databricks Free Edition is documented as a no-cost workspace subject to fair-use quotas, but that documentation does not promise that Foundation Model API inference tokens are free. Foundation Model APIs offer pay-per-token and provisioned-throughput modes. The published price table lists positive pay-per-token rates for the configured Qwen 3.5 122B, GPT-OSS and Llama model services. The API's quota guidance also distinguishes throttling from quota exhaustion; 429/RESOURCE_EXHAUSTED can take hours to recover and may have billing implications.

Official references reviewed:
- https://docs.databricks.com/aws/en/getting-started/free-edition-limitations
- https://docs.databricks.com/aws/en/machine-learning/foundation-model-apis/
- https://docs.databricks.com/api/account/errors
- https://docs.databricks.com/aws/en/machine-learning/foundation-model-apis/limits
- https://www.databricks.com/product/pricing/foundation-model-serving

No available repository or connector evidence proves that all configured model input/output tokens, inference SKUs, Gateway features, taxes or other charges are offset to ₹0. Keep VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED=false until an owner-visible billing/usage record establishes that exact coverage. The positive gate above means an unset or false value fails closed.

## Controlled verification

Offline test coverage added for:
- HTTP 429 extraction of Retry-After and quota classification.
- HTTP 503/TEMPORARILY_UNAVAILABLE extraction and terminal behavior without model fallback.
- Structured RetryInfo retry_delay parsing.
- Persisting a provider cooldown and refusing early claims.
- Resuming the same REPAIR_PENDING item only after its recorded reset while retaining patch and feedback.
- A mocked model-backed proposal followed by the existing credential-free isolated CPU test, isolated candidate push, and human-review receipt.

The end-to-end test uses synthetic fixtures and a mocked model pipeline. It consumes no Databricks inference tokens and is not evidence of live model permission, inference coverage or a live provider recovery. GitHub Actions run 51517728476 completed successfully on tested code head f08988ae1910a27cc01eea2976303555e609507e (workflow run 615, contracts job). The external-coding engine suite passed 47/47, workflow gate suite 5/5, and native research contract suites passed 31/31 (9 + 1 + 13 + 8), for 83 passing tests total. The full contracts job conclusion was success. On the research-branch push, the native research cycle and all external-coding jobs were skipped by their main/manual-dispatch guards. The test run did not invoke Databricks inference.

## Boundaries and activation decision

No live Databricks inference, task claim, candidate, recurring dispatch, provider setting, native checkpoint, neural bank, Claude controller/watcher, native research workflow, production deployment, or paid resource was changed or invoked.

The existing GitHub CPU/native research path remains independent and unchanged. External coding remains optional and skipped unless the verified zero-cost gate and owner authorization both pass. A distinct non-Claude recurring dispatcher and one successful live, zero-cost, independently CPU-validated first cycle remain prerequisites for recurring activation. No schedule has been added or enabled in this change.

Pre-merge safety note: main is unchanged and its current manual external-coding claim predicate still checks VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED == 'false'. The true-only zero-cost predicate is in this unmerged draft PR only. Do not manually dispatch the main workflow while billing coverage is unverified. Review and merge the fail-closed guard correction before any future activation.

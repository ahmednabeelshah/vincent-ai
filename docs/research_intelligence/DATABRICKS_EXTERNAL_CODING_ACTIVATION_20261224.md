# Databricks External Coding Engine Activation Receipt

Date: 2026-12-24 IST
Engine branch: research/databricks-external-coding-engine-20261224
Target research branch: research/cpu-inference-fpoc-20261224

## Activation outcome

The engine remains disabled. The regenerated GitHub token now passes the read-only Unity Gateway model discovery request. Workspace model discovery succeeded, but per-model query permission and zero-total-cost entitlement are not established. The owner-provided repository variable VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED remains false. No model inference request was made.

## Authentication receipts

Credential-safe GitHub Actions probes checked only secret presence and made HTTP GET requests. They did not send prompts or execute model inference.

- Run 51479521926: DATABRICKS_TOKEN_PRESENT=true; Unity Catalog model-service list returned HTTP 401.
- Run 51479631683: secret present; GET /ai-gateway/mlflow/v1/models returned HTTP 401.
- Run 51479917754: same Gateway HTTP 401; offline contracts passed.
- The token value and response bodies were never printed. No inference, token count or billing event was intentionally generated.

A separate existing Databricks MCP OAuth connection probe returned databricks_oauth_verified=true and verified read access to registered run 685738115387835. This is a different credential path and does not validate the GitHub DATABRICKS_TOKEN secret.

The workspace model-service inventory could not be read because the token returned 401. Catalog documentation is not treated as workspace entitlement or endpoint connectivity.

## Required credential repair

1. In the exact Databricks workspace, open Settings → Developer → Access tokens.
2. Create a new token for the same workspace. For the workspace /ai-gateway/ route, Databricks documents the least-privilege ai-gateway token scope. Confirm the token is active and not expired.
3. In GitHub, open Settings → Secrets and variables → Actions → Secrets → DATABRICKS_TOKEN, replace the value, and save. Never paste the token into an issue, workflow file, log or chat.
4. The next read-only probe will verify the token. A 401 must remain a hard hold. A successful workspace model listing still does not prove model-specific EXECUTE permission; inspect each model service's access in Unity Gateway.

## Cost admission

No programmatic zero-cost entitlement was available through the connected GitHub or Databricks read interfaces. Keep VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED=false.

Before any inference:
- In Unity Gateway, inspect each intended model service and confirm it is enabled in this workspace and the calling principal has EXECUTE, plus USE CATALOG and USE SCHEMA.
- In the account billing/usage dashboard, verify whether the exact model invocation is covered by a zero-cost entitlement, credit or contract. Do not infer this from a free GitHub runner, an enabled endpoint, model preview status or catalog listing.
- Confirm Unity Gateway Usage Tracking and Inference Tables are disabled for the relevant service if zero Gateway feature charges are required. Databricks documents both as billed features.
- Confirm the chosen model's own inference pricing. Databricks-hosted Foundation Model API requests are billed at their normal product rates. Amazon Ergo 1.0 has a launch offer for free input/output tokens, but other Unity Gateway fees can still apply; it is not a verified workspace entitlement.

Only after written cost confirmation and explicit owner approval may the owner change the repository variable to true.

## CPU inference FPOC baseline

Target branch head at baseline verification: ff52a754131a81a3c0dc8b7cbb47034beb791f63.

GitHub Actions CPU FPOC run 51476916842 completed successfully on standard GitHub CPU with synthetic random V9B-shaped weights only. It did not read private checkpoint files.

- Core decoder/bridge/LVPA tests: 9 passed.
- Prototype runtime guard tests: 8 passed.
- CPU certificate tests: 6 passed.
- E1 synthetic parity: FP32 576/576 top-1, BF16 576/576, INT8 574/576.
- Dequantized unfolded FP32 baseline versus folded incremental path: median 87.97 ms/token versus 12.69 ms/token, 6.93x measured speedup on this synthetic fixture, 32/32 greedy positions equal, peak RSS 2.84 GB, compile break-even about 12.4 generated tokens.
- LVPA context sweep at 32, 64, 128, 256 and 480 tokens: 25% value-cache reduction and exact greedy parity in each measured run. Decode latency was near-neutral: LVPA was slightly slower at 32/64, essentially even at 128, and only marginally faster at 256/480. This is not evidence of a material latency improvement.

These are synthetic CPU measurements, not actual-checkpoint or product-serving results. The original default decoder and checkpoint remain unchanged.

## Engine changes staged

- Offline external coding contracts now pass 25/25 on the feature branch.
- Queue claim/proposal routing now accepts only main or the explicit owner-approved target research/cpu-inference-fpoc-20261224. Candidate base SHA remains pinned through test and publish.
- The external CPU test job provisions pinned CPU-only PyTorch/NumPy/pytest/safetensors dependencies. Test execution receives no Databricks or GitHub write credentials.
- Persistent queue item fpoc-persist-compiled-artifacts-001 is staged on research/vincent-external-coding-state with status PROVIDER_HOLD; it cannot be claimed. It explicitly limits tests to synthetic weights and requires an independent CPU benchmark plus human review.
- No recurring inference, task claim, proposal, correction, candidate publication, merge, deployment, checkpoint access or checkpoint modification has occurred.

## Remaining release conditions

1. Replace the rejected GitHub PAT and obtain a successful read-only Gateway authentication receipt.
2. Discover the actual workspace-visible model services and confirm per-model execute permissions.
3. Obtain owner-confirmed zero-total-cost evidence. Keep the variable false until then.
4. Only then move the staged task from PROVIDER_HOLD to QUEUED and execute one manually observed cycle. Do not merge this feature branch or enable recurring inference without separate owner approval.


## 2026-12-24 token rotation verification addendum

GitHub Actions run: https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51480243209

The failed authentication job was re-run after the owner rotated the GitHub Actions secret. The rerun completed successfully:

- `DATABRICKS_TOKEN_PRESENT=true`
- `GET https://dbc-4f65fcb3-c7e8.cloud.databricks.com/ai-gateway/mlflow/v1/models` returned HTTP 200.
- The read-only model discovery response contained 11 model identifiers:
  - `system.ai.bge-large-en`
  - `system.ai.gemma-3-12b`
  - `system.ai.gpt-oss-120b`
  - `system.ai.gpt-oss-20b`
  - `system.ai.gte-large-en`
  - `system.ai.llama-4-maverick`
  - `system.ai.meta-llama-3-1-8b-instruct`
  - `system.ai.meta-llama-3-3-70b-instruct`
  - `system.ai.qwen3-embedding-0-6b`
  - `system.ai.qwen3-next-80b-a3b-instruct`
  - `system.ai.qwen35-122b-a10b`

This proves the rotated credential can authenticate to this Gateway discovery route and return these identifiers. It does not prove each model service is enabled for this workspace, that the caller has `EXECUTE` plus catalog/schema usage privileges, or that any inference is free. Databricks documents that globally listed model assets are not proof of workspace availability; the Unity Gateway Models tab and service permissions remain authoritative. No per-model inference or permission test was attempted.

The re-run was limited to the failed auth-probe job. The offline contracts job remained successful; downstream claim, cycle, proposal, test and publication jobs remained skipped. No external coding task was claimed and no candidate was produced.

## ₹0 budget gate — unchanged

Zero-cost entitlement is **not verified**. The current Databricks public pricing page lists nonzero pay-per-token DBU rates for models surfaced by this discovery response, including Qwen 3.5 122B, Llama 4 Maverick, GPT-OSS, Gemma and other models. Account-specific credits, grants, discounts or a contract could offset charges, but no billing evidence available through this probe establishes that they do. Unity Gateway Usage Tracking and Inference Tables can also be billable when enabled.

Therefore:
- Keep `VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED=false`.
- Keep live inference disabled.
- Keep queue task `fpoc-persist-compiled-artifacts-001` in `PROVIDER_HOLD`; do not claim it or run the external coding cycle.
- Do not issue a test prompt, including a supposedly tiny or free test.
- Continue only read-only checks and standard free GitHub CPU tests unless/until account billing evidence explicitly proves the exact intended route is ₹0.

To clear the hold, the workspace/account owner must verify the exact service's destination type, model-specific access, any enabled paid Gateway features, and the effective billing treatment after credits/contract in the Databricks Usage Dashboard or billing records. Databricks documents the cost table and billing usage as the source for charge analysis; model catalogue visibility alone is insufficient.


## 2026-12-24 Free Edition / Qwen3.5 cost verification

Official Databricks documentation reviewed on 2026-12-24:

- Free Edition is described as a no-cost workspace subject to fair-use quotas. Its published limitations enumerate serverless compute, SQL warehouse, jobs, endpoint availability and related resource constraints. They do not state that Foundation Model API pay-per-token inference is included free. Free Edition endpoint restrictions include no provisioned throughput and limits on active endpoints. Source: https://docs.databricks.com/aws/en/getting-started/free-edition-limitations
- Databricks Foundation Model APIs explicitly offer Pay-per-token and Provisioned Throughput modes. The API documentation describes preconfigured pay-per-token model services in the workspace's AI Gateway. Source: https://docs.databricks.com/aws/en/machine-learning/foundation-model-apis/
- The official Foundation Model Serving pricing page lists Qwen 3.5 122B at 3.143 DBU per million input tokens and 31.429 DBU per million output tokens. It states that final price is SKU price multiplied by DBU rate, and most model usage appears on the Serverless Real-time Inference SKU. Source: https://www.databricks.com/product/pricing/foundation-model-serving

Conclusion: Free Edition's fair-use quotas are not documented as a free-token allowance for Foundation Model APIs. The selected Databricks-hosted Qwen3.5 122B pay-per-token route has published positive rates. The workspace owner may have account-specific credits or contractual coverage, but no billing artifact available to this workflow proves that those rates are fully offset. Therefore the exact Qwen3.5 inference route cannot be certified as ₹0.

Hard gate:
- Keep `VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED=false`.
- Keep live inference disabled; no test prompt or token generation.
- Keep `fpoc-persist-compiled-artifacts-001` at `PROVIDER_HOLD`, now coded `ZERO_COST_NOT_VERIFIED`.
- Do not claim a task, generate/review/correct model code, run model-dependent CPU tests, publish a candidate, or enable recurring execution.
- Continue only read-only verification and standard free GitHub CPU tests.
- No changes to main, Claude controller, checkpoints, or deployment state.

To reconsider the hold, require owner-visible billing evidence showing the exact Qwen3.5 endpoint usage is fully offset to zero for input and output tokens, including any Gateway feature charges and taxes/fees, and confirm that the evidence covers the planned autonomous experiment's expected volume. A general Free Edition account label or endpoint permission is insufficient.


## 2026-12-24 owner-authorized experimental inference

The owner explicitly authorized experimental inference through the existing Databricks Free Edition workspace, without representing that billing has been independently verified. This is an owner authorization, not a Databricks billing entitlement or proof that pay-per-token inference is included in Free Edition fair-use quotas.

Scope: one initial live coding cycle for `fpoc-persist-compiled-artifacts-001`, using the existing model routing and existing isolated CPU validation/publication safeguards. The owner prohibits paid fallback, account upgrade, quota bypass and any additional expenditure. Stop immediately on quota exhaustion, rate limiting, billing/charge indication, authentication failure or permission failure. No artificial output-token cap is to be added; retain provider-native limits, response continuation and cumulative usage/output accounting. The owner also authorizes recurring execution through the existing 15-minute workflow only after the first complete cycle has passed independent validation.

The persistent queue records this authorization and has been moved from `PROVIDER_HOLD` to `QUEUED`; its billing status remains `UNVERIFIED`. The authorization does not change `VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED` to true and must not be described as zero-cost verification.

Execution status at this receipt update: NOT STARTED. The available GitHub integration exposes repository contents and read-only Actions receipts but no repository Actions-variable mutation or `workflow_dispatch` action. Therefore it cannot set a distinct owner-authorization workflow gate or dispatch the main-branch workflow. No model request was sent, no inference tokens were consumed, no candidate or GitHub Actions execution receipt exists, and no recurring inference was enabled. Do not report the task as completed. The remaining operational step is to expose an authorized GitHub Actions variable update and workflow-dispatch route (or have the owner perform those two GitHub UI actions) while leaving the billing-verification variable false.

The existing client continues to preserve role-based model routing, model-unavailable-only fallback, stop-on-quota/auth/provider errors, context-window validation/splitting, provider-native output limits, length-triggered continuation and cumulative token accounting. No artificial output cap was introduced. Claude's controller and native checkpoints remain untouched.


## 2026-12-24 separate owner-authorization workflow gate integration

The reviewed integration is staged on `integration/databricks-owner-authorized-20261224`, created directly from current `main` head `e490100b4b796278f236fd09815241122fe6e6b6` so the five intervening Claude-controller commits are retained. The unified workflow now gates the external coding claim on both:
- `VINCENT_DATABRICKS_OWNER_AUTHORIZED == 'true'`
- `VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED == 'false'`

The owner gate records permission to attempt the limited experiment; it does not assert free inference. The billing-verification variable is not changed. The live claim remains main-only and `workflow_dispatch`-only. The proposal, credential-free CPU test and isolated candidate publication stages remain distinct. Static workflow gate tests are added and run in the contracts job; pull requests to main run contracts. The original main unified research cycle is retained.

The 15-minute workflow present in main is `vincent-databricks-completion-watcher.yml`. It is Claude's independent completion watcher and dispatches the Claude result consumer. It is intentionally not repurposed or modified. The unified experiment workflow itself has no 15-minute schedule, and the existing public autonomy controller runs on a five-minute schedule, not 15 minutes. Thus this branch does not enable recurring external inference. The first cycle must be manually dispatched and independently validated; recurring dispatch requires a distinct safe scheduler path after that receipt. No inference request has been sent and no live Actions receipt or billing receipt exists.

Manual configuration still required: create the repository Actions variable `VINCENT_DATABRICKS_OWNER_AUTHORIZED=true`; explicitly retain `VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED=false); ensure `DATABRICKS_TOKEN` remains configured as a secret; after merge, manually dispatch `Vincent Unified continuous research` once from main. If any provider charge, quota exhaustion, rate limit, auth or permission failure occurs, stop. Owner authorization is not proof of zero cost, so do not run unless the owner is accepting the residual billing uncertainty. No inference request may be sent while the ₹0 constraint is in force and the exact model route's zero-cost treatment remains unverified. The owner must first provide account-level evidence that the exact model and Gateway features are fully covered at ₹0. After that, the first complete cycle must pass independent validation before any non-Claude recurring dispatcher is enabled.


## 2026-12-24 merged owner-authorization gate and validation

PR #61 was merged into `main` as `16b9e6167e9558545dc2fdbf7f159384de529def`. It was rebuilt directly on the then-current main `e490100b4b796278f236fd09815241122fe6e6b6`, preserving the five intervening Claude-controller commits and avoiding the stale feature-branch merge conflict. PR CI run 51484629609 succeeded: 9 evolution tests, 1 native feedback test, 13 autonomy tests, 8 frontier tests, 25 external coding engine tests, and 3 new owner-gate workflow tests (59 total).

The live external-coding claim now requires the independent owner variable `VINCENT_DATABRICKS_OWNER_AUTHORIZED=true` and the existing billing variable to remain `VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED=false`. The owner variable authorizes the limited workflow path; it does not assert billing is zero. The billing variable was not edited. Proposal, isolated CPU test and candidate publication jobs remain separated; test has no provider or GitHub write credentials, and a passing candidate is pushed only to a review branch. No automatic merge is permitted.

No live inference or model-generated candidate has been created. No first-cycle Actions receipt or billing receipt exists. The current connector cannot write repository Actions variables or dispatch workflows. Exact owner actions: create `VINCENT_DATABRICKS_OWNER_AUTHORIZED=true` in repository Settings → Secrets and variables → Actions → Variables; leave `VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED=false`; verify account-level zero-cost coverage for every model role used by the configured route and any Gateway features, plus model-specific EXECUTE / catalog / schema privileges; then manually dispatch the unified workflow once. Under the ₹0 constraint, do not dispatch until zero-cost coverage is evidenced.

The only 15-minute workflow in the current workflow inventory is `vincent-databricks-completion-watcher.yml`, which is Claude's independent completion watcher and dispatches Claude's result consumer. It was not altered or repurposed. The unified research workflow has no 15-minute schedule; the separate public autonomy controller is every five minutes. Recurring external inference therefore remains disabled. It requires a successful independently validated first cycle and a distinct non-Claude 15-minute dispatcher path. Claude controller, protected checkpoints, neural banks and deployments were not modified.



## 2026-12-24 owner-gate dispatch observation

Owner reports `VINCENT_DATABRICKS_OWNER_AUTHORIZED=true`; billing verification remains false. The available GitHub connection cannot read repository Actions variable values, update them, or dispatch workflows. Observed main `workflow_dispatch` run [51485229217](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51485229217) completed SUCCESS for the existing public CPU frontier cycle, but `external-coding-claim`, `external-coding-propose`, `external-coding-test`, and `external-coding-publish` were all SKIPPED. The external state branch still has task `fpoc-persist-compiled-artifacts-001` QUEUED, journal `entries: {}`, `active: null`; the run produced no artifacts. Therefore this run is not an external inference receipt and no coding stage occurred. The skipped claim means at least one workflow gate did not evaluate true at that run; connector access cannot identify which Actions variable value was observed.

Source routing remains role-specific: reasoning GPT-OSS-120B, coding Qwen 3.5 122B, debugging Qwen3-Next 80B, verification Llama 4 Maverick; model-unavailable-only fallbacks are preserved. The selected primary services have not had zero-cost coverage verified. The client preserves native output handling and length continuation, cumulative provider usage, and stops without fallback on quota/rate-limit/auth/permission errors. Since the queue authorization explicitly remains conditional on ₹0 expenditure and exact model/Gateway billing is still UNVERIFIED, no model request is sent. A billing error could arrive after chargeable inference has already occurred; it is not a pre-charge zero-cost guarantee.

Workflow inventory rechecked: `vincent-autonomous-controller.yml` is every five minutes; `vincent-databricks-completion-watcher.yml` is the only */15-minute workflow and is Claude's independent completion watcher. It is unchanged and must not be repurposed. No separate 15-minute external-coding dispatcher exists. Do not activate recurring inference until the first complete, independently validated model-backed cycle succeeds and a separate non-Claude 15-minute workflow is reviewed and approved.


## 2026-12-24 diagnostics repair and requeue

PR #64 merged as `af341892bb78f424cb52ccec6763f4c8b2e770f0`. Final GitHub CPU CI run [51491985457](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51491985457) passed all suites: 9 evolution, 1 native feedback, 13 autonomy, 8 frontier, 36 external coding engine and 4 workflow gate tests (71 total). The external coding engine tests cover malformed JSON, empty output, 429 quota, timeout/transport, invalid patch classification, review failures, correction and continuation accounting.

The repair adds safe per-request records and exact stage tracking without logging prompts, reasoning, response bodies, secrets or checkpoint data. Request fields include stage, registered model, HTTP status, input/output token counts and completion status; aggregate receipts include request/token totals and generation/review/correction completion flags. Databricks routing, model-unavailable-only fallback, provider-native continuation and quota stop behavior remain unchanged.

Task `fpoc-persist-compiled-artifacts-001` moved from `REVIEW_HOLD` to `REPAIR_PENDING` after CI passed and merge completed. Queue commit `4cd12a06dde673a3ec5427f08b258be0f87dab60`; journal commit `98deb20e2250c16341b63f114f231345597d59da`. Earlier receipts were preserved.

The additional live test has not run. The GitHub connector available in this session cannot dispatch Actions workflows. Owner must manually dispatch `Vincent Unified continuous research` on main and share the run ID. Keep owner authorization true and billing verification false; billing remains UNVERIFIED. No recurring inference until the complete cycle passes. Claude's controller, native checkpoints and production deployment remain untouched.


## 2026-12-24 quota-aware recovery and strict cost-gate update

Implementation is staged on research/quota-aware-external-coding-20261224. The provider client now captures Retry-After/reset metadata for quota responses and structured retry delays for temporary HTTP 503 errors. Explicitly retryable 429 request-rate limits and HTTP 503 use persistent PROVIDER_COOLDOWN; RESOURCE_EXHAUSTED without a reset stays on PROVIDER_HOLD. Cooldown reclaims only after the provider reset or deterministic backoff for known short-term limits/503; pending repair patches/feedback are preserved. No retry loop, alternate-model quota fallback, or 504/ambiguous timeout retry is introduced.

The external claim workflow's cost condition was corrected to require VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED == 'true' together with the distinct owner authorization. The previous condition accepted the value 'false', which did not enforce the user's strict ₹0 requirement. The variable was not changed; the workflow now fails closed on false/unset.

Free Edition coverage remains unverified. Official docs distinguish Free Edition fair-use quotas from pay-per-token Foundation Model APIs, and the configured models have positive published token rates. No evidence proves that the exact models and Gateway usage are fully offset to zero. No live request or controlled live inference attempt is permitted under the ₹0 constraint.

A mocked lifecycle test covers quota hold, reset-gated resume of a REPAIR_PENDING task, preservation of pending repair artifacts, mocked code proposal, isolated CPU test and candidate publication. GitHub Actions run 51517728476 passed the full contracts job on tested code head f08988ae1910a27cc01eea2976303555e609507e: 47 external engine tests, 5 workflow-gate tests and 31 native research contract tests passed. This is a deterministic CPU-only software test, not a live Databricks end-to-end receipt. The 15-minute Claude completion watcher was not edited or invoked; no separate external coding schedule was added. Native research remains independent. Account-level ₹0 coverage and a separately reviewed non-Claude dispatcher are still prerequisites for recurring activation.


## Owner authorization update and existing-controller integration, 2026-12-24

The owner subsequently and explicitly authorized proceeding with one live Databricks external-coding cycle despite unverified inference pricing. This supersedes the earlier ₹0-only restriction for this single bounded test. It does not certify that inference is free: primary Foundation Model API calls may incur pay-per-token charges. The billing variable VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED remains false and was not changed.

Authorization is task-scoped to `external-coding-cooldown-inspection-001`, with `cost_risk_accepted=true`, exact task ID binding and `maximum_live_cycles=1`. A provider-directed 429/503 cooldown may resume that same logical cycle after its deadline. A terminal quota/auth/permission failure or completed CPU-test attempt is held for human review; no second live coding cycle is authorized. No account upgrade, non-Databricks paid fallback provider or quota bypass is permitted.

The Databricks lane is integrated as a reusable workflow called by the existing five-minute `vincent-autonomous-controller.yml` schedule. No new scheduler or cron is created. The reusable workflow's `workflow_call` path runs the optional coding jobs but skips its native `cycle` job; the controller's existing scan remains independent. The separate 15-minute Claude completion watcher/controller is untouched.

Pre-live status: PR #69 is still under final CI validation; the state queue retains the prior compiled-artifact task on REVIEW_HOLD and has one exact task queued for the live coding test. No new Databricks inference request has yet been sent in this activation attempt. Actual token usage and execution outcome will be recorded only from the resulting sanitized workflow receipt.

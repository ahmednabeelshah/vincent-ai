# Databricks External Coding Engine Activation Receipt

Date: 2026-12-24 IST
Engine branch: research/databricks-external-coding-engine-20261224
Target research branch: research/cpu-inference-fpoc-20261224

## Activation outcome

The engine remains disabled. The GitHub Actions secret is present, but the supplied token is not accepted by the workspace/Gateway read-only probes. The zero-cost entitlement is not established. The owner-provided repository variable VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED remains false. No model inference request was made.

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

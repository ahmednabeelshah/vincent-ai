# Databricks External Coding Engine V1

Status: isolated research-branch implementation; external inference disabled by default.

## Recovery and boundaries

The engine is attached to the existing unified research workflow. It does not add another scheduler or change the existing frontier research controller. The implementation is deliberately separated from vincent/frontier_autonomy, ckpt_frontier, frontier_state, native training and the Databricks Claude controller.

The integration has four trust zones:

1. Databricks inference receives only the DATABRICKS_TOKEN, the task, and explicitly allowlisted public repository context. It returns a patch artifact; it does not receive a GitHub write token.
2. A separate standard GitHub CPU runner applies the patch and runs static checks, immutable repository tests and an optional baseline-versus-candidate benchmark. That runner receives neither Databricks nor GitHub write credentials.
3. A distinct writer runner does not execute generated code. It revalidates the exact patch/test hashes and writes only the tested result to a new research/databricks-candidate-* branch.
4. A separate state branch stores a task lease, fingerprint, patch/test receipts and repair feedback. No native checkpoint, neural-bank or model-weight files are read or written.

Generated code is untrusted. A model review is not acceptance evidence. Acceptance requires deterministic patch/path/syntax/security checks and the independent CPU test job. Optional benchmark acceptance also requires a valid baseline and candidate measurement.

## Unity Gateway configuration and model registry

The verified notebook route is preserved:

https://dbc-4f65fcb3-c7e8.cloud.databricks.com/ai-gateway/mlflow/v1

Chat Completions route: /chat/completions.

| Role | Databricks model ID | Workspace status |
|---|---|---|
| Primary coding | system.ai.qwen35-122b-a10b | Owner-reported tested |
| Mathematical reasoning | system.ai.gpt-oss-120b | Catalog-listed; workspace entitlement/connectivity not verified |
| Debugging and optimization | system.ai.qwen3-next-80b-a3b-instruct | Catalog-listed; workspace entitlement/connectivity not verified |
| Independent review | system.ai.llama-4-maverick | Owner-reported tested |
| Supplementary reasoning | system.ai.gpt-oss-20b | Catalog-listed; workspace entitlement/connectivity not verified |
| Supplementary analysis | system.ai.gemma-3-12b | Catalog-listed; workspace entitlement/connectivity not verified |
| Supplementary long-context analysis | system.ai.grok-4-6 | Catalog-listed; workspace entitlement/connectivity not verified |
| Supplementary coding (launch offer) | system.ai.amazon-ergo-1-0 | Catalog-listed; launch input/output tokens documented as free; workspace and other Gateway fees not verified |

Databricks also lists Meta Llama 3.3 70B Instruct (`system.ai.meta-llama-3-3-70b-instruct`), but its supported-model documentation schedules retirement in Asia Pacific on January 31, 2027, so it is not retained as an integration candidate for this India-based deployment. GPT OSS 120B is documented with a 128K context; Qwen3.5 122B A10B is public preview with 256K context and up to 25K output tokens; Qwen3-Next 80B A3B Instruct is public preview. Supplementary GPT OSS 20B, Gemma 3 12B and Grok 4.6 are catalog candidates only. Databricks currently states that Amazon Ergo 1.0 input and output tokens are free during its launch, but warns that other Unity Gateway fees can apply. It is therefore only an optional catalog candidate; it is not enabled as a fallback and the owner must still confirm zero total workspace cost before any request. Catalog presence is not workspace permission or endpoint-connectivity evidence. The module does not probe model IDs at import time. Fallback is only attempted when a requested primary model returns a model-not-found response. Authentication, permission, quota, rate-limit and transport errors stop the cycle; no quota bypass or alternative paid provider is used.

The client does not send max_tokens or max_completion_tokens. It uses provider-native output/context limits and continues a response when the provider indicates a length-truncated completion. Reasoning-only responses are not returned or persisted; the client asks the endpoint for the final answer. Large repository context is split on line boundaries, summarized, and packed without silently truncating source files.

## Cost and activation gate

The main-branch workflow requires VINCENT_DATABRICKS_OWNER_AUTHORIZED=true and an explicitly configured VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED value (true or false); an unset value blocks all claims. True represents an owner attestation of zero-cost coverage, not a Databricks billing API. False records that pricing remains unverified. In the unverified mode, the worker additionally requires task-scoped owner_authorization with owner_authorized=true, an exact authorized_task_id, cost_risk_accepted=true and maximum_live_cycles=1. This authorizes only that one logical task cycle, including provider-directed cooldown recovery; it is not a standing cost waiver. Tasks without matching authorization are held before inference. The variable remains false for the current one-shot test.

The GitHub Actions secret DATABRICKS_TOKEN is a separate requirement. The workflow checks only whether it is present; it never prints or persists it. A missing secret is recorded as an authentication hold, not retried with another model or provider.

Unity Gateway routing does not add a separate fee for Databricks-hosted model assets, but Foundation Model API requests are charged separately at the usual product rates (including pay-per-token modes). Usage Tracking and Inference Tables are separately chargeable Gateway features and are not enabled by this implementation. Therefore this implementation does not infer a zero-cost entitlement from an endpoint being enabled, an available model ID, preview status, or a prior successful test. No Databricks inference request was made during implementation.

## Task journal and owner-approved scope

Persistent state is in research/vincent-external-coding-state:
- queue.json: owner-approved public coding tasks; initialized empty.
- journal.json: one 15-minute lease and fingerprint-indexed receipts.
- pending/: previous patch and sanitized test feedback for an eligible repair attempt.
- receipts/: per-run metadata-only evidence.

A queue item must follow this shape:

~~~json
{
  "task_id": "public-task-001",
  "task": "Describe one independently testable public repository change.",
  "status": "QUEUED",
  "editable_paths": ["src/module.py"],
  "context_paths": ["src/module.py", "docs/public-design.md"],
  "test_command": ["python3", "-m", "unittest", "discover", "-s", "tests"],
  "benchmark_command": ["python3", "-m", "unittest", "discover", "-s", "benchmarks", "-p", "bench.py"]
}
~~~

Only paths explicitly listed in editable_paths may appear in a diff. Existing tests, workflows, this integration package, native research code, checkpoints, data and other protected areas are not editable. Protected native/checkpoint/workflow paths are also excluded from model context. Test and benchmark commands must use the constrained Python pytest/unittest form and are validated before model calls. Use only public repository source and test fixtures; do not enqueue private research, customer data, credentials, checkpoint contents, or corpus files.

A failed test stores sanitized feedback and the previous patch as `REPAIR_PENDING`; the debugging model can use that failure evidence in a subsequent cycle. Exact repeated patch output is held. Provider quota/auth failures become a hold rather than a retry. An interrupted lease is reclaimable after expiry. A passing test and isolated candidate push change the task to `AWAITING_HUMAN_REVIEW`; the queue entry remains visible but is no longer eligible for automatic claim. This is not an accepted result: the owner must explicitly accept or reject it through the existing research acceptance process. An uncertain publish/receipt state is held for manual reconciliation rather than re-published blindly.

## Verification and publication policy

The model pipeline is reasoning/diagnosis, primary patch generation, independent Llama review, then bounded Qwen correction if the review reports concrete failure. Reviewer responses are parsed as structured PASS/FAIL; malformed or inconclusive review is a hold.

The CPU runner validates patch scope and checksum, rejects binary and symlink changes, checks repository-root containment, parses generated Python ASTs, blocks selected dangerous imports/calls, applies the patch, runs tests with a scrubbed environment and CPU/RAM/timeout limits, and optionally compares baseline and candidate throughput/latency. The sandbox child environment does not contain DATABRICKS_TOKEN, GITHUB_TOKEN or other credential-named environment variables.

The writer verifies the tested patch checksum and base commit again, stages only the tested changed-path set, and pushes a candidate research branch. It does not open or merge a PR, update main, deploy, or activate native code. Human review is required for any subsequent promotion.

## Workflow integration

.github/workflows/vincent-unified-experiment-queue.yml contains:
- Branch-only offline contract tests for this integration.
- Main-branch task claim, gated by the zero-cost attestation variable.
- Read-only Databricks proposal job.
- Credential-free CPU test and optional benchmark job.
- Separate contents-write candidate-branch publisher and state-receipt writer.

The existing `.github/workflows/vincent-autonomous-controller.yml` five-minute schedule calls this workflow as a reusable workflow through `workflow_call`; no new scheduler or cron is added. The external claim is eligible only on the main branch when invoked from the existing controller schedule or manual dispatch, with owner authorization and an explicit billing mode. The reusable call skips the unified workflow's `cycle` job, so it does not start a second native research cycle. The controller's existing `scan` job remains independent. The separate 15-minute Databricks completion watcher and Claude controller are not modified or reused. Feature-branch pushes run isolated offline contracts only. The engine package, target source, state branch, and candidate/test artifacts remain in separate workspaces. The current unverified-cost authorization is restricted to one exact task and one logical live cycle; quota cooldown may resume that same cycle, but a CPU failure or terminal provider hold is not automatically retried. Existing native research and checkpoint restore/save steps are unchanged.

## Initial state and limitations

- Persistent queue: the previous compiled-artifact task remains REVIEW_HOLD; one task-scoped cooldown-inspection coding test is QUEUED for main with explicit one-cycle cost-risk authorization.
- Databricks token: unavailable to the implementation session; secret presence cannot be queried with the current GitHub connector.
- Zero-cost entitlement: not independently verifiable. VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED remains false; the current one-task authorization explicitly accepts unverified primary Databricks inference pricing and does not assert zero cost.
- Endpoint connectivity: not tested in this session. No model inference call was made.
- Supplementary model workspace permissions: not verified.
- No live end-to-end coding cycle, candidate commit, or PR has yet been produced in this activation attempt.


## Activation status, 2026-12-24

The current activation receipt is in [DATABRICKS_EXTERNAL_CODING_ACTIVATION_20261224.md](DATABRICKS_EXTERNAL_CODING_ACTIVATION_20261224.md). GitHub Actions confirms the DATABRICKS_TOKEN secret is present, but a read-only GET to the configured Unity Gateway route returned HTTP 401. Workspace model-service discovery and model permissions therefore remain unverified. The external inference lane remains disabled; VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED remains false. No inference request was made.

The engine now routes a queued task to an explicitly approved target branch, restricted to main or research/cpu-inference-fpoc-20261224. A synthetic CPU artifact-cache task is staged as PROVIDER_HOLD on research/vincent-external-coding-state and cannot be claimed. The offline contract suite passes 25/25 (run 51480070913). The independent synthetic CPU FPOC baseline is documented in the activation receipt; no actual checkpoint was accessed.

# Groq Free-tier coding adapter and 15-minute scheduler

Date: 2026-12-24

## Databricks Free Edition finding

The official Free Edition page describes the workspace as no-cost and subject to fair-use quotas, but its published limitations do not promise a free token allowance for Foundation Model APIs. The separate Foundation Model APIs page explicitly identifies system-provided model services as pay-per-token and provisioned-throughput products. Therefore Free Edition status does not establish ₹0 inference for those endpoints. Keep `VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED=false`; no Databricks inference is attempted.

Sources:
- https://docs.databricks.com/aws/en/getting-started/free-edition-limitations
- https://docs.databricks.com/aws/en/machine-learning/foundation-model-apis/

## Groq Free tier assessment

Groq documents a Free plan with model-specific request/token rate limits. The limits are organization-scoped; exact effective limits are shown in the authenticated organization Limits page. A 429 indicates a limit was reached and must stop the cycle. The Free tier is distinct from the Developer tier: upgrading requires a valid payment method and makes usage-based billing available. Groq's spend-limit feature is not available to Free-tier accounts, so it is not an independent ₹0 hard-spend cap. Do not infer account tier from API-key presence or a model name.

Sources:
- https://console.groq.com/docs/rate-limits
- https://console.groq.com/docs/billing-faqs
- https://console.groq.com/docs/spend-limits

## Implementation staged on this branch

Branch: `research/groq-free-coding-20261224`

- Added `GroqClient` adapter using Groq's OpenAI-compatible chat completions endpoint.
- Model roles are mapped across Groq-hosted GPT-OSS 120B, GPT-OSS 20B and Qwen 3.8 27B. Role-specific fallbacks remain inside Groq only; quota, authentication, permission and transport failures do not fall back.
- Preserved provider-native completion limits, length continuation and cumulative usage accounting.
- Worker chooses provider only from `VINCENT_EXTERNAL_CODING_PROVIDER`; the new scheduled job sets it to `groq`. The existing Databricks client remains unchanged as the default for prior callers.
- Groq adapter refuses inference unless `VINCENT_GROQ_FREE_TIER_CONFIRMED=true` and `GROQ_API_KEY` exists.
- Added 15-minute schedule to the existing unified workflow. Its external coding claim remains gated by main branch, owner authorization, `VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED=false`, and `VINCENT_GROQ_FREE_TIER_CONFIRMED=true`. The ordinary CPU research cycle is skipped on schedule events. No separate competing scheduler or Claude workflow was added.
- Proposal, independent credential-free CPU testing and isolated candidate publication remain separate jobs. No auto-merge or deployment.

## Zero-cost status and activation conditions

The adapter and workflow are **not yet a validated live zero-cost execution path**. The repository integration cannot inspect the owner's Groq organization billing tier, effective project limits, or payment-method state. The Free-tier confirmation variable is a fail-closed owner attestation, not a provider-verified entitlement. No Groq inference request has been made.

Before setting `VINCENT_GROQ_FREE_TIER_CONFIRMED=true`, the owner must inspect the Groq Console and confirm:
1. Organization Billing tier is Free, not Developer or another paid plan.
2. The selected three models are available under the Free Plan Limits view for this organization.
3. Organization and project usage pages show no paid subscription, paid rate-limit purchase, or chargeable usage configuration.
4. No one upgrades the organization or purchases additional rate limits while this automation is active.

Keep the variable unset/false until those checks are complete. On quota/429, 401/403, billing errors, transport errors or unknown provider responses, stop; never switch providers or use paid fallback. Do not add a paid spend limit or payment method. Do not attempt inference as a test until the account tier is confirmed.

## Validation status

CI validation is pending on PR #62; do not merge before the workflow receipts pass. Offline tests added for the fail-closed tier gate, Groq route, continuation, cumulative token accounting and quota-stop/no-fallback behavior. Workflow contract tests cover the 15-minute schedule and provider/billing gates. CI receipt must be recorded after PR checks complete. No live model output, inference receipt, CPU candidate-test receipt, or publication receipt exists yet.

No Databricks model calls, Claude controller changes, neural checkpoint access/modification, or production deployment.

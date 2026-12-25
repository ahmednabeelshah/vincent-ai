# Commercial scale roadmap — hardware-independent optimization

Permanent owner AIM: optimize CPU and GPU training and inference for maximum verified intelligence, minimum time and total cost. Choose hardware by measured quality, throughput, latency, availability and cost per successful task. Large-scale GPU training and GPU inference are permitted architectural options, not execution authorization. Audit licenses, tenant isolation, API security, concurrency, availability, cost per million tokens, sustainable margins and compliant hosting. Commercial launch need not await 1T. No paid resources or new GPU execution without approval. Current CPU training focus and Batch 3 remain unchanged.

## Existing commercial roadmap

# Vincent AI — Commercial-Scale Product and Hosting Roadmap

Updated: 2026-12-25 UTC. Governing AIM remains maximum verified intelligence and output quality with minimum inference and training resources.

> Strict INR 0 additional expenditure remains in force until the owner explicitly approves a paid transition. This roadmap does not authorize paid hosting, GPU rental, or production deployment.

## 1. Strategic Architecture
- **Native-first intelligence**: Preserve Vincent's 617.43M semantic-coefficient native model (27 banks, 56 blocks) as the long-term sovereign intelligence foundation.
- **Optional specialist routing**: Use external models (e.g. Inferaft DeepSeek V4.1 Flash under free quotas) only as replaceable specialists behind provider-neutral interfaces (`vincent/jarvis/cognitive_core.py`).
- **Launch independent of 1T parameters**: Commercial product launch does NOT wait for 1T parameters. Ship high-reliability workflows combining native reasoning, deterministic tools, persistent hash-chained memory, and verified execution as soon as task-level benchmarks clear quality and cost gates.

## 2. Intelligence Quality and Extreme CPU Optimization
- Follow the evidence-gated priority sequence in [CPU_OPTIMIZATION_ROADMAP.md](CPU_OPTIMIZATION_ROADMAP.md) (P0 through P7).
- Optimize for **learning improvement per CPU-hour** and **cost per successful task**, not raw tokens/sec or training loss alone.
- Require Class A exact numerical/greedy parity where applicable, Class B bounded drift tolerances, and Class C isolated multi-seed intelligence + retention validation before promotion.

## 3. Commercial Licensing Audit (Mandatory Before Revenue)
Before accepting paying customers or serving publicly:
- **Base / donor model weights**: Audit every source checkpoint, peer bank, and distillation source for commercial-use, redistribution, attribution, and share-alike clauses. Replace or isolate any research-only / NC-licensed dependency.
- **Datasets & corpora**: Document provenance, PII filtering, copyright compliance, and commercial training rights for all training and evaluation corpora.
- **Software & runtimes**: Audit Python/Node dependencies (PyTorch BSD, safetensors Apache-2.0, etc.) and keep zero copyleft contamination in proprietary services.

## 4. Multi-User API, Security, and Tenant Isolation
- Strict per-tenant namespace isolation for memory, conversation state, tool scopes, audit logs, and rate limits.
- OAuth 2.0 / PKCE + least-privilege scoped tokens (`vincent:read`, `vincent:execute`, `vincent:checkpoint:read`, `device:*`).
- Plan-scoped human approval gates for state-changing or device-control actions.
- Monotonic emergency shutdown (`EmergencyShutdownController`) that fails closed and cannot be overridden by model outputs or tools.
- Zero cross-tenant leakage in prefix caches, KV stores, or compiled-artifact caches.

## 5. Concurrent Inference, Availability, and Scalability
- CPU-first serving baseline with bounded worker pools, continuous batching, deterministic prefix caching, and NUMA-local memory pinning.
- Target metrics (measured on actual serving hardware before SLA claims): TTFT p50/p95, decode tokens/sec/user, peak RSS per replica, cold-start latency, and 99.5%+ uptime with graceful specialist fallback.
- Stateless horizontal scaling for inference replicas behind standard load balancing; durable state strictly decoupled in ACID storage.

## 6. Unit Economics and Operating Margins
Track on every benchmark and production pilot:
- **Cost per 1M input/output tokens** (compute + memory + storage + egress + amortized training).
- **Cost per successful task** (including retries, tool calls, and verification overhead).
- **Gross margin target**: Measure revenue per task/seat against total inference + hosting + support cost before pricing tiers. No unverified margin claims.

## 7. Migration from Research Infrastructure to Commercial Hosting
| Stage | Infrastructure | Commercial Permitted? |
|---|---|---|
| Research / Qualification | GitHub Actions CPU, Databricks Free Edition, free-tier APIs | No (research/personal only; obey provider ToS) |
| Private Beta | Local owned hardware + owner-approved free CPU tiers | Limited pilot only |
| Commercial Production | Owner-approved commercial CPU cloud (pay-as-you-go or reserved, zero research-tier ToS violations) | Yes, after licensing & security sign-off |

- Keep training, checkpoint custody, and customer-facing inference strictly separated.
- All cloud billing requires explicit owner approval, hard budget alerts, and automated shutdown guards.

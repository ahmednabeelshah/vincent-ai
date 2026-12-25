# JARVIS architecture baseline

Status: isolated implementation baseline, not a production activation.

## Design decision

JARVIS is a thin execution and coordination layer over Vincent's existing engine, memory, agent coordination and tool adapters. It is not a second model runtime, scheduler, tool framework or memory database.

- `orchestrator.py` and `vincent/engine/` remain responsible for intent classification, model routing, reasoning and retrieval.
- `vincent/agents/` remains the simulated-world benchmark for ReAct/Plan/MultiAgent policies, recovery and coordination. Its simulated tools are not production credentials or real-world adapters.
- `vincent/jarvis/` owns the boundary between a proposed plan, an explicit tool registry, authorization, execution, independent verification and verified memory writes.
- Concrete adapters for documents, data, research, coding, GitHub, Databricks and trading are injected by the host. No provider or model dependency is mandatory.

## Execution contract

1. A planner returns a typed plan. A plan never carries authority.
2. The registry contains only explicitly injected tools and their required scopes/risk class.
3. The policy gate checks every step. Read scopes are explicit; writes, external effects and protected operations require approval bound to the exact `(plan_id, step_id)` plus a separately enabled risk policy. An approval cannot be reused by another plan with the same step ID.
4. Execution is sequential and bounded. No implicit retries, dynamic tool creation, arbitrary code execution or planner-controlled approval.
5. Tool arguments and results must be bounded JSON. Receipts store hashes and metadata, not raw tool output or exception text. A host may consume ephemeral results through an explicit result sink; those results are not copied into receipts or verified memory.
6. An independent evaluator must verify the completed plan before the memory adapter receives a verified record.
7. Failed, blocked or unverified runs never enter verified memory.

## Current boundary and next integration points

The initial kernel is synchronous and adapter-driven. It does not yet connect live model planning, persistent memory, MCP connectors or user-facing streaming. The result-sink callback exposes results to a trusted host without persisting them. Add live capabilities as adapters to these interfaces, preserving exact-scope grants and plan-scoped per-operation approvals. Do not duplicate the existing model router or memory store.

## Verification

`tests/test_jarvis_kernel.py` covers read execution, plan-scoped write approval, approval non-transfer across plans, missing scopes, unknown tools, duplicate IDs/idempotency keys, protected-operation denial, unverified-memory suppression, ephemeral result delivery, no implicit retries, and plan/result budgets. Tests are offline and use injected functions only.

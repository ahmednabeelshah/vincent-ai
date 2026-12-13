# Vincent Databricks operations

Read HANDOFF.md and reconcile live run and checkpoint state before modifying infrastructure or submitting compute. Preserve branch history, existing MCP credentials, scopes, bindings and account isolation.

- Keep running and completed training, saved evaluations and durable checkpoints intact. Resume only the verified outstanding work using the existing account-specific identity and an idempotent submission.
- Use the existing Vincent MCP. Never dispatch Vincent work through the Rupaiyya executor. Enable only reviewed fixed operation contracts with verified entitlement, account, data permissions, bounds and zero-cost coverage.
- Distinguish connectivity, prepare eligibility, task lifecycle, actual notebook verdict and billing evidence. Report each at the level verified.
- Keep private credentials out of Git and chat. Use already configured credentials, and report the precise authorization or provider failure if it blocks execution.
- Autonomous execution applies within an approved, live-verified contract. Reuse valid authorization, reconcile ambiguity before retry, and avoid duplicate jobs or paid fallback.

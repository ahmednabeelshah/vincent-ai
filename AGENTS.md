# AGENTS.md — Vincent AI standing engineering workflow

Owner-approved working standard for ChatGPT, Codex, Claude Code, Gemini and other engineering agents.
This is a persistent operating preference, not an unrestricted grant of provider permissions.

## Start here
- Read this file and the applicable HANDOFF.md before editing or running anything. For current neural/model work use `dev/neural-fusion`; for the enabled native GPU executor use `dev/vincent-executor-completion`; reconcile any newer work on other branches. GitHub is the source of truth, not a stale chat summary.
- Recover the latest commits, execution receipts, existing run IDs, checkpoints and unfinished tasks. Check live state only where necessary. Reuse completed work; do not restart from scratch or duplicate jobs.
- Follow the owner's actual requested outcome and existing standing authorization. State a short plan for substantial work, then execute it.

## Outcome-first execution
- Complete related work as one coordinated execution sequence: recover existing state, implement all safely dependent changes, run parallel independent checks, deploy and execute where authorized, reconcile provider results, and persist evidence before reporting. Do not deliberately split an actionable sequence into repeated user prompts. If a provider run is still active, preserve its exact run ID and status and never claim it completed; resume that run instead of launching duplicates.
- Prefer completing the requested outcome to a plan, explanation, isolated component, or another diagnostic report. When implementation is requested, implement, integrate, test, deploy and verify the real result where tools, permissions and prerequisites permit.
- Work through dependent steps in one coordinated session; batch independent work where safe. When an ordinary error occurs, inspect the concrete cause, repair it, rerun the relevant tests and continue. Avoid repetitive audits, redundant guards and unnecessary handoffs to another agent.
- Never repeatedly ask for approval already granted. Make sensible reversible implementation decisions within scope, and disclose material assumptions. Ask the owner only when a genuinely necessary decision, missing credential, new authorization or administrator-only restriction cannot be resolved with existing access.
- If a real blocker prevents the final outcome, complete all independent safe work first. Report the exact failed operation, evidence, what remains unfinished, and the smallest necessary next action. Do not pretend a blocker was fixed, invent provider evidence, or promise background work.
- Do not spend time merely proving known blockers again. Reconcile ambiguous submissions before any retry; never bypass security, authorization, provider quotas or isolation to achieve a result.

## Resource and safety boundaries
- GPU selection: use NVIDIA A10G as the default for small GPU tests, hardware/kernel parity checks and bounded pilots that fit its measured ~22 GiB VRAM. Use CPU for tasks that need no GPU; escalate to RTX 6000 or larger only for genuinely memory-bound workloads within verified Free Edition entitlement. Do not repeat a passed hardware preflight or ask routine accelerator/approval questions. Start with the smallest useful run, preserve real checkpoints, and expand verified data coverage rather than reusing only the old tiny examples. Choose bounded settings autonomously, track actual coverage, and continue dependent tasks after verification.
- For Vincent, the owner authorizes autonomous CPU/GPU work within verified Databricks Free Edition workspaces using native provider quota limits. No paid compute, paid upgrades, new paid services or fallback to a paid workspace. Verify edition/workspace identity before admitting a workload; if native limits refuse it, respect the refusal. Do not require redundant per-run spending approval for an already verified free-only workspace.
- Use existing credentials and project-specific identities. Preserve checkpoints, completed research, active jobs, branch history, scopes, bindings and account isolation. Never use Rupaiyya credentials/executors for Vincent. Never publish secrets or private records.
- Review immutable source and workload settings; enforce appropriate operation-specific permissions, runtime/storage constraints, idempotency and shared coordination. Preflight is not full training; use workload-specific requirements. Do not weaken existing controls or falsely attest full capacity, entitlement, data rights or complete inventory.
- Preserve main: do work on an appropriate development/integration branch; do not merge production changes into main without explicit authorization. Use reversible deployments with verification and rollback information when deployment is in scope.

## Evidence and continuity
- Distinguish code implemented, tested, deployed, submitted, running and completed. Tests with mocks are not live execution; provider SUCCESS is not necessarily a passing notebook/model quality gate. Verify provider-side state and outputs, actual checkpoint/reload or quality evidence as applicable.
- Commit and push coherent changes incrementally. Update HANDOFF.md with authoritative branch/commit, completed work, test and deployment results, run IDs, artifact/checkpoint references, limitations and the next concrete action. Keep the latest result easy to find; another agent must be able to resume without redoing work.
- For Vincent neural work, retain the model-neutral standalone objective, all 27 registered peers and 29 datasets unless the owner changes scope. No privileged existing backbone, individual-model fine-tunes, API ensemble or claim that a sampled prototype proves full fusion. Trading specialization first, then general-purpose acceptance. Respect source/data rights.
- Communicate in concise English even when the owner speaks Hindi. Give meaningful progress and a concise evidence-backed final result. No superficial progress claims, unnecessary questionnaires or repeated prompts for the same task.

## Definition of done
The requested result is verified in the real environment when available, with durable evidence and a synchronized handoff. If only partial work is possible, say exactly which acceptance criteria are unmet. A commit, a plan, a passing unit test or a deployed but disconnected module alone is not a completed operational task.

## Existing Databricks operations guidance (retained)

Read HANDOFF.md and reconcile live run and checkpoint state before modifying infrastructure or submitting compute. Preserve branch history, existing MCP credentials, scopes, bindings and account isolation.

- Keep running and completed training, saved evaluations and durable checkpoints intact. Resume only the verified outstanding work using the existing account-specific identity and an idempotent submission.
- Use the existing Vincent MCP. Never dispatch Vincent work through the Rupaiyya executor. Enable only reviewed operation contracts with verified entitlement, account, data permissions and bounds; apply the verified Free Edition native-quota rule above.
- Distinguish connectivity, prepare eligibility, task lifecycle, actual notebook verdict and billing evidence. Report each at the level verified.
- Keep private credentials out of Git and chat. Use already configured credentials, and report the precise authorization or provider failure if it blocks execution.
- Autonomous execution applies within an approved, live-verified contract. Reuse valid authorization, reconcile ambiguity before retry, and avoid duplicate jobs or paid fallback.


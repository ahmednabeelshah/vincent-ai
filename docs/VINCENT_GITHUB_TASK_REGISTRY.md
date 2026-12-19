# Vincent GitHub Task Registry

**Primary workflow:** GitHub Issues. **Primary coordinator:** ChatGPT. **Worker identities:** Claude, Gemini, Free ChatGPT, Muse. **Cloudflare Task Controller:** dormant and not part of this workflow.

## Registry entry points

- Master registry: https://github.com/ahmednabeelshah/vincent-ai/issues/20
- Claude inbox: https://github.com/ahmednabeelshah/vincent-ai/issues/21
- Gemini inbox: https://github.com/ahmednabeelshah/vincent-ai/issues/22
- Free ChatGPT inbox: https://github.com/ahmednabeelshah/vincent-ai/issues/23
- Muse inbox: https://github.com/ahmednabeelshah/vincent-ai/issues/24

Inbox issues are permanent pointers, not active work. Every actual assignment is a separate canonical issue.

## Universal agent command

Copy this exact command into any agent, replacing only the agent identifier:

```text
VINCENT TASKS — agent=<claude|gemini|chatgpt-free|muse>
```

When given this command, the agent must:
1. Use its already-authorized GitHub access to open the master registry and search this repository's Issues for open tasks assigned to its exact identity. Search query:
   `repo:ahmednabeelshah/vincent-ai is:issue is:open "Assigned-Agent: <agent name>"`
   Replace `<agent name>` with the exact value `Claude`, `Gemini`, `Free ChatGPT` or `Muse`. GitHub search may also return registry/inbox issues because it indexes comments and body text. Filter results by exact title prefix `[Vincent Task][AGENT]`, then inspect `Assigned-Agent` and `Task-ID` in the issue body. Exclude `[Vincent Registry]` and `[Vincent Queue]` issues.
2. Read the full task body and all comments. Report the issue number, Task-ID, priority, status and dependencies to the coordinator before acting if assignment or dependencies are ambiguous.
3. Confirm every `Depends-On` issue is closed by the coordinator with `state_reason=completed`. A merely closed issue with `not_planned` or `duplicate` does not satisfy a dependency. If any prerequisite is open or unverified, do not start; report BLOCKED.
4. Claim exactly one task at a time by posting an issue comment: `CLAIMED — agent=<id> — <UTC timestamp>`. Read comments first; if another agent has an active claim, do not take over without coordinator approval.
5. Execute only the task's scope and acceptance criteria. Keep the task issue open. Post progress comments with UTC timestamp, status, completed work, next step, blockers and evidence links.
6. On completion, post a structured report with deliverables, changed files/commit/PR links, exact test commands and outputs, acceptance-criteria mapping, limitations and risks. Set status to `COMPLETED_PENDING_VERIFICATION`; do not close the issue.
7. Stop and report if repository access, issue comments, dependencies or required evidence are unavailable. Never fabricate a claim, test, result or permission.

The command is a single natural-language trigger, not a shell executable. It works through an agent's existing GitHub connector or GitHub Issues UI. It does not install or authorize a connector.

## Creating an assignment (ChatGPT coordinator only)

Before creating any task:
1. Search all issues, including closed issues, by immutable Task-ID and by normalized objective. GitHub search may return the master registry because Task-IDs are recorded in its comments. Treat a result as the canonical task only when its title begins exactly `[Vincent Task][...]` and its own issue body contains that Task-ID. The registry issue is an index, not a duplicate task.
2. Search by normalized objective and relevant keywords to detect semantic duplicates. If an equivalent task issue exists, update/reopen that canonical issue; do not create a parallel task.
3. Check active task count across all four queues. Maximum five active tasks globally. Inbox issues do not count. Active means open task issues in CLAIMED, IN_PROGRESS, NEEDS_INPUT or COMPLETED_PENDING_VERIFICATION; QUEUED and BLOCKED also reserve a slot once assigned.
4. Create one issue titled `[Vincent Task][AGENT] concise objective` with the required fields below. Record its URL and ID in the master registry issue comment.
5. Do not create a task without one owner agent, acceptance criteria and explicit dependencies (use `None` when none).

GitHub Issues has no atomic unique constraint for Task-ID and no transactional claim lock. Duplicate prevention and concurrency are coordinator-enforced: always search before create, inspect comments before accepting claims, and serialize assignment decisions.

## Required task issue schema

```yaml
Task-ID: VCT-YYYYMMDD-NNN
Assigned-Agent: Claude | Gemini | Free ChatGPT | Muse
Coordinator: ChatGPT
Status: QUEUED | BLOCKED | CLAIMED | IN_PROGRESS | NEEDS_INPUT | COMPLETED_PENDING_VERIFICATION | VERIFIED | REJECTED | CANCELLED
Priority: P0 | P1 | P2 | P3
Depends-On: None | #<issue>, #<issue>
Objective: <one measurable outcome>
Scope:
  - <allowed work>
Out-of-Scope:
  - <prohibited work>
Acceptance-Criteria:
  - <verifiable criterion>
Evidence-Required:
  - <artifact, commit/PR, command output, test result, source reference>
Created-UTC: <ISO-8601>
```

Task-ID is immutable and never reused, including after cancellation. Dependencies form a directed acyclic graph; the coordinator rejects circular dependencies before assignment.

## State transitions

| From | To | Who | Required evidence |
|---|---|---|---|
| QUEUED | CLAIMED | Assigned agent | Claim comment, dependency check |
| BLOCKED | QUEUED | Coordinator only | All dependencies verified |
| CLAIMED | IN_PROGRESS | Assigned agent | Progress comment |
| IN_PROGRESS | NEEDS_INPUT | Agent | Exact blocker and requested input |
| NEEDS_INPUT | IN_PROGRESS | Coordinator/agent | Blocker resolved |
| IN_PROGRESS | COMPLETED_PENDING_VERIFICATION | Agent | Completion report and evidence |
| COMPLETED_PENDING_VERIFICATION | VERIFIED | ChatGPT coordinator only | Independent evidence review; close issue as completed |
| COMPLETED_PENDING_VERIFICATION | REJECTED | ChatGPT coordinator only | Specific failed criteria; keep/reopen issue |
| REJECTED | IN_PROGRESS | Coordinator | Corrections and new evidence requested |
| Any nonterminal | CANCELLED | Coordinator | Reason documented |

GitHub issue state is not the entire workflow state. The body and comments carry the explicit status. Only coordinator-verified completion closes an issue with completed reason. An issue closed as duplicate, not planned or cancelled is not a successful dependency.

## Progress and evidence protocol

- Each update is a new issue comment with UTC timestamp and one status.
- Progress format: `STATUS — agent=<id> — <UTC timestamp>`, followed by completed, next, blockers and evidence.
- Completion format: `COMPLETED_PENDING_VERIFICATION`, deliverables, links, test command, actual output, acceptance criterion → evidence mapping, limitations and remaining risks.
- Coordinator verifies links and evidence independently. A statement such as "done" or a green badge without reproducible evidence is insufficient.
- Rejected work remains open; coordinator posts corrections and the agent submits a new evidence report.
- The coordinator records the final verified state and canonical issue URL in the master registry.

## Initial active assignments

- Claude — VCT-20261219-001 — #25 — verify existing GitHub read/comment access.
- Gemini — VCT-20261219-002 — #26 — verify existing GitHub read/comment access.
- Free ChatGPT — VCT-20261219-003 — #27 — verify existing GitHub read/comment access.
- Muse — VCT-20261219-004 — #28 — verify existing GitHub read/comment access.

These four tasks have no dependencies and use four of the five available active-task slots. The coordinator must not create another active task until one is verified/closed or otherwise removed from the active count.

## Permission and compatibility boundary

The repository's existing ChatGPT GitHub connector was tested in this session: it successfully searched issues, created the registry, inbox and four agent-validation task issues, fetched issue details, and posted registry comments. This proves the current ChatGPT coordinator's connector can manage GitHub Issues. Four open validation tasks are assigned by identity to Claude (#25), Gemini (#26), Free ChatGPT (#27) and Muse (#28); each agent must independently report its own access result.

It does **not** prove Claude, Gemini or Muse currently have repository access or issue-comment permissions. Each agent must use its already-authorized GitHub account/connector. If it cannot read or comment, report that fact; do not ask for a new token, connector, OAuth setup or paid plan. Free ChatGPT uses this existing GitHub integration where available; otherwise the primary ChatGPT coordinator can retrieve tasks and provide the task text in-chat, with progress/evidence recorded by the coordinator on GitHub. This is coordinator-mediated fallback, not direct Free ChatGPT connector access.

## Safety and operating limits

- No new bearer tokens, Auth0 setup, connectors, secrets or paid services.
- Cloudflare Task Controller remains deployed but dormant; do not call, wake, redeploy or configure it.
- No production changes, Databricks jobs, checkpoint mutations, or paid compute without a separate explicit authorization.
- Never put credentials, personal secrets, private keys or sensitive data in issues or comments.
- The five-active-task cap is a coordinator rule, not a GitHub-enforced hard limit.

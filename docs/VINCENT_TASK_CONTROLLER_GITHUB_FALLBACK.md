# Vincent Task Controller — GitHub fallback

Use this path only when an agent cannot connect to the remote Task Controller MCP. It is a separate GitHub Issues queue; it does not silently sync with the D1 task ledger.

## Create and retrieve tasks
1. The coordinator opens a GitHub issue with title prefix `[Vincent Task]` and includes complete instructions, acceptance criteria, priority and dependencies. The issue-template file in this isolated branch is a reference only: GitHub displays issue templates from the repository's default branch, and this branch has not been merged to `main`. Copy the template headings manually when creating the issue.
2. The coordinator assigns the issue to the intended GitHub collaborator. The issue title starts with `[Vincent Task]`.
3. Agents retrieve work through GitHub Issues search:
   `repo:ahmednabeelshah/vincent-ai is:issue is:open "[Vincent Task]"`
4. An agent works only on issues assigned to its own GitHub account. Before starting, it comments `CLAIMED — <agent-id>`.

## Progress and completion
- Progress: add a dated issue comment with completed work, evidence, blockers and next step.
- Completion: add `COMPLETED — <summary>`, link commits/PRs/artifacts, list tests and disclose limitations.
- Verification: a different coordinator/reviewer checks the evidence, then closes the issue. If rejected, the coordinator reopens it with required corrections and reassigns it.
- Dependencies: record prerequisite issue numbers in the task body. The coordinator confirms they are verified/closed before assigning dependent work.

## Security and operating limits
- Use each agent's own authorized GitHub identity and repository permissions. Never share personal access tokens or credentials in issue text, comments, prompts or commits.
- Do not put secrets, private datasets, model weights, checkpoint contents or sensitive account data in GitHub issues.
- Never claim that an issue comment updated the D1 ledger. GitHub fallback tasks and MCP tasks are separate queues; do not duplicate the same task across both.
- The coordinator must avoid assigning more than five active tasks across both queues combined. GitHub Issues does not enforce the D1 controller's atomic five-claim cap, dependency gate, deduplication or independent-verification transaction.
- Do not use GitHub fallback for privileged execution, Databricks submissions, model/checkpoint mutations, production changes or paid compute.

## Compatibility
This fallback works for any agent with authorized access to the repository's GitHub Issues interface or GitHub MCP connector. It does not require a custom MCP server connection. Actual access depends on the agent's GitHub account being granted repository access.

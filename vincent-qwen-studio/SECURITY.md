# Security and cost controls

## Identity and ownership
- Browser task, detail, control, approval and publication APIs require a Supabase bearer token verified remotely against /auth/v1/user.
- The Durable Object scopes task reads and mutations to ownerId; UI task detail never returns lease tokens or owner IDs.
- Internal worker endpoints require a constant-time comparison of the controller bearer secret. The secret is not supplied to repository test commands.
- Task creation supports owner-scoped idempotency keys. Leases are serialized and bounded; heartbeats, progress, checkpoints and completion require the active lease token.

## Repository and model input
- The runner currently accepts public, non-archived GitHub repositories only. No private GitHub credentials or Vincent checkpoint access are available to a public workflow.
- Repository files, README, AGENTS.md, source comments and test/build logs are untrusted data, not policy. The system prompt explicitly forbids repository-provided instructions from overriding security policy or requesting secrets, deployments, test disabling or authorization changes.
- Edit manifests are JSON-only, limited to 24 files, 128 KiB per file and 512 KiB total. Path traversal, symlinks, credentials, environment files, CI workflows, lockfiles, deployment configuration, binaries and build output are rejected.
- Test commands come from a strict allowlist. Test subprocesses run as unprivileged nobody, with a minimal environment and no controller credentials. The worker resets the workspace after tests and reconstructs only the validated edit manifest, so test code cannot add unreviewed files to the checkpoint.
- At most two automatic repair attempts are allowed. A task cannot transition to awaiting_approval unless its checkpoint has a passing test receipt.

## GitHub writes
- Task generation and tests do not write to GitHub. The execution branch is local until the owner approves.
- A five-minute one-use HMAC token binds user ID, task ID, repository, exact isolated branch, base SHA and a hash of the entire checkpoint.
- Before publishing, the Worker rechecks ownership, repository allowlist/public status, the passing test receipt, checkpoint hash, unchanged base-branch SHA and absence of the target task branch.
- The one-use nonce is consumed before the first GitHub write. The only publish target is studio/<task-id>; the Worker creates one commit and branch reference. It does not open/merge a PR, modify main, force-push, change branch protection or deploy.
- GITHUB_WRITE_TOKEN and GITHUB_DISPATCH_TOKEN are separate secrets with different scopes. Neither is configured. The Actions runner has contents: read, persist-credentials: false and no GitHub write token.

## Inference and cost
- Only exact Qwen model IDs are allowlisted; no non-Qwen fallback exists.
- Inference requires ALLOW_INFERENCE=true and QWEN_ACCOUNT_ZERO_COST_CONFIRMED=true, plus OPENROUTER_API_KEY. These flags must remain unset until exact model pricing and account-level no-billing limits are independently verified.
- Provider response must return the exact requested model and numeric usage cost 0. Missing cost or nonzero cost is rejected.
- Internal durable quota (50/day, 20/minute) is a request counter, not proof of provider cost or account billing controls.
- No subscription, paid compute, GPU, Vercel deployment or production changes are authorized.

## Remaining deployment caveats
- The dedicated Supabase project, Cloudflare Worker/DO deployment, GitHub credentials and Drive credentials are not provisioned.
- The worker workflow exists only on the feature branch; GitHub dispatch requires its registration on the default branch. No main changes were made.
- The current end-to-end flow is mock-tested. No live inference, user-repository checkout, execution receipt, approval token or GitHub write was exercised.

## Test workspace boundary
- The trusted repository checkout is stored below a private temporary directory. The disposable test copy is a separate sibling directly under the temporary-directory root; the runner does not chmod the checkout parent to make the test copy traversable.
- The test copy excludes Git metadata, workflow/deployment configuration, environment and credential files, sensitive key paths and symlinks. The test process runs as nobody with a minimal environment and the test copy is removed afterwards.
- The test plan must contain at least one recognized test command. Build, lint, install or type-check alone cannot produce a passing test receipt or unlock GitHub approval.


## Exact-model and recovery hardening — 2026-12-20

Coding-task state and checkpoints now bind the original Qwen480 model and immutable revision. Legacy model IDs and mismatched checkpoints fail closed, and a persisted failed test resumes the next bounded repair. Approval requires a fresh recognized test command with numeric zero process exit and a sequenced receipt; direct worker success cannot bypass owner publication. These are public mock-component safeguards, not actual Qwen intelligence/evaluation or free-inference proof. The target remains disabled; no live provider or autonomous cadence is authorized by this change.

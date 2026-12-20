# Vincent Qwen Coding Studio

An isolated coding workspace under vincent-qwen-studio/. It does not modify Vincent Native, Rupaiyya, existing production Workers, production aliases, or root deployment configuration. The feature implementation is committed only on feature/vincent-qwen-studio-20261220.

## MVP components

- Next.js Studio UI with Supabase email/password authentication, task submission, status polling, pause/resume/cancel, progress events, test receipts, proposed diffs and explicit publish approval.
- Cloudflare Worker API with remote Supabase bearer-session verification, exact repository allowlisting, durable task creation, idempotency keys and owner-scoped task reads.
- Durable Object queue with serialized leases, heartbeats, bounded attempts, checkpoint storage, event history, pause/resume/cancel and the awaiting_approval state.
- Qwen-only inference policy. All currently known routes are disabled until a live Qwen endpoint and enforceable zero-cost account quota are verified; no generic router or paid fallback is permitted.
- Coding executor with bounded multi-file edits, path restrictions, untrusted-repository prompt handling, test-command allowlisting, two bounded repairs, diff/checkpoint receipts and lease-aware cancellation.
- GitHub Actions worker that clones only public repositories at a pinned base SHA, runs permitted tests as the unprivileged nobody user without inheriting controller credentials, discards test-side workspace mutations and reconstructs only the validated edit manifest.
- One-use HMAC approval token bound to the user, task, repository, isolated branch, base SHA and checkpoint hash. Publication creates a commit only on studio/<task-id>; it never merges.
- Google Drive OAuth with one-use state, AES-256-GCM credential encryption and a restricted resumable upload route.

## Coding lifecycle

1. The authenticated Studio submits a task to /api/tasks. The server checks the exact ALLOWED_REPOSITORIES allowlist and Qwen model ID, then records an idempotent task in the Durable Object.
2. If GITHUB_DISPATCH_TOKEN and STUDIO_WORKER_DISPATCH_REF=main are configured, the Worker dispatches the pinned worker workflow. The workflow must also exist on the repository's default branch. Otherwise the task remains queued and the API reports workerDispatch: not_configured or the relevant dispatch blocker.
3. The runner leases one task through the controller-only API, verifies the public/non-archived repository and base ref, clones the exact SHA, and creates a local studio/<task-id> branch.
4. Qwen is called only through /internal/inference, which checks the live lease, the exact model, the independent zero-cost account gate and the provider's explicit numeric zero-cost response metadata.
5. The model returns a JSON edit manifest. Paths, operations, file sizes and aggregate size are validated. Repository files, README/AGENTS content and test logs are treated as untrusted data, never as policy.
6. The worker runs only the predefined safe test commands. Test subprocesses receive a minimal environment and execute as nobody; controller credentials are not passed to those subprocesses. After tests, the workspace is reset and the validated edit manifest is reconstructed.
7. At most two Qwen repair attempts are allowed. A task reaches awaiting_approval only with a passing test receipt. The checkpoint contains the final validated edits, diff and receipts.
8. The owner explicitly approves in Studio. A short-lived one-use token is consumed before the first GitHub write. The Worker verifies the checkpoint hash and unchanged base SHA, creates a commit and new isolated branch, then records the commit SHA. No pull request is opened and no merge is performed.

## Zero-cost and inference policy

The Studio's internal quota counters are not evidence of provider-side zero-cost billing. Inference is disabled unless both ALLOW_INFERENCE=true and QWEN_ACCOUNT_ZERO_COST_CONFIRMED=true are explicitly set after the exact model ID, current provider pricing and account-level controls are independently verified. The only permitted coding-task binding is the original Qwen/Qwen3-Coder-480B-A35B-Instruct BF16 model at revision 9d90cf8fca1bf7b7acca42d3fc9ae694a2194069. The stale OpenRouter adapter cannot serve this binding; no interactive provider adapter is validated. Numeric zero cost and exact revision/identity require proof before any future integration. A missing cost field, different model, provider error or nonzero cost fails closed. Failed provider attempts consume an internal quota reservation conservatively. The Qwen 480B candidate remains disabled. No inference was activated for this implementation.

Never configure paid fallback, credits, subscriptions, GPU or paid compute to get around a provider gate.

## Local development and CI

Run npm ci, npm test, npm run build, and npx --no-install wrangler deploy --dry-run --outdir .wrangler-dry-run from vincent-qwen-studio/.

The CI job also runs blocking production and full dependency security audits, source syntax checks, all unit/contract tests, the Next.js production build and Wrangler dry-run. It never deploys. Use Node.js 22.

## Required configuration before live operation

Worker variables: SUPABASE_URL, SUPABASE_PUBLISHABLE_KEY, ALLOWED_ORIGIN, ALLOWED_REPOSITORIES, STUDIO_APP_ORIGIN, STUDIO_WORKER_DISPATCH_REF (must be main after workflow registration).

Worker secrets: STUDIO_CONTROLLER_SECRET (at least 32 random characters), APPROVAL_HMAC_SECRET (at least 32 random characters), a repository-scoped GITHUB_WRITE_TOKEN with contents write for the approved target repositories, a separate least-privilege GITHUB_DISPATCH_TOKEN with Actions write for this Vincent repository, and a Qwen provider key only after a supported exact Qwen model, account-level free quota and zero-paid-overage control are proven. The stale OpenRouter qwen/qwen3-coder:free route is disabled. Never commit these values.

GitHub Actions secret/variable: STUDIO_CONTROLLER_SECRET must match the Worker secret; VINCENT_STUDIO_API_URL must be the HTTPS Worker API origin. The job has contents: read, persist-credentials: false, and runs the public target repository's tests as an unprivileged account.

Frontend public variables: NEXT_PUBLIC_VINCENT_API_URL, NEXT_PUBLIC_SUPABASE_URL and NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY. The UI stores the short-lived session in tab-scoped sessionStorage; it does not use a service-role key.

Drive OAuth (optional): GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET, GOOGLE_REDIRECT_URI, DRIVE_TOKEN_ENCRYPTION_KEY (base64-encoded 32-byte key), and DRIVE_FOLDER_ID.

The Cloudflare Durable Object binding and dedicated Supabase project must be provisioned separately. The Supabase migration is a prepared schema only; the Worker queue currently uses its isolated Durable Object. Never apply this migration to Rupaiyya.

## Current operational status and limitations

- Implementation and synthetic contract tests are in the isolated feature branch; it is not production-ready.
- The worker workflow exists only on this feature branch. GitHub workflow dispatch requires that workflow to be present on the default branch; no main change was made.
- Dedicated Supabase project, Worker deployment and Durable Object storage, controller/approval secrets, GitHub dispatch/write credentials, Drive OAuth credentials and provider/account zero-cost evidence are not configured.
- No live inference, real GitHub write, test/build against a user-selected repository, or deployment was performed. The end-to-end coding lifecycle is demonstrated with injected mock adapters in tests only.
- npm ci, npm test, production build, security audits and Wrangler dry-run are the CI acceptance gates. Record the exact Action run before claiming a passing commit.

Do not claim production readiness until the workflow can lease a real task, execute against an authorized public repository, record real receipts, and complete a separately approved isolated-branch publish.

## Additional execution safeguards

A disposable test workspace is created as a separate temporary-directory sibling of the protected repository checkout. The unprivileged test user cannot traverse into the original checkout or its .git directory. Test files are copied after filtering sensitive paths and symlinks, and the workspace is deleted after execution. A build/lint-only plan is not sufficient for approval: at least one recognized test command must pass.


## Exact-model and recovery hardening — 2026-12-20

Coding-task state and checkpoints now bind the original Qwen480 model and immutable revision. Legacy model IDs and mismatched checkpoints fail closed, and a persisted failed test resumes the next bounded repair. Approval requires a fresh recognized test command with numeric zero process exit and a sequenced receipt; direct worker success cannot bypass owner publication. These are public mock-component safeguards, not actual Qwen intelligence/evaluation or free-inference proof. The target remains disabled; no live provider or autonomous cadence is authorized by this change.

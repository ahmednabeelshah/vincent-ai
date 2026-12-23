# Databricks result consumer bridge (2026-12-23)

## Scope

This isolated bridge ports only the existing result reporter, chain planner, Claude routine trigger and durable trigger ledger into `main`. The original research branch and its other notebooks, experiments, registries, checkpoint files and unrelated workflows are not merged.

The bridge is event-driven by `workflow_dispatch` only. It has no cron, no polling and no Databricks SDK dependency. It does not submit, repair, cancel or otherwise mutate Databricks jobs. It does not join or schedule the 15-minute frontier CPU research workflow.

## Dispatch contract

After the watcher has successfully published both `research/controller/results/<batch>_<run_id>.json` and `WATCHER_STATE.json` to main, its caller explicitly dispatches `vincent-databricks-result-consumer.yml` with `batch`, `run_id`, `publication_sha` and `fire=true`. GitHub's `GITHUB_TOKEN` can create a `workflow_dispatch` run; ordinary push-triggered workflows would be suppressed. The workflow file must already exist on the default branch.

The bridge checks:
- batch, parent run, job, task and source commit against `ACTIVE_RUN.json`;
- watcher receipt identity, `PUBLISHED`, `TERMINATED`, and `SUCCESS`;
- publication commit ancestry and exact result, WATCHER_STATE and ACTIVE_RUN blob identities, and rejects stale batches;
- exact result batch, controller completion status, CPU-only and no-promotion safety envelope;
- each reported unit's `class == 0`. In the existing controller, class 0 (OK) is emitted only when the reviewed child receipt confirms `actual_model`, `parent_from_vault`, `parent_unchanged`, `frozen_unchanged` and `marker_unchanged`; source verification is supplied by the reviewed controller job. Missing integrity evidence classifies as REVIEW and is rejected.

Malformed, stale, failed, mismatched, incomplete or integrity-failing events stop before a Claude reservation. A delayed dispatch whose publication commit is not yet visible returns DELAYED without writing state; replaying the same event after publication is safe.

## Exactly-once and recovery

The existing `CLAUDE_TRIGGER_STATE.json` is preserved, not recreated. Each event key is `batch:<batch>_<run_id>`. The workflow commits the `dispatching` reservation before any Claude request. Duplicate, fired, unknown, failed-HTTP and reconciled events cannot be fired again. The existing 300-second cooldown and explicit 429-only bounded retry remain.

This is an at-most-once external side-effect protocol with durable write-ahead reservation, not a mathematically atomic transaction across GitHub and Anthropic. If a runner stops after the reservation or the provider response is ambiguous, the key remains blocked and is never automatically retried. The manual `reconcile` command records either the exact provider session receipt (`fired`) or authoritative evidence that no session was created (`reconciled_not_fired`). Both outcomes are terminal for that event key. No automatic re-fire is performed after reconciliation; any new attempt requires a separately approved new event key.

Example manual reconciliation (only after external evidence is independently checked):

```bash
python3 -m research.controller.consumer.consumer_bridge reconcile \
  --key batch:1_715219516282053 --decision fired \
  --evidence "provider receipt reference <verified-reference>" \
  --session-id session_<verified-id> \
  --session-url https://claude.ai/code/session_<verified-id>
```

Commit the reconciled ledger to main before replaying or processing later events. Do not use a fabricated session ID or treat a transport timeout as proof of failure.

## Activation gates

- `VINCENT_CLAUDE_TRIGGER_ENABLED` must equal `true` and dispatch input `fire` must be true before the bridge reserves or calls Claude. Leave the variable unset/false until separately approved.
- The watcher caller requires `actions:write` to explicitly dispatch this workflow after publication. Its polling variable `VINCENT_DATABRICKS_WATCHER_ENABLED` remains unset/false.
- The Databricks GitHub OIDC identity, `CAN_VIEW` job ACL, existing Claude secrets, and external 12-hour backup schedule are separate configuration items. This PR changes none of them.
- PR #36 remains draft. This bridge PR does not merge it or activate polling.

## Test coverage

The isolated standard-library test suite covers valid identity, duplicate reservations, delayed publication, malformed result, failed Databricks state, non-OK checkpoint-integrity class, already-consumed ledger, and both manual reconciliation outcomes. Trigger tests reuse the existing research-branch test cases with imports redirected to this isolated package. No live Databricks or Claude request is used.

## Separation and cost

Only free GitHub Actions CPU is used for small contract tests and the manually dispatched consumer. No model weights, checkpoints, private data, GPU, paid compute, external model API or Databricks execution is involved. Workflow paths and concurrency are separate from the 15-minute frontier workflow.


## Verification and integrity boundary

GitHub Actions run [51370724228](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51370724228) passed 25 tests (bridge contracts plus the existing Claude trigger suite), including the rerun-attempt fence, stale-event rejection and publication receipt blob binding. Watcher-side identity/YAML tests [51370276113](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51370276113) passed 15 tests. These are mocked/offline contract tests only; no live Databricks output read or Claude request was performed.

The current published controller result schema does not include a raw checkpoint SHA-256 or checkpoint bytes. Therefore this bridge validates the existing controller's per-unit class-0 integrity attestation, exact source/run/task pins and publication blob, but it does not independently hash the private checkpoint itself. If an independent checkpoint digest is required, that requires a separately reviewed notebook/result-schema change and new live evidence. This PR fails closed when class-0 integrity evidence is missing or nonzero.

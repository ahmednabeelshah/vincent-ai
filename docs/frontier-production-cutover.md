# Frontier production cutover

This is a main-based integration, not a merge of the prior feature branch.
Existing schedules, checkpoint paths, Vercel isolation and batches 1–60 are preserved.
The earlier feature ledger used file locks/cache and independent per-consumer ceilings; it did not provide cross-run atomic admission. Its generation workflow used temporary output and lacked a durable publisher.

## Production wiring
Three Inferaft consumers share a GitHub Contents CAS state file on
`research/inferaft-frontier-shared-state`: coding, native teacher and dataset.
Coding's pre-existing ledger remains an additional restriction. Maximum aggregate
10M rolling 24h and 4M rolling 5h, while 5M/2M remain ring-fenced for coding.
The 24h window is conservative relative to a calendar-day reset. Reservations
include full output cap plus serialized UTF-8 bytes and framing margin. Actual
usage reconciles terminal responses. Unknown in-flight calls remain charged until
reviewed; missing usage charges the whole reservation. Billing/overrun locks the
ledger. State updates are authenticated CAS; conflicts never cause a duplicate
provider call. No cache or runner-local lock is treated as cross-run persistence.

The teacher checks the existing corpus hashes and claims each new structured
prompt in a shared, sharded exact/skeleton hash registry before returning it.
Teacher and dataset claims share the same namespace. Skeleton dedup handles
numeric/list variants; it does **not** prove semantic equivalence across paraphrases.
Historical teacher text not present in the existing corpus cannot be retroactively
deduplicated. Intentional reuse of one teacher batch for multiple training cycles
is unchanged. Claims may be stranded if a job fails after claiming but before
persisting a record; this sacrifices an example rather than admitting duplicates.

The existing native workflow hosts a bounded dataset job parallel to training, with one durable
hourly claim, no extra scheduler. Generation uses public prompts only. A second
blind call solves the proposed problems and provides executable check code, run
in the OS sandbox; empty output is rejected. These are same-model correlated
checks and not independent human correctness/difficulty certification. Records
are labelled accordingly. A sandbox preflight happens before any generation.
The data checkout includes all historical batches and their manifest. New verified
rows are appended to pending state, and only full 500-row batches become numbered
files. A single non-force push publishes pending/new batch/manifest, and its
remote ref is verified. Originals are never changed or deleted. No local fallback.

## Activation gate
Default: **disabled**. No new provider consumption until the owner verifies
that the free plan cannot bill, all API consumers for this account use this ledger
(including external use), and prior unmanaged requests have drained. Confirm
10M/day and 4M/5h with the provider dashboard; do not guess external usage.
The state policy is deliberately initialized without approval.
After these facts are verified, set a bounded policy on the state branch:
`free_only_confirmed: true`, `exclusive_account_confirmed: true`,
`ready_after` at least 24 hours after the last unmanaged request (if no trustworthy
conservative baseline), `expires_at` a reviewed policy expiry, and explicit
nonnegative `external_day_upper` / `external_5h_upper` bounds that cover any untracked usage.
Never overwrite accumulated entries or clear a billing lock to enable calls.
At cutover, set `VINCENT_SHARED_QUOTA_ENABLED=true` for all three consumers together;
allow old workflow runs to drain before enabling dataset generation via
`VINCENT_FRONTIER_DATASET_ENABLED=true`. Until then existing native and coding
schedules continue their previous paths, and the new dataset lane makes no live calls.
Verify exact CI and then a sanitized normal-run receipt; if quota unavailable,
report HOLD and do not issue requests. Disabling dataset generation does not
stop native research. Revoke shared admission and review policy if account
exclusivity or free status changes. No checkpoint/promotion or Vercel changes.

No provider inference, training, deployment or paid resource was invoked in
local contracts. Tests use a simulated atomic store; a live GitHub state CAS and
provider receipt are required before claiming verified production activation.

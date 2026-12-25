# Native research lane integration — 2026-12-25

## Change

The existing `python -m vincent.frontier_autonomy.runner cycle` entrypoint now invokes `run_native_lane_cycle` after the established frontier cycle. It persists lane state through the same existing state store. No second cron, scheduler, quota ledger or provider client is created.

## Fail-closed live boundary

The CLI default deliberately injects no live adapters. Its campaign snapshot reports `global_visibility_attested=false`; the lane now refuses to proceed until a shared campaign inventory is explicitly attested. This check happens before quota inspection, provider calls, CPU lease use or experiment execution. The default result is `HOLD_CAMPAIGN_VISIBILITY_UNVERIFIED`, persisted to `native_research_lane.json`.

When adapters are supplied by an authorized host, the existing lane still requires:
- the same verified Inferaft shared quota ledger;
- a healthy shared CPU lease and positive free CPU/memory;
- explicit owner CPU authorization for non-fixture execution;
- independent evaluation before candidate persistence;
- no automatic promotion.

The public GitHub CPU workflow does not receive Databricks credentials, private checkpoint access or Inferaft credentials through this integration. The current default therefore performs no external inference and no compute submission. It records a safe hold until a trusted adapter can attest shared campaign visibility and the exact shared quota/lease state.

## Verification

Added tests verify that missing global campaign visibility blocks before quota/provider calls, that the default adapter persists a hold, and that the existing CLI cycle includes the lane result. Existing lane tests now explicitly mark their fixture campaign inventory as globally attested.

# External engine repair, 2026-12-24

## Recovered evidence

Run 51532085085: proposal completed, candidate artifact 17745992161 uploaded,
CPU job skipped, publish job reported success without publishing. Downloaded ZIP checksum
10100395cc52faf86d8322f62052fe2d52f89e6e9bc41aa662309e27e7109f6c matched API metadata;
patch checksum b2143e79097fa69c177e14ae0f011b26a8cdd72cb07424f2163389c6941aa30d
matched the task journal. Exact base ff52a754131a81a3c0dc8b7cbb47034beb791f63:
git apply --check failed at bridge_fold.py:86. Patch independently also includes unresolved
signature and removes BLOCK while retaining uses. It is not a repair input. Its 3
successful requests used 33,547 input and 16,219 output tokens (49,766 total).
Previous PRs 66, 67, 69, 74 reviewed; state branch shows task held and consumed.
All historical state and authorizations unchanged.

## Staged infrastructure changes

- Correct actual newline bytes; validate expected task and SHA, reject failure artifacts.
- PR-only output probe runs production shell against valid, missing, corrupted,
  review-failed and injection-shaped artifacts, with actual Actions downstream job
  requiring the two outputs and downloading/digest-checking an artifact. A mandatory
  receipt job fails if downstream admission is skipped. No secret or model requests.
- Persist queue consumption and lease in one state-branch commit; require successful
  claim job before proposal or publication; retain expired lease as interrupted receipt.
- Static clone/apply check before review; lexical global-name detection plus existing
  AST validation; pass full available context to review and correction; repeated patch
  digests rejected.
- Explicitly opted-in new tasks may undergo up to two CPU-triggered correction attempts
  under the original logical authorization, with exact CPU receipt and patch digest,
  via existing controller cadence. No new scheduler or token caps.
- Hold subsequent tasks during provider cooldown; no new fallback routing.
- Surface untested or unpublished outcome as workflow failure after recording receipt.

## Verification and outstanding gates

Local baseline 74 tests; repaired 78 tests passed, including actual local CPU failure
and corrected CPU pass with mocked model responses, and interrupted lease accounting.
Production gate shell probe passed locally. Recovered patch rejected without inference.
No GitHub CI or live Databricks success is claimed by this document.
The local test harness is not a hostile-code OS isolation boundary: existing CPU runner
still needs stronger isolation, comprehensive import/interface checks, aggregate
authorization usage across retry receipts, and full independent workflow review.
Do not activate the fresh logical cycle or merge until all required offline gates pass.

## Second implementation checkpoint

Initial GitHub run 51537283953 passed contracts, real output probe, downstream admission,
artifact transfer/digest and final skip-detection receipt. All production jobs skipped.

Second revision adds a mandatory network-disabled, read-only, non-root Docker CPU
boundary to live test jobs and an actual PR-only boundary probe using the same image.
The image uses pinned existing CPU dependencies; generated code receives no credentials
or writable repository, and the publisher requires the isolation receipt. Container
CPU/RSS metrics are intentionally null rather than misrepresenting Docker client metrics.
Local host cannot run Docker, so the isolation probe must pass real GitHub CI.

Also adds local-import resolution/public-interface preservation checks, exact full
context rather than lossy summaries, provider-wide cooldown admission, corrupt receipt
holding, incomplete finish-reason rejection, billing gate and logical-cycle cumulative
usage. Mocked CPU correction now publishes to a local isolated Git remote, verifies
its main is unchanged and records one consumed authorization. Local 82 tests,
81 pass and Docker-only test skipped; no live inference. Review remains required.

## Third checkpoint and task-specific gate

Second GitHub run 51537988431 passed every PR job, including real Docker non-root
read-only and network denial, CPU failure-to-correction-to-isolated publication.
Production jobs all skipped. The third revision rehearses independent production
claim/propose, CPU test, and publication/receipt across actual GitHub separate jobs
using deterministic Git fixture reconstruction, mocked provider roles, real
candidate/state/test artifacts and final local bare-remote publication; no live state or
credentials. The initial proposal portion passed locally. GitHub CI must verify the
complete cross-job flow.

A narrow proposed live task is `benchmark-logsumexp-positive-infinity-001`,
confined to `vincent/benchmarks/metrics.py` and its numerical logsumexp behavior.
Independent `tests/candidate_contracts/metrics_logsumexp.py` has four cases:
the unchanged baseline passes three and fails the positive-infinity case. This
test is task-specific, deliberately not named test_*.py so the known baseline
defect does not break general CI. A passing candidate must preserve finite and
negative-infinity behavior, NaN propagation and the existing TruthfulQA score.
No model-backed candidate or new authorization has been created yet.

## Cross-job rehearsal result and final digest binding

GitHub run 51538652970 completed successfully: actual mocked claim/proposal and
production output-file parsing; candidate and state artifact transfer; real
Docker-isolated CPU validation; transfer of CPU receipt; isolated local Git
remote publication; persisted queue/journal/receipt with one consumed mock
authorization; mandatory terminal gate success. The production jobs were all
skipped. The final revision binds candidate metadata+patch and the test-result
bytes to independent upstream job output hashes, rejecting coordinated artifact
corruption and forged PASS receipts. Local 84 tests: 83 pass, one Docker-only
test deferred to GitHub. Repeated static correction and modified transfer digests
are independently rejected. Final head needs its own GitHub verification.

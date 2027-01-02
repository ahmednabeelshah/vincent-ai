# Databricks candidate recovery and CPU-test gate repair

Date: 2026-12-24

## Run 51493577944

The run claimed task `fpoc-persist-compiled-artifacts-001` and completed proposal generation and review. Its CPU-test job was skipped; publication job completed but did not publish a branch. The candidate artifact was recovered without repeating Databricks inference:

- Artifact ID: `17729953366`
- Artifact name: `vincent-external-candidate-51493577944`
- ZIP SHA-256: `49803aa8f84d988fb2371414f26a8245697c27fb39e557962e9fee8a51222a8d`
- Patch SHA-256: `4b9dc0d1d9683dac4c79d83ab170113c1635a0131aa6e35a28e99d4ab80d6573`
- Candidate review metadata: `PASS`, status `AWAITING_ISOLATED_TEST`
- Databricks requests: 3 (reasoning GPT-OSS-120B, coding Qwen 3.5 122B, verification Llama 4 Maverick)
- Usage: 32,250 input tokens, 8,743 output tokens.

## Independent CPU audit: FAILED, no publication

The recovered patch was checked on CPU without invoking Databricks. It failed 3 of 5 focused checks:

1. The unified-diff hunk declares 387 added lines while the patch contains 484. `git apply --stat` reports only 387 additions and applying it produces a truncated module.
2. `generate_key` returns the same key for matrices with different tensor contents, violating content-addressing.
3. After applying the declared hunk, `put_artifact` is truncated after the disabled-cache branch, returns `None` with cache enabled, and writes no manifest.
4. The candidate changes only `compiled_artifact_store.py`; it does not integrate the store with `BridgeFolder`.

The artifact is therefore not eligible for publication, even though the model-generated review verdict was PASS. No candidate branch was created and no merge or production change occurred.

## Workflow and patch-integrity fixes

- PR [#66](https://github.com/ahmednabeelshah/vincent-ai/pull/66), merge commit `8cb99844f3d978d39798291e7badc7dd0a7ee609`: the proposal job now verifies candidate JSON, status, review verdict, base SHA, changed paths and patch digest in a dedicated output step. The CPU-test job consumes this explicit `candidate_ready` output. CI [51509514768](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51509514768) passed 75 tests.
- PR [#67](https://github.com/ahmednabeelshah/vincent-ai/pull/67), merge commit `0bcdfd663da68ec943106ddc6840d94f4b47f939`: unified-diff hunk counts are now validated before test/publication, rejecting truncated and overlong patch bodies. Regression test reproduces the malformed-hunk class found in this artifact. CI [51509897161](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51509897161) passed 76 tests.

## State and safeguards

The existing task and receipt for run 51493577944 are now `REVIEW_HOLD` with `PATCH_VALIDATION`; journal is synchronized and `active: null`. The receipt records `test_passed: false`, audit findings and artifact digests. Earlier failure receipts remain preserved.

No Databricks inference was repeated. No candidate publication occurred. Billing remains UNVERIFIED. No 15-minute Databricks coding schedule was activated because successful CPU validation and candidate publication, the requested activation prerequisites, were not met. Claude's controller and watcher, checkpoints/neural banks, provider routing/quotas, production and existing schedules remain unchanged. Any future recurring Databricks execution must retain separate owner authorization and a positive explicit free-inference/billing confirmation gate.

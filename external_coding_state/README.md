# Vincent external coding state

This branch is isolated from `research/vincent-frontier-autonomy-state` and all native checkpoint storage.

Only owner-reviewed, public-repository tasks may be added to `queue.json`. Do not include secrets, private source, checkpoint paths, corpus data, personal data, credentials, or non-public research. Queue tasks must define `task_id`, `task`, `editable_paths`, `context_paths`, and a Python `test_command` using `python -m pytest` or `python -m unittest`. Optional `benchmark_command` must use the same constrained Python command form.

The workflow claims one task through a 15-minute lease in `journal.json`. Test failures persist a patch and sanitized feedback under `pending/` for a later repair cycle. Successful, independently tested candidates are committed only to isolated `research/databricks-candidate-*` branches. There is no main merge or deployment.

Inference is disabled unless the repository variable `VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED` is set to `true` after the owner verifies an actual zero-cost entitlement in the Databricks account. The GitHub secret `DATABRICKS_TOKEN` is required separately. Unity Gateway hosted-model inference is billable by default; the variable is an owner attestation, not a billing verification API.

No model prompts, reasoning traces, source context, or credentials are persisted. Receipts store only task fingerprints, model IDs, token counters, test metrics, patch hashes, candidate branch/commit IDs, and sanitized failure feedback.

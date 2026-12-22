# CPU lane enrollment qualification, lineage C, fresh source (2026-12-22)

Scope: qualification evidence for ONE exact unconsumed source. No registry change, no deployment, no Databricks call, no job submission, and no authorization is inferred from anything below. Supersedes the "no source is ready" section of CPU_LANE_QUALIFICATION_LINEAGE_C_20261222.md.

## The source

| field | value |
|---|---|
| lineage | C |
| commit (head of the push that adds the notebook) | 5a6245f24d7f2ad79a941910e922d23463098660 |
| notebook | notebooks/research/cpu_native_bank_contribution_v1.py |
| source_sha256 (file bytes, 14450 bytes) | cac7b36afa0028f6fdb3898b25a0e84afd7920e94add473f8d6989af9004c276 |
| Vincent-Review trailer | present on the head commit, exactly one line, one notebook in the commit |
| pinned CI | Vincent learning control contracts, run 50990513491, conclusion success (runs the notebook tests, the bank job tests and the gapB tests) |
| consumed | no: this source has never been submitted anywhere. The consumed v3.1 source (aebb27049df513694f2f67a9a906482c29cacd74, digest 63265235c4a9582cfaadd23f4159b4197411680873561512fc5ba5c63db09a73) is rejected by the helper and is not used |
| review digest, request_id | not available: needs the live read only review_file (Databricks MCP sign-in is refused in this session) |

What it does: loads the immutable parent read only (same admission, CPU preflight, 16 file inventory and topology gate as v3.1), measures verified program trace tasks (16 programs x 2 option rotations, disjoint from the v2 evaluation programs) and retention tasks (32) once on the unmodified parent twice (determinism check), then once with each peer bank omitted (omit_peer, the native model's own ablation hook). It reports per bank the change in response CE, accuracy, exact trace reproduction, letter readout and retention CE. Question answered: does each existing bank contribute useful computation in this parent, or only coefficients. Zero optimizer steps, no gradient, no checkpoint or remote write, parent inventory read back at the end.

## Evidence that exists now (free CPU, offline)

* tests/test_learning_control_bank_job.py (5 tests, expanded stand-in model): per bank coverage, baseline repeat identical, parameters and frozen buffers unchanged, no optimizer or write names in the module (AST check), flat report passes the schema shape check and survives the bounded run report with no key dropped, deadline truncation marks the report incomplete.
* tests/test_learning_control_bank_notebook.py (3 tests): all 70 source pins equal the repository blobs (training files unchanged: control.py e8042cff, lowmem.py 2baf2212, native_job.py 88f4776e), configuration has no steps or learning rate, the notebook fails closed outside the private job, the child contains no trainer, optimizer, backward or save.
* Contracts CI run 50990513491 on the exact head commit: success.
* Coordinator helper (research/cpu-lane-enrollment-20261222, node 22, offline): with a synthetic registry, the unregistered source routes serial (SOURCE_NOT_ENROLLED); a complete evidence bundle with a PLACEHOLDER review digest yields PROPOSED_APPEND_ONLY with execution_authorized false, compute_submitted false, deployed false; owner_review_verified false, source_already_consumed true or reviewed_ci failure are each rejected. The registry path regex is notebooks/research/cpu_<name> without the .py suffix, so the reviewed notebook_path and the entry must use the form the live review returns.

## Audit fields

| field | status | basis |
|---|---|---|
| parent_read_only | designed and tested offline, not yet proven natively | zero optimizer steps by construction, AST test, parent inventory equality readback in the child |
| unique_job_scratch | designed | only receipt.json (under 1 MiB) in a private temp directory; scratch_bytes proposal 67108864 (same as the accepted lane D entry) |
| no_remote_writes | designed | report only through the bounded run output |
| free_only | yes | free CPU only; no GPU, no paid compute |
| reporting_complete | proven offline | flat report with every key surviving the bounded view; the live run must confirm the key counts |
| resource_budget_reviewed | estimate, not measured on the native model | memory_bytes proposal 6442450944 (v3.1 training peak was 4.69 GiB RSS with gradients; inference only is lower); 4 threads, 1 task; time estimate about 35 to 60 minutes (about 29 conditions x 64 sequences at roughly 1 second per sequence, extrapolated from the 21.5 second v3.1 step); hard budget 7200 seconds, after which the run truncates and reports incomplete instead of continuing |
| data_admission_verified | yes by construction | generated programs only; no external data; 29 quarantined registrations untouched |
| owner_review_verified, review digest, source_already_consumed false in the live record | pending | needs review_file by an authorized Vincent General session and the owner |

Proposed registry entry (values for the coordinator, not applied): lineage C, commit 5a6245f24d7f2ad79a941910e922d23463098660, source_sha256 cac7b36afa0028f6fdb3898b25a0e84afd7920e94add473f8d6989af9004c276, notebook_path as returned by the live review, scratch_bytes 67108864, memory_bytes 6442450944, read_only_parent true, job_local_scratch true, persistent_writes false, threads 4, tasks 1.

## What is still needed, in order (none done here)

1. An authorized Vincent General session runs the read only review_file on this exact commit and path and the read only cpu_prepare; the digest and the first 32 hex characters (request_id) are posted on issue 19.
2. The coordinator verifies the audit and proposes the append only registry change (a separate owner authorized config only deployment; lane D is not touched and no running job is interrupted).
3. The owner authorizes exactly one free CPU submission naming that request_id. Until then nothing runs and this source stays unconsumed.

## Claim limits

A completed run would show what each bank does inside the actual parent on generated program tasks. It would not show generation quality, would not show what training could make of a bank, and does not change any checkpoint. The stand-in bank study (round B, banks arms) answers the same question only for frozen random banks and is not evidence about the real banks.

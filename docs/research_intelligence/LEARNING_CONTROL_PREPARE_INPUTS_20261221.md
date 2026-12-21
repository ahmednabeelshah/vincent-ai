# Prepare inputs for the native learning control pilot (2026-12-21)

Status: NOT SUBMITTED. Nothing was executed. The cpu_prepare admission has NOT been run because it needs the reviewed research CI run id for the notebook commit, which only the owner can supply (the workflow posts no receipt).

| input | value |
|---|---|
| notebook path | notebooks/research/cpu_native_learning_control.py |
| notebook commit (carries the Vincent-Review trailer) | 7326986816790bed9a5e89da0550a3b45e728feb |
| notebook sha256 | b6966121cf2d604e672db62b9bbaec212efb7516b85a3fa8200794deeeac3118 |
| review digest (vincent_general_review_file, dependencies empty) | b8f48d06abbd6e3967271c346854ed4a348993d0649089f4a5af91afe5dcfb67 |
| reviewed research CI run id | NEEDED from the owner (must be SUCCESS for the exact commit above) |
| request | docs/research_intelligence/LEARNING_CONTROL_DATABRICKS_REQUEST_20261221.json |

Steps still required before any run, in order:
1. Owner supplies the SUCCESS run id of the reviewed research CI for commit 7326986816790bed9a5e89da0550a3b45e728feb.
2. cpu_prepare (read-only admission) with that run id, the commit, the path and the review digest above must return READY. HOLD or DENIED must not be bypassed.
3. Owner gives fresh explicit authorization naming this exact request (pilot, 160 steps per arm, seed 0, in memory only, free CPU, no GPU, no paid compute, no checkpoint write).
4. Only then a separately authorized submit.

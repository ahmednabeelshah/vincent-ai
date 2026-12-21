# Prepare inputs for the native learning control pilot (2026-12-21)

Status: the v1 pilot was SUBMITTED ONCE under the owner authorization and HELD at LOAD (no training, nothing written). Authorization is consumed. v2 is prepared but NOT submitted and must not be (memory guard). v3 (low memory, verified on CI) is prepared and NOT submitted.

## v1 (executed)

| input | value |
|---|---|
| notebook path | notebooks/research/cpu_native_learning_control.py |
| notebook commit | 7326986816790bed9a5e89da0550a3b45e728feb |
| notebook sha256 | b6966121cf2d604e672db62b9bbaec212efb7516b85a3fa8200794deeeac3118 |
| review digest | b8f48d06abbd6e3967271c346854ed4a348993d0649089f4a5af91afe5dcfb67 |
| reviewed research CI run id (owner supplied) | 50813694173 |
| cpu_prepare | READY (accelerator CPU, paid compute false, no existing job) |
| job id, run id | 971774479764683, 847263692154907 |
| outcome | NATIVE_LEARNING_CONTROL_PILOT_HOLD_LOAD_ValueError after about 70 s, no training |

## v2 (prepared, not submitted)

| input | value |
|---|---|
| notebook path | notebooks/research/cpu_native_learning_control_v2.py |
| notebook commit | 6f612d608c1614613ff271241754eb24aaa8f937 |
| notebook sha256 | 07b25b585e3f1ba50e44d0ba3296ad87e15f90515ecb6d55e3813cba9739f717 |
| review digest | NOT yet computed (run vincent_general_review_file with dependencies empty) |
| reviewed research CI run id | NEEDED from the owner for this exact commit |
| change versus v1 | Gate error class, memory telemetry (total, available, cgroup max, min available during run), separate deadline and memory messages, start guard 7 GiB, step guard 1 GiB |

Do NOT submit v2: projected peak about 6.3 GiB at batch 4 against about 6 GiB recorded available, so the 7 GiB start guard would hold again. Superseded by v3.

## v3 low memory (prepared, verified on free GitHub CPU, NOT submitted)

| input | value |
|---|---|
| notebook path | notebooks/research/cpu_native_learning_control_v3.py |
| notebook commit | 4f27608807a995d18f8a45e039c0e91bd4a16277 |
| notebook sha256 | a895974f57de37a442ce1abcf41a5429336e13aad15a5513569b798d3ea0294f |
| review digest | NOT yet computed (run vincent_general_review_file with dependencies empty) |
| reviewed research CI run id | NEEDED from the owner for this exact commit |
| request record | docs/research_intelligence/LEARNING_CONTROL_DATABRICKS_REQUEST_V3_20261221.json (all submission flags false) |
| verification | CI run 50845674041 (low memory, random weight full size fixture) and 50845673661 (contracts), commit 74d73451, details in LEARNING_CONTROL_LOWMEM_V3_20261221.md |
| change versus v2 | exact low memory step: peak RSS 5.14 to 3.11 GiB on CI at the same recipe, gradient relative L2 error below 1e-7 versus the unmodified step, start guard 5 GiB, step guard 1 GiB |
| projection (not measured on Databricks) | peak about 3.9 GiB versus about 6 GiB available |

Order of steps for any further run: v3 is parity tested on CI (done), owner supplies the reviewed research CI run id for the exact commit, cpu_prepare must return READY (HOLD or DENIED is never bypassed), owner gives a fresh explicit authorization naming the exact v3 request, then one submission only.

# Prepare inputs for the native learning control pilot (2026-12-21)

Status: the v1 pilot was SUBMITTED ONCE under the owner authorization and HELD at LOAD (no training, nothing written). Authorization is consumed. v2 is prepared but NOT submitted and, per the memory finding in LEARNING_CONTROL_SCOPE_AND_SPEED_20261221.md, should not be submitted as is.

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

Why v2 should not be submitted as is: projected peak about 6.3 GiB at batch 4 and about 5.9 GiB at batch 2 against about 6 GiB recorded available, so the 7 GiB start guard would hold again and a run without guard risks an out of memory kill. A v3 with recompute dequant in backward and micro batch accumulation (about 2 GiB lower) is the recommended next notebook.

Order of steps for any further run: parity tested v3 on CI, owner supplies the reviewed research CI run id for the exact commit, cpu_prepare must return READY (HOLD or DENIED is never bypassed), owner gives a fresh explicit authorization naming the exact request, then one submission only.

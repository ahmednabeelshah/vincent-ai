# Actual exploratory learning pilot — verified result

2026-12-19 IST. Commit 1dbd1432307b3f2bd1eb63fa01798c5ec783bb46. CI 50426795641 (22 native/snapshot/controller + 3 CPU contract checks passed), reviewed CI 50426795649 and offline CI 50426795805 passed. CPU-only, paid_compute=false prepare/submit receipt. Databricks run 936059276166914 terminated SUCCESS, but application HOLD_ARM_1_ValueError. First arm completed **six genuine 617,426,443-parameter-topology residual optimizer updates** (1,024 trained coefficients); 83,231-byte scoped scratch checkpoint created. Fixed four-question dev loss decreased 5.315851211547852 → 5.25769579410553, but free greedy answers 0/4 → 0/4, retention 0/4 → 0/4. Retention loss 5.078586578369141 → 5.069138526916504. This is **not** demonstrated task accuracy improvement. Second arm stopped before training; exact root cause unknown. No actual checkpoint export, production promotion, independent acceptance or durable candidate. Reconciled TERMINAL.

Next distinct reviewed notebook: candidate rank 8, and rank 4 answer-only CE to target the observed failure to generate correct answers. Six identical examples/steps per arm, baseline parity against above receipt, separate fresh CPU processes per candidate and recovery to avoid same-process resource drift. No repeat of completed control. Report stages for failures. Scope remains internal development; small synthetic examples and no trading performance claim. Scratch snapshots deleted at notebook exit. No new kernel or optimization claim; all prior locked CPU and exact parity checks retained.

## Follow-up completed — verified result

Run [1069911621680495](https://github.com/ahmednabeelshah/vincent-ai/blob/74b9048a584658ab448c7f7757fe77c77cfbbd88/notebooks/research/cpu_exploratory_actual_followup.py) (exact source link), commit 74b9048a584658ab448c7f7757fe77c77cfbbd88, reviewed CI 50427373952, native CI 50427374120, offline CI 50427374024. Twelve new optimizer updates; 18 total across both actual jobs. Notebook EXPLORATORY_ACTUAL_FOLLOWUP_COMPLETE; both new arms matched the previous baseline; separated processes resolved the earlier same-process stop without asserting its underlying cause. CPU-only, paid_compute=false, quota_signal=false, provider TERMINATED/SUCCESS, reconciled. Internal scores:

| Arm | Updates | Dev CE | Correct held-out free answers | Retention CE | Correct retention answers | Eligible |
|---|---:|---:|---:|---:|---:|---|
| Immutable reference | 0 | 5.315851 | 0/4 | 5.078587 | 0/4 | no |
| Rank 4 full CE | 6 | 5.257696 | 0/4 | 5.069139 | 0/4 | no |
| Rank 8 full CE | 6 | 5.164364 | 0/4 | 5.015429 | 0/4 | no |
| Rank 4 answer-only CE | 6 | 5.262660 | 0/4 | 5.049961 | 0/4 | no |

Best internal loss reduction 2.85%; no measured accuracy gain or generalization evidence. Rank-8 adapter 2,048 trainable coefficients (not full 617M training), checkpoint 95,464 bytes. Fresh-process exact weights, optimizer moments, clocks and RNG; immutable parent unchanged. No persistent actual trained candidate, no remote bytes written, no promotion; temporary checkpoints removed at notebook exit. Synthetic task only, no actual market data/performance result. Preserve rejection evidence rather than blindly repeat. For next distinct research, prioritize answer-token learning and broader programmatically verified tasks, with matched interventions and internal retention. Continuous scheduling and durable admitted candidate storage still unverified.

# Multi-AI experiment queue (draft, public CPU screening)

## Scope and isolated integration
This branch is based on main eaa7fc1689772693c72c20e34a2d9b66b623881d, not PR #146. No production, native checkpoint, provider quota ledger, Batch 3, deployment or promotion changes. Existing workflows receive opt-in steps only: the 15-minute unified scanner's existing workflow_dispatch cycle executes one bounded batch; the 5-minute controller's existing scan reads queue status. Its permission set is unchanged. No new scheduler or runner job. Scheduled execution is **not** activated by this draft. The existing scanner dispatch must continue to occur for the batch to run. Owner review and merge approval remain mandatory for workflow changes. Do not merge or enable as part of this task.

The shared state is isolated at `research/vincent-multi-ai-batch-state-20261226` under `frontier_state/multi_ai_batch/`. It contains data only, not model weights. No new paid resources. No external AI API requests and no provider tokens; DeepSeek's existing allowance and cadence remain untouched. Live admission requires the repository variable `VINCENT_BATCH_FREE_ATTESTATION=VERIFIED_FREE_PUBLIC_CPU`, existing issue #17 open, existing evidence gate, expected main commit, public repo, standard ubuntu-24.04 GitHub-hosted runner and CPU-only environment. The owner must independently verify continued free eligibility before setting this variable. Missing or conflicting evidence holds execution; controller status is read-only.

## Contributor contract
AI contributors edit **only** the state branch inbox JSON, using a normal commit with review and conflict resolution.
```json
{"schema":1,"plans":[{"author":"claude","kernel":"gradient_accumulation","width":16,"seed_start":6000,"seed_count":1000}]}
```
Allowed author labels: chatgpt, claude, deepseek, antigravity, kimi, qwen, owner. Labels are self-reported, not identity attestation; Git history supplies contributor provenance. Allowed kernels: affine_fold, int8_projection, gradient_accumulation, reasoning_dp, continual_replay. Widths 4, 8, 16, 32. Seeds 0..999999, positive count <=100000; max 256 plans per inbox and 4096 distinct submissions per ledger. No submitted code, commands, paths, URLs, arbitrary data or secrets. A trial is one kernel version, mechanism, width and seed. Equivalent specifications are deduplicated across authors and overlapping ranges; no novelty claim for repeated seeds. The seed inbox contains **20 configuration groups, 120,000 trial instances**; these are not 120,000 distinct neural architectures. New mechanisms require reviewed code and a versioned ledger migration.

## Scientific contract
- Affine folding: actual generated linear maps; independently check integer triple-loop equivalence.
- INT8 projection: actual per-vector quantization, matched float control and independent sum oracle; acceptance is the stated absolute quantization error bound, not superiority or task accuracy.
- Gradient accumulation: actual eight-step matched tiny synthetic linear SGD; compare parameter updates and held-out MSE against independent full-batch control.
- Reasoning DP: actual randomized DAG path counting, matched recursive control and independent reverse recurrence.
- Continual replay: actual two-task synthetic training with matched 32 updates and separate held-out sets; pass only if both retention and new-task MSE are not worse than the control within numerical tolerance; retain negative results.
- No private/native model access; all results actual_model=false, promotion_allowed=false. A screen pass is not native intelligence, actual task competence, sustained training or speedup. Select promising mechanisms for a separately authorized matched native CPU/GPU experiment after PR #146 and custody/quality gates. Keep exploratory seed outcomes separated from later held-out preregistration. Raw wall timing is diagnostic, not a speedup claim.

## Persistence and quota
One CAS ledger admits non-overlapping seed intervals and reserves a lease plus UTC daily and lifetime storage quota before computation. One immutable receipt per cycle stores exact run/commit, per-trial ID, seed/config group, actual measurements, independent verdict, timing, and SHA-256 digest. A receipt recorded before interruption is reconciled without execution; expired leases without receipts are retried, retaining reserved quotas. CAS conflict stops rather than overwrites. Only completed receipts advance counts. A crash before receipt persistence can repeat unrecorded trial attempts, not count them twice.
- Min 900s between starts; max 1,500 attempted trials / 30s kernel wall budget per cycle, 144,000 reserved trials / 2,880 reserved seconds per UTC day.
- Max 1,000,000-byte receipt, 128,000,000 bytes lifetime reserved receipt capacity, no automatic pruning. This is a conservative engine-specific bound, not an account-wide storage/billing attestation. GitHub state I/O and workflow overhead are additional; standard free-runner eligibility is required. Stop when storage or quota holds; owner-reviewed archival is required rather than bypassing limits.
- Fixed algorithm bounds and opt-in workflow timeout. No new GPU, Databricks, checkpoint I/O, deployment, code promotion or paid provider.
- Tests: 10 offline regression tests; actual initial smoke executed 7,500 synthetic trials through five simulated 15-minute cycles in 2.225s local wall (6,241 PASS_SCREEN, 1,259 REJECT_SCREEN, 112,500 queued; measured before the final storage-counter-only change). This is local throughput evidence, not a GitHub runtime or daily throughput guarantee. No observed live runs. The example state branch begins empty of results, with 120,000 unclaimed seed instances queued in the inbox.

## Reproduce locally (owned CPU only)
Copy examples into a new temporary directory, then:
```sh
python -m unittest discover -s tests -p test_multi_ai_batch_queue.py -v
python -m vincent.frontier_autonomy.batch_queue cycle --local-state-dir /path/to/isolated/example
python -m vincent.frontier_autonomy.batch_queue status --local-state-dir /path/to/isolated/example
```
Inspect the immutable receipts on the data branch (after activation). The user may submit new data from multiple AIs without an API call by appending plans to inbox.json. Native training is a separate protected follow-up; this lane cannot mutate its checkpoints.

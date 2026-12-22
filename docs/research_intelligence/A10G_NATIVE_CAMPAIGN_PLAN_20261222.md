# A10G native training campaign: admission status and pre-registered plan (2026-12-22)

Status: PLAN ONLY. Nothing here submits, reserves or authorizes compute. Follows the owner directives on main (tiered compute, progressive gates, coordinated modular training, 2026-12-22): CPU qualifies, A10G runs small native adapter experiments (100 to 500 steps) and then the 73,586,059 trainable parameters, RTX PRO 6000 only for qualified mechanisms, then independent validation. Free only, exact source approval, no duplicates, separate submission authorization.

## Verified admission facts (read only calls, 2026-12-22)

* Lane C source, commit 5a6245f24d7f2ad79a941910e922d23463098660, notebook notebooks/research/cpu_native_bank_contribution_v1.py, sha256 cac7b36afa0028f6fdb3898b25a0e84afd7920e94add473f8d6989af9004c276. review_file digest 7dc34ada38bf7ae8bdf6c15a37a0c5b028c2eb0f12a7ad7ffee25a4ff6b2b955, request_id 7dc34ada38bf7ae8bdf6c15a37a0c5b0.
* cpu_prepare with the pinned Vincent reviewed research run 50990513534 for this exact commit: READY (CPU, paid_compute false, existing_job_id null, compute_submitted false). The earlier HOLD_SOURCE came from passing 50990513491, which is my own contracts workflow run on the same push, not the pinned review workflow. The admission requirement is the successful run of .github/workflows/vincent-reviewed-research.yml (it checks the single Vincent-Review trailer, notebook header, sha256 and compile, the frozen feature archive and the executor tests) for the exact notebook commit. No new commit was needed and none was made. READY only permits a later, separately authorized submit naming request_id 7dc34ada38bf7ae8bdf6c15a37a0c5b0.
* A10G: the reviewed GPU workload list holds one entry, native-context-bridge-device-v1 (commit 75b41de92529874d19dade3abed18e8ce1a7a964, 1800 s, owned by another agent): approved, but admission_record_current false and registration NATIVE_REQUEST_AUTHORIZED. provider_capacity_verified is false, approved plans are empty, and the standalone A10G lease reports BUSY_OR_UNRESOLVED (not paired). I did not touch any of it. There is no reviewed A10G source for the learning mechanisms yet.

## Campaign design (pre-registered before any A10G source exists)

Candidates carried from the stand-in study (CPU only evidence, not native evidence): C copy token weight 3, D derive token weight 3, true response rehearsal (R1, R4), lookup curriculum K. Rejected and never repeated: choice_aux, W template 0.2, scheduled sampling, K at native budget alone, full batch rehearsal, W5, answer letter weighting.

| stage | where | content | gate to pass |
|---|---|---|---|
| A0 | free CPU (READY, awaiting authorization) | read only per bank omission on the real parent, zero optimizer steps | determinism repeat identical; report complete; tells which of the 27 banks carry measurable computation |
| A1 | A10G, no training | CUDA compatibility: loss and gradient parity against the CPU low memory path on a fixed batch, peak memory, throughput per step, checkpoint read only custody | parity within pre-set tolerance; peak memory under 24 GB with margin; measured seconds per step; these fix the resource budget of A2 (no budget is assumed here) |
| A2 | A10G, small native adapter run, 100 to 500 steps | arms: control, C plus D weights, C plus D plus R1, each with its matched null (shuffled weights, response swapped rehearsal), 3 seeds, evaluation at steps 100, 200, 300, 500 on held out generated tasks | per arm content_exact and full_exact on held out programs, copy and derive whole number accuracy, template guard (not more than 0.03 below control), retention CE not above control by 0.10, generated answer accuracy |
| A3 | A10G, the 73,586,059 trainable parameters | only arms that pass A2 on generated answer accuracy, not on token accuracy | same metrics, longer horizon with pre-set checkpoints, delayed learning preserved (no stop before the pre-set step) |
| A4 | RTX PRO 6000 class (verify allocated device) | full 617,426,443 coefficients only after a reviewed reversible conversion for the 543,840,384 persistent coefficients and only for A3 qualified mechanisms | independent validation of held out reasoning, generated answer accuracy, retention and CPU serving efficiency; atomic approved promotion needs separate owner approval |

Futility rule (all A stages): stop an arm early only if, at the pre-set evaluation steps, it is below its matched null on the target metric on every seed and also fails a guard; otherwise run to the pre-set horizon. Success is judged on generated whole answer accuracy and retention, never on training loss or token accuracy. Parameters, tokenizer, data and checkpoint hashes are fixed before submission and the parent stays immutable (candidates in an isolated namespace).

## Blockers that need the owner (everything else is resolved or automatic)

1. Authorization for any submission, naming the exact request_id (lane C read only CPU job: 7dc34ada38bf7ae8bdf6c15a37a0c5b0, optional, free, does not touch lane D).
2. An A10G stage needs a reviewed GPU source and a current admission record. The only existing GPU workload has admission_record_current false and provider capacity is unverified. Which source the A10G campaign should start from (a new A1 parity notebook that I would write, review and push for owner review) is the owner's decision, and the standalone lease must be released or confirmed free by its holder.

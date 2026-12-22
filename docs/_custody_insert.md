## Candidate checkpoint custody verified on free CPU, campaign report fix, ledger ingestion (Claude, branch research/native-learning-control-20261221, 2026-12-22)

Custody on free Databricks CPU (research-cpu-v1; no paid compute, no GPU, no optimizer steps). The owner's existing CUSTODY_AUTHORIZED.json marker was reused read only and is unchanged.

* Write job: run 661450729383950 (job 203640804404, commit 0f258b46b5a6d08960a6fd2e6d9f8a9f241ff62e, review CI 51086650318), NATIVE_CUSTODY_WRITE_V1_COMPLETE. The campaign's own save_candidate wrote 294,388,948 bytes (395 tensors) to native_progressive_candidates_v1/custody_probe_v1/step_00000; read back equal; file matches its manifest; a second write was refused.
* Restore job, separate from the write job: run 9755420248546 (job 24842118188276, commit 3d9a1430b91e0e8b5487d3b34821dded721bad4f, review CI 51086698180), NATIVE_CUSTODY_RESTORE_V1_COMPLETE. The fresh parent matched the recorded parent digest; restored parameters are bit exact; logit relative difference 0; same file, parameter and marker digests as the write job.
* Both jobs loaded the full model (617,426,443 semantic coefficients, 73,586,059 registered parameters, 27 peer banks, 56 expansion blocks) and found the 16 pinned parent files unchanged.
* The probe is the parent's registered parameters multiplied by 1 + 2^-10. It is NOT a trained candidate: never evaluate or promote it as one. It was not deleted (about 294 MB).

This supersedes the "service write permission, durable persistence and cross-job restoration unverified" items for CPU research jobs. Still not verified:

* Writer identity: these were CPU research jobs. That the A10G training job has the same write access is an inference (the A10G job never executed).
* Unity Catalog grants apply per volume, so an identity that can write the candidate namespace can presumably also write the parent files in the same volume. No such write was attempted. Parent protection rests on code and the before/after inventory, not on permissions. A separate candidate volume with read only access to the parent volume would enforce it (owner decision).
* Candidates hold weights only, with no optimizer or RNG state, so training cannot resume from one.
* Retention was only shown across these two jobs, minutes apart.

cpu_prepare returned HOLD_READINESS (active=0) for the restore job right after the write job, and READY a few minutes later. It was not bypassed.

**A10G campaign reporting defect fixed (source not submitted).** The notebook put its per arm results in quality_gate.report, which the bounded run report does not keep (it keeps quality_gate.result, shown as quality_gate.metrics). A successful GPU run would have lost every per arm result. The report now sits inside result: notebook sha256 f132a7a312d2f6c031686b1cb13f57ab322ee834c204ed0d3a68dd5f5e730ed1, commit 96494f5374c2378fae2b2fe93a7d000dea579d86, review CI {REVIEW_RUN}. The review digest and request_id recorded for the denied attempt belong to the old source; a new submission needs a fresh review_file and prepare. Do not retry GPU training until capacity is verified.

**Research engine.** vincent/research_ledger/ingest.py turns a run status document into ledger records: a run that never executed is infrastructure and never a scientific result, verdicts come only from the pre registered decision, and bottleneck values come from the parent measurement. It submits nothing and touches no live infrastructure.

Offline checks: contracts run 51087853592 success on 96494f53 (stand-in only, no native quality claim).


# Vincent A numerical qualification and memory tradeoffs

## Source and evidence

The new tests extend the [earlier continuation](continuation.md). GitHub runs use random weights and public probes. All timings are observations on the listed hosts. These tests cannot measure Vincent's intelligence, learning gain or private network capacity. The native controls, optimizer settings, clocks and ordering remain the comparison reference.

| Source | CPU workflow | Review | What it tested |
|---|---|---|---|
| a585ee9e69850523d497e5741d4111f461e62570 | [49993048016](49993048016.json) | [49993048074](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49993048074) | Mixed widths, release timing, paging and 43 tests |
| a3561b0d24fbba0e5602869c09322903b31be622 | [49993361329](49993361329.json) | [49993361190](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49993361190) | 46 tests, seven updates including resume, startup |
| 1959fbfba4c685caa99eb6037c421e0fba6c2e6b | [50035963033](50035963033.json) | Standalone optimizer screen | Four steps on two synthetic tensor lists |
| 20eb98f171ab994f323d0d02903138db1b51eb3d | [50038323642](50038323642.json) | [50038323656](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50038323656) | Hybrid optimizer on full graph, 48 contracts, ten updates including restore |
| 705c7a031fe802fb13b689f2654b8b38e13182a6 | [50038728164](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50038728164) | [50038728180](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50038728180) | Pinned private entry and public rehearsal with explicit restored moment checks |
| 15676d9befac88bf0c12d0bcfd05eb16593d262e | [50039286399](50039286399.json) | [50039286408](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50039286408) | Restored review workflow identity and verified source pins |

## Ranking on the four-step mixed-width fixture

The [paired public run](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50038323642/job/154253631542) used seed 1917. Each arm had a fresh process on the same host, full-size frozen matrices and widths 96, 128, 192, 128. The timer includes the session, optimizer, initial matrix checks and updates. Import, model creation, checkpoint and the final audit are outside it. The four timed losses, norms and counts matched. A fifth step matched the audited gradient, clipping, moment, clock, weight, frozen buffer, data and RNG checks. The peak is process RSS before that final audit. Allocated moment file blocks exclude filesystem cache and checkpoints. GB and MB are decimal.

| Rank | Arm | Four steps | Relative speed | Peak GB | RSS saving | Scratch MB | Adam seconds |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Streaming with RAM AdamW | 14.425 s | 1.44× | 2.381 | 24.1% | 0 | 0.449 |
| 2 | Streaming with 128 MiB resident cap | 16.250 s | 1.27× | 1.930 | 38.5% | 442.64 | 3.014 |
| 3 | Streaming with 384 MiB resident cap | 17.378 s | 1.19× | 2.197 | 30.0% | 174.37 | 3.036 |
| 4 | Streaming with paged moments | 17.933 s | 1.15× | 1.792 | 42.9% | 576.79 | 3.198 |
| 5 | Native reentrant control | 20.708 s | 1.00× | 3.137 | 0% | 0 | 0.477 |

The control spent 12.890 s in backward and 7.149 s in forward. The fastest path spent 7.168 and 6.665 s respectively. Paging reduced memory at the cost of integrity checking and I/O. The 384 MiB cap saved the most file space among disk-backed arms. The 128 MiB arm used less RAM and less total time than the 384 MiB arm in this comparison. Keep both opt-in. The extra speed of the 128 MiB cap over paging cannot all be attributed to moment storage. Forward and backward varied independently and job-level replication is still needed.

The separate [three-step run](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49993048016) used seed 1901 and widths 96, 160, 224. It measured 9.194 s and 3.206 GB native, 6.723 s and 2.413 GB streaming, 8.843 s and 1.832 GB paged streaming. Releasing each gradient early gave 6.903 s and 2.420 GB. Reject early release as a default. The different workloads should not be pooled.

## Startup and first-pass measurements

The scale 0.18 rehearsal used a verified frozen source and checked every cloned model and tokenizer, with no shared tensor storage. Across three samples per arm, median synthetic construction and identity checking took 338 ms versus 110 ms for a verified copy. The copy requires an already resident original. The first construction and provider startup are excluded. Use copies only with enough headroom.

The same run generated 192 tokens across three fresh prompts at batch three with the original 64-token cap. Native decoding took 8.961 s and native decoding with the frozen matrix cache took 6.870 s, including logit capture and comparison preparation. All complete logit digests, generated text, token IDs, grades and RNG matched. There was no earlier output certificate. No end-to-end provider startup reduction has been established.

## Checkpoint boundary and disposition

The [private entry](https://github.com/ahmednabeelshah/vincent-ai/blob/15676d9befac88bf0c12d0bcfd05eb16593d262e/notebooks/research/cpu_r8_a_native_parity.py) is restricted to the original 395-trainable-tensor Vincent A model. It verifies source hashes, the 16-file inventory, 29 registrations with zero external admissions and the 27-bank, 56-block graph. Only the new public engineering rows and prompts are used. No sealed evaluation or new dataset is involved.

The implementation compares three native reentrant updates against three streamed updates with RAM AdamW and three streamed updates with paged Adam. It checkpoints the paged trajectory at step two, completes step three, then restores a fresh copy from a separate directory and repeats step three for exact comparison. Every update is audited. The restored moments and clocks are verified before advancing. A mismatch ends the study. The coordinator must examine the application result in addition to the provider state.

The [temporary store](../../../experiments/v9b_round8/rehearsal.py) exercises native DurableJournal serialization, verified publication, pinned restore and readback using job-local owner-only scratch. Only its newly allocated temporary directory is removed. It cannot access volume publication, release APIs or backup credentials. This test cannot certify live transfer, restart across jobs, long-term durability or Vincent B compatibility. Any permanent publication requires fresh storage admission and an independent trusted head.

Round 7 retains its original scientific gates. Keep the RAM, paged streaming and hybrid combinations experimental. The fixed-budget hybrid has no actual-weight approval in this entry. Do not reuse the engineering prompts as quality evidence or transfer these results to the 520-tensor B optimizer. No learning mechanism or checkpoint is promoted.

## Review provenance

Source 705c7a0 passed public tests but the private executor returned [HOLD_SOURCE](705c7a0-hold.json) during preparation. It never received a submit request. The workflow hash differed from the executor contract. Source 15676d9 restored the original approved workflow byte-for-byte from f5bbb26, also matching the accepted Round 7 workflow at 7fd8210. Only the executor review uses the required v4 references. The CPU test workflow retains its SHA-pinned actions and now verifies the review workflow SHA-256 against the original executor constant. No executor, policy or authorization change was made.

The [review log](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50039286408/job/154256944131) resolved checkout to 11d5960a326750d5838078e36cf38b85af677262 and setup-node to 49933ea5288caeca8642d1e84afbd3f7d6820020. The notebook SHA-256 remained 251a20e544ea89ddc8d0419ec219bbe636f017cdb3c9860888babd605b2c6214. The new commit-bound bundle digest is b3d64989b748a5280be9001f34337c82037d0650c7ac53cefd0e3dcd978b8259. The CPU gate checks all 60 source digests without executing the private notebook.

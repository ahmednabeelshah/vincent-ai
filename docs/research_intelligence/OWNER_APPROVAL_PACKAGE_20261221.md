# Consolidated owner approval package (2026-12-21)

Nothing below has been approved. Each item is a request; Claude will not act on any of them without an explicit owner reply naming it. Items are independent: approve any subset.

| # | Decision | What it enables | What it costs | Default if no answer |
|---|----------|-----------------|---------------|----------------------|
| 1 | Submit the powered native read-only diagnostic (v2) to the free Databricks CPU route research-cpu-v1 | The first statistically meaningful native code-trace measurement | DONE under the owner authorization: reviewed-research CI run 50752300610, PREPARE READY, one submission, Databricks run 429261297639680 (job 292002672761629) SUCCESS. Result: chance level (0.2539, CI95 [0.25, 0.2617]), letter D on 232 of 256 items; see NATIVE_DIAGNOSTIC_V2_RESULT_20261221.md. The authorization is consumed | Consumed; any further run needs a new authorization |
| 2 | Merge the verified repair commits (TransformersBackend fix, test dependency manifest, full regression workflow, router persistence fix, notebook 07 CPU proxy) from research/system-repair-closure-20261221 to main | Fixes a hanging stream and a rejected generate argument; CI coverage from 2 to 41 test files | No production behavior change for the Vercel API | Stay on the research branch |
| 3 | Merge the API auth throttle fix in api/index.py (production file) | Bounded failure table; correct client key behind Vercel | Production code change; Vercel deployment stays disabled in vercel.json | Stay on the research branch |
| 4 | Dataset admission decisions for the 29 registered datasets | Allows any dataset to be used for learning after review | Owner time; no automatic approvals exist | All 29 stay quarantined |
| 5 | Checkpoint custody design (three candidate branches: isolated-custody-authority, single-owner-custody-review, practical-custody-streaming) | Rollback-safe accepted checkpoints | No paid storage or production signing is requested here | Custody stays in Databricks |
| 6 | Pause public proxy automation (draft PR 30) | Stops synthetic proxy runs being mistaken for native evidence | None | Proxy keeps running |
| 7 | Qwen3-Coder-480B 100-token streaming run | Longer generation receipt | About 6.9 TB network and 5.4 hours on free runners | Not run |
| 8 | CORS allow_origins wildcard on the API | Tighter browser access | Possible client breakage | Unchanged |

Rules that stay in force: no GPU or paid compute, no main merge, no production deployment, no credential or private checkpoint in public GitHub, no resubmission of the consumed authorizations for runs 482740778556961 and 429261297639680, Qwen480 and Rupaiyya untouched.

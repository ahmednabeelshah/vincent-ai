# Consolidated owner approval package (2026-12-21)

Nothing below has been approved. Each item is a request; Claude will not act on any of them without an explicit owner reply naming it. Items are independent: approve any subset.

| # | Decision | What it enables | What it costs | Default if no answer |
|---|----------|-----------------|---------------|----------------------|
| 1 | Submit the powered native read-only diagnostic (v2) to the free Databricks CPU route research-cpu-v1 | The first statistically meaningful native code-trace measurement | Free CPU, about 10 to 20 minutes, 0 optimizer steps, 0 remote writes. Ready except one step: source review is done (commit cbd781c3f35d2fdbd0e11200f716587af30e0fa7 on research/native-powered-diagnostic-20261221, notebook sha256 310eb4a9c5e567af6ba915921d6688e5968b2bd2fb2f50d028b44807c62f7ace, review digest 30db0168b8208ad477e507e6f5ec27b0ec7a18314a278acb18c1f0b8d45655a9). PREPARE still needs the run id of the Vincent reviewed research CI for that commit, which this session could not read from the Actions API | Not run |
| 2 | Merge the verified repair commits (TransformersBackend fix, test dependency manifest, full regression workflow) from research/system-repair-closure-20261221 to main | Fixes a hanging stream and a rejected generate argument; CI coverage from 2 to 41 test files | No production behavior change for the Vercel API | Stay on the research branch |
| 3 | Merge the API auth throttle fix in api/index.py (production file) | Bounded failure table; correct client key behind Vercel | Production code change; Vercel deployment stays disabled in vercel.json | Stay on the research branch |
| 4 | Dataset admission decisions for the 29 registered datasets | Allows any dataset to be used for learning after review | Owner time; no automatic approvals exist | All 29 stay quarantined |
| 5 | Checkpoint custody design (three candidate branches: isolated-custody-authority, single-owner-custody-review, practical-custody-streaming) | Rollback-safe accepted checkpoints | No paid storage or production signing is requested here | Custody stays in Databricks |
| 6 | Pause public proxy automation (draft PR 30) | Stops synthetic proxy runs being mistaken for native evidence | None | Proxy keeps running |
| 7 | Qwen3-Coder-480B 100-token streaming run | Longer generation receipt | About 6.9 TB network and 5.4 hours on free runners | Not run |
| 8 | CORS allow_origins wildcard on the API | Tighter browser access | Possible client breakage | Unchanged |

Rules that stay in force: no GPU or paid compute, no main merge, no production deployment, no credential or private checkpoint in public GitHub, no resubmission of the consumed authorization for run 482740778556961, Qwen480 and Rupaiyya untouched.

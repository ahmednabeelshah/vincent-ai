# Vincent system repair and closure: issue register (2026-12-21)

Branch: research/system-repair-closure-20261221 (from research/native-intelligence-loop-20261221 at e6d1c032).
Rules: no CI claim without a run id; no native-intelligence claim without actual-model evidence; no main merge, deploy or production change without owner authorization. Qwen480 research is isolated and unchanged.

Status values: OPEN, MITIGATED (workaround in place, root cause remains), FIXED (change pushed, verified by cited run), BLOCKED (needs owner action), WONTFIX (reason given).

| ID | Sev | Area | Finding | Root cause | Status | Evidence |
|----|-----|------|---------|-----------|--------|----------|
| VR-001 | High | Config | Root requirements.txt lists only fastapi, but code and tests import uvicorn, peft, torch, transformers, scipy, sympy, pyarrow and more | Dependency manifest never updated as modules grew; production Vercel build reads requirements.txt so it was left alone | MITIGATED | requirements-test-cpu.txt added (commit 0db7935f); first run 50740543668 showed the uvicorn collection error that motivated it |
| VR-002 | High | Test coverage | Only 2 of 39 test files ran in any workflow on the loop branch | CI workflows were scoped to single features | MITIGATED | .github/workflows/vincent-full-regression.yml (per-file, timeouts); results pending, see receipts on issue 19 |
| VR-003 | Med | Test infra | A single hanging test can swallow the whole receipt (second run after 0db7935f never posted) | One monolithic pytest call with no per-test timeout and no always-post step | FIXED pending run | commit 0f4a672f adds per-file runs, pytest-timeout 240 s, always-post receipt |
| VR-004 | Med | Placeholder | scripts/make_notebooks.py line 129 raises NotImplementedError in the non-dry path of notebook 07_hpo | Unfinished wiring of jobs.run_sft | OPEN | static audit; not reachable from the dry path |
| VR-005 | Med | API security | api/index.py failure throttle dict _FAILS is keyed by request.client.host and only pruned on success | Unbounded growth; behind a proxy client.host may be the proxy address so throttling is ineffective or locks out everyone | OPEN (production file, candidate fix only on this branch, needs owner authorization for main) | static audit of api/index.py (230 lines) |
| VR-006 | Low | API security | CORS allow_origins is * | Convenience default | OPEN (owner decision) | static audit |
| VR-007 | High | Measurement | Native read-only diagnostic (runs 482740778556961 and 871260472395302) reports coding 0/3 and correction 0/3, but the design cannot support those claims | 4-option multiple choice not code generation; n=3; 6 new token cap; exact one-letter format check marks any verbose answer invalid; raw text redacted so first-token type unknown; retry only appends a fixed string so it is not a correction test | OPEN | receipts read; redesign tracked under task C4 |
| VR-008 | Med | Evidence | Public proxy evolution (run 239, 2,092 synthetic trials) is not native evidence | Synthetic proxy | OPEN (draft PR 30 would pause it, unmerged) | HANDOFF section on proxy |
| VR-009 | Med | Persistence | Router save/load does not retain Adam moments | State dict omits optimizer state | OPEN | static audit of router save/load |
| VR-010 | Med | CI | Public proxy run 50724971167 Store.save HTTP 500 never reconciled | Unknown | OPEN | HANDOFF next permitted action |
| VR-011 | Low | Hygiene | About 189 unused imports; star-import noise in tests/test_ws_agents.py | Accumulated drift | OPEN | pyflakes, no undefined names found |
| VR-012 | High | Governance | 29 datasets registered but admission decisions are owner-gated | Policy | BLOCKED (owner) | branch research/dataset-admission-hardening-20261220 |
| VR-013 | High | Custody | Checkpoint custody (CAS registry, leases, rollback) spread over three branches; no production signing or paid storage authorized | Policy | BLOCKED (owner) | isolated-custody-authority, single-owner-custody-review, practical-custody-streaming |
| VR-014 | High | Execution | Any new Databricks submission needs exact fresh owner authorization; run 482740778556961 authorization is consumed and must never be resubmitted | Policy | BLOCKED (owner) | capabilities: standing_policy_configured=false |

## Verified clean (static, no run claimed)
- python -m compileall over vincent, scripts, tests, experiments, api: no syntax errors.
- pyflakes: no undefined names.
- All YAML and JSON configs parse.
- Risky call scan: exec only inside sandboxed harnesses; shell=True only in scripts/make_notebooks.py (notebook text).

## Update log
- 2026-12-21: register created with VR-001 to VR-014. Next: triage per-file regression receipt and add one row per failing test file.

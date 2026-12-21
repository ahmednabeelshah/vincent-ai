# Vincent system repair and closure: issue register (2026-12-21)

Branch: research/system-repair-closure-20261221 (from research/native-intelligence-loop-20261221 at e6d1c032).
Rules: no CI claim without a run id; no native-intelligence claim without actual-model evidence; no main merge, deploy or production change without owner authorization. Qwen480 research is isolated and unchanged. Receipts are github-actions comments on issue 19. Governing policy: the CPU-first directive on main (2d4f4a6e).

Status values: OPEN, MITIGATED (workaround in place, root cause remains), FIXED (change pushed and verified by the cited run), PARTIAL, BLOCKED (needs owner action), RECONCILED (state verified read-only), DEFERRED (not changed, reason given).

| ID | Sev | Area | Finding | Root cause | Status | Evidence |
|----|-----|------|---------|-----------|--------|----------|
| VR-001 | High | Config | Root requirements.txt lists only fastapi, but code and tests import uvicorn, peft, torch, transformers, scipy, sympy and more | Manifest never updated as modules grew; the Vercel build reads requirements.txt so it was left unchanged | MITIGATED | requirements-test-cpu.txt (0db7935f); run 50740543668 exposed the uvicorn collection error; run 50744543521 resolves every import |
| VR-002 | High | Test coverage | Only 2 of 39 test files ran in any workflow on the loop branch | CI scoped to single features | FIXED on branch | vincent-full-regression.yml; run 50748721024 runs 41 of 41 test files, all pass |
| VR-003 | Med | Test infra | One hanging test swallowed the whole receipt | Monolithic pytest call, no per-test timeout | FIXED | commit 0f4a672f; run 50744543521 posted a full per-file receipt |
| VR-004 | Med | Placeholder | scripts/make_notebooks.py raised NotImplementedError in the non-dry path of notebook 07_hpo | jobs.run_sft never wired | FIXED | CPU TinyLM proxy objective (commits 0bc82cd7, 92fb4f8d, 59d81ddb); 2 regression tests; runs 50756445423 and 50756537027 all pass |
| VR-005 | Med | API security | Auth failure throttle table was unbounded and keyed on request.client.host, which behind a proxy is the proxy | Naive in-memory dict | FIXED on branch; main merge needs owner approval | commit 10a00d87; tests test_vr005_*; run 50748444829 all pass |
| VR-006 | Low | API security | CORS allow_origins is * | Convenience default | OPEN (owner decision) | static audit |
| VR-007 | High | Measurement | Native diagnostic v1 (runs 482740778556961, 871260472395302) could not support its 1/3, 0/3, 0/3 numbers | n=3; 6-token cap; exact one-letter format; redacted outputs; retry not a correction test; letter bias indistinguishable from failure | FIXED (measurement); finding = chance level | v2 ran once under exact owner authorization: Databricks run 429261297639680 (job 292002672761629), SUCCESS; forced choice 0.2539, CI95 [0.25, 0.2617], no evidence above chance, letter D on 232 of 256 items; see NATIVE_DIAGNOSTIC_V2_RESULT_20261221.md |
| VR-008 | Med | Evidence | Public proxy evolution (synthetic trials) is not native evidence | Synthetic proxy | OPEN (draft PR 30 would pause it) | HANDOFF proxy section; the proxy was still advancing when read (run 256, 2,272 trials) |
| VR-009 | Med | Persistence | NeuralRouter save/load did not retain Adam moments or step count, so online update() after a reload restarted Adam at t=0 | State omitted from the npz | FIXED | commit ab4ff099; tests test_vr009_*; the dim test fails on old code and passes on the fix; run 50756779309 all test files pass (8 repair tests) |
| VR-018 | Med | Persistence | NeuralRouter.load rebuilt the default 512-dim embedder, so a router saved with another dim (the routing adapter uses 1024) loaded with mismatched shapes | dim not saved | FIXED | same commit; legacy files without dim or optimizer state still load (test_vr009_router_loads_legacy_files_without_optimizer_state) |
| VR-010 | Med | CI | Public proxy run 50724971167 Store.save HTTP 500 never reconciled | GitHub contents API 5xx after the retry budget | RECONCILED (read only) | state branch research/vincent-public-evolution-state read anonymously on 2026-12-21 08:11 UTC: tip a21bb1df is run 256, 2,272 trials, finished true, failures 0, so later runs saved normally; Store.save already verifies an ambiguous 5xx write before retrying (scripts/vincent_evolution_runner.py); the unreceipted work of run 50724971167 stays unrepeated |
| VR-011 | Low | Hygiene | About 190 pyflakes unused-import lines (many are intentional re-exports in __init__.py); star-import noise in tests/test_ws_agents.py | Drift | DEFERRED | no behavioral effect; fixing needs whole-file rewrites of about 40 production modules through a replace-only publish tool, with real regression risk for no runtime gain. Recommend a local ruff F401 autofix reviewed by the owner |
| VR-012 | High | Governance | 29 datasets registered; admission decisions are owner-gated | Policy | BLOCKED (owner) | OWNER_APPROVAL_PACKAGE item 4 |
| VR-013 | High | Custody | Checkpoint custody design spread over three branches; no paid storage or production signing authorized | Policy | BLOCKED (owner) | OWNER_APPROVAL_PACKAGE item 5 |
| VR-014 | High | Execution | Every new Databricks submission needs exact fresh owner authorization; the authorizations for run 482740778556961 and for run 429261297639680 are consumed | Policy | BLOCKED (owner) for any further run | capabilities: standing_policy_configured=false |
| VR-015 | High | Serving | TransformersBackend passed token_type_ids to generate(); the model rejects it (ValueError) for tokenizers with BERT-style default input names | Tokenizer output forwarded unfiltered | FIXED | run 50744543521 showed 2 failures; fix b16f12f8; run 50747113050 all 40 files pass |
| VR-016 | High | Serving | A failure inside the generation thread left the TextIteratorStreamer waiting forever (stream hung, test_serve took 252 s and timed out) | Worker exception swallowed, streamer never ended | FIXED | same commit; test_vr016_*; test_serve now 9 s |
| VR-017 | Info | Environment | Locally as root, sandbox tests fail (secure sandbox drops uid and cannot exec a venv under a root-owned path) | Local environment only | NOT A REPO DEFECT | same files pass in CI runs 50744543521 and later |
| VR-019 | Med | Test coverage | scripts/test_vercel_release_guard.py (8 tests guarding the Vercel release) was run by no workflow; tests/stress (9 tests) is skipped by design | Workflow globbed tests/ only | FIXED (guard); stress test DEFERRED | per-file loop now includes scripts/test_*.py; run 50758030741 (sha 7460cb8d) all 40 test files and the 8 release guard tests pass. The stress suite needs VINCENT_STRESS=1 and heavy compute, so it stays excluded |

## Verified clean (static, no run claimed)
- compileall over vincent, scripts, tests, experiments, api: no syntax errors (also CI "compile rc 0").
- pyflakes: no undefined names. All YAML and JSON configs parse.
- Risky call scan: exec only inside sandboxed harnesses; shell=True only in scripts/make_notebooks.py (notebook text).

## External state (read only, nothing changed)
- Vercel team list shows no project named for Vincent in the first 20 projects; vercel.json keeps git.deploymentEnabled=false in the repo.
- Supabase has two inactive projects (tfs-noida, tfs-academy-app) unrelated to Vincent. Cloudflare authenticates; no Vincent resource was queried or modified.
- Databricks capabilities: execution_enabled true, paid_compute false, shared lease idle (before the single authorized submission, which is now terminal).

## Update log
- 2026-12-21: CI run 50758030741: 40 test files plus scripts/test_vercel_release_guard.py all pass at sha 7460cb8d (VR-019).
- 2026-12-21: reviewed-research CI run 50752300610 (owner supplied, SUCCESS) -> PREPARE READY -> one authorized submission -> run 429261297639680 SUCCESS (chance-level result recorded under VR-007). CI 50756445423 and 50756537027: all test files pass with the VR-004 fix; CI 50756779309 (sha ab4ff099): all pass with the router fix (VR-009, VR-018).
- 2026-12-21: driver tests run 50750583618 (41 of 41 files pass, 16 diagnostic tests).
- 2026-12-21: VR-001 to VR-014 recorded. Per-file regression found VR-015, VR-016 (one defect pair, 2 failing tests); fixed; all 41 test files green in run 50748721024.

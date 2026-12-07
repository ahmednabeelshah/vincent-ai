# HANDOFF_LATEST (authoritative, supersedes stale HANDOFF.md)

Branch: `claude/admiring-hypatia-iloc4j` on ahmednabeelshah/vincent-ai. Nothing merged to main. No frontend edits, no AWS, no paid API, no GPU. PRs are blocked (403), so none exist.
HANDOFF.md predates ws_bench, ws_arch and ws_routing and was NOT updated in this final push (not re-read, to save budget). Treat this file as newer.

## Completed and pushed
- memory (vincent/memory: text, records, retrieval, plus test). Remainder not done, see pending.
- ws_merge, ws_algolab, ws_improve: code and tests pushed in earlier windows.
- ws_mathaudit: code and tests only. Doc, experiment, results MISSING.
- ws_bench: PARTIAL (core, tests, doc).
- ws_arch: COMPLETE. vincent/research/arch/{layers,models}.py, tests/test_ws_arch.py (35 tests, passed), experiments/ws_arch.py, docs/results/ws_arch.json, docs/research/ws_arch.md. 3 seeds, mean +- std (accuracy): tinylm_ref 0.257+-0.060, dense 0.528+-0.195, moe 0.595+-0.172, hybrid 0.473+-0.100, mod 0.635+-0.057, looped_act 0.457+-0.125, latent_coconut 0.485+-0.054, latent_pause 0.628+-0.167 (p 0.049), albert_shared 0.270+-0.191 (p 0.044). No architecture shown to beat dense; the p values would not survive Bonferroni.
- ws_routing: PARTIAL. vincent/routing/{__init__,dataset,metrics,routers}.py, tests/test_ws_routing.py (31 passed, 1 skipped = RegexRouter), experiments/ws_routing.py, docs/results/ws_routing.json, docs/research/ws_routing.md, data/routing/routing_eval_v1/part_0..3.jsonl plus MANIFEST.json.
  Results (test n=119, train 226, dev 60): logreg 0.866 (CI 0.807-0.920), kNN 0.748, hash-MLP 0.768+-0.005, byte transformer 0.683+-0.059, ensemble 0.840 (not significantly different from logreg), majority 0.168. Calibration: logreg ECE 0.351 to 0.086; kNN ECE worse (0.112 to 0.168). Cascade tau=0.7 gave 0.882 but tau was chosen on test, so within noise.

## UNVERIFIED
- part_3.jsonl blob SHA on the branch: expected ebaf46092a59633afcd1e9fb7a9943a1c5f9716a. Check by listing data/routing/routing_eval_v1 with fields name,sha.
- tests that load the shipped dataset (dataset.load hash check) have NOT been run against the pushed data.
- regex baseline (orchestrator.classify_intent) never evaluated: orchestrator.py (root, about 52 KB) was not fetched; results JSON records it as skipped (ModuleNotFoundError). Re-run experiments/ws_routing.py after fetching it, then re-push results JSON and doc.
- Full regression suite never run on a complete tree. Results DB importer (vincent/improve/resultsdb.py) not run over docs/results/*.json.

## Pending workstreams
- Backups exist (claude/wip-* branches): ws_knowledge (wip-a7e8760c9f8f34), ws_infer (a9a58fa493f47c547), ws_data (a47345007f4ae4d8a), ws_collab (only __init__).
- ws_memory remainder: store, consolidation, conflict resolution, security WriteGuard, experiment, results, doc.
- ws_mathaudit: doc, experiment, results.
- No backup, build from scratch: ws_reasoning, ws_autoarch, ws_gpu, ws_agents, ws_review. ws_security backup returned 404.
- Final: architecture comparison report and roadmap.

## Resume rules
- GitHub MCP only. push_files takes inline content and JSON-decodes \\uXXXX escapes; never write em dashes anywhere (grep -c before pushing). get_file_contents on files doubles tokens; verify with directory listing fields name,sha vs git hash-object.
- Protocol: at least 3 seeds, mean +- sample std, paired tests, floor-effect check, report negatives honestly. Docs in docs/research/<ws>.md, results in docs/results/<ws>.json.
- Commit trailers: Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com> and Claude-Session line.

# HANDOFF: Vincent AI parallel R&D (resume guide for any agent, e.g. Codex)

_Last updated: 2026-12-07 (recovery session: ws_mathaudit integrated via GitHub connector). Never merge into `main`. No paid APIs, GPU, AWS, large downloads, or frontend (`web/`, `chrome-extension/`, `api/index.py`, `orchestrator.py`, `memory_store.py`) changes without explicit human authorization._

## 1. Where things are
- **Integration branch:** `claude/admiring-hypatia-iloc4j`: all completed, tested work lands here (merged from workstream branches).
- **Workstream backup branches:** `claude/wip-<agentid>` on GitHub (snapshots of each worktree; may be partial, see status table).
- **Local worktrees (ephemeral container):** `.claude/worktrees/agent-<agentid>` on branch `worktree-agent-<agentid>`.
- **Rules every workstream follows:** `docs/AGENT_BRIEF.md` (env `/opt/vvenv/bin/python`, CPU etiquette, file ownership, deliverables, honesty rules).

## 2. Completed work (on the integration branch)
Phases 1-8 of the original mission: audit (`docs/00_AUDIT_AND_PLAN.md`), API auth fixes, verifiers, eval lab, data factory, intelligence engine (routing, adaptive self-consistency, calibration, memory), training framework (SFT/LoRA/QLoRA/KD/DML/DPO/GRPO/RLVR/rejection sampling/merging/curriculum/HPO/resumable trainer/estimator/HF path), OpenAI-compatible serving, license gate, Databricks notebooks 00-09, CPU experiments E1-E13. Measured results: `docs/RESULTS.md`; math: `docs/CONCEPTS.md`; GPU plan: `docs/PLAN_7DAY_VINCENT1.md`, `docs/GPU_ESTIMATES.md`. Test suite: 170 passing before the parallel phase (`/opt/vvenv/bin/python -m pytest tests -q`).

## 3. Parallel workstreams (status)
Status values: `active` (agent running), `pending` (not resumed yet; partial WIP may exist), `merged` (integrated + tests pass).

| WS | Topic | Owned paths | Agent id | Backup branch | Status |
|---|---|---|---|---|---|
| ws_arch | Neural architecture prototypes | `vincent/research/arch/` | a936a05b636ffbcc9 | claude/wip-a936a05b636ffbcc9 | pending (partial) |
| ws_collab | Collaborative learning | `vincent/research/collab/` | a1a84342e868a964b | claude/wip-a1a84342e868a964b | pending (only `__init__`) |
| ws_reasoning | ToT/GoT/MCTS/PRM | `vincent/reasoning/` | aaa9e2db4cf31b008 | none | pending (nothing yet) |
| ws_algolab | IPO/ORPO/KTO/PPO/continual/active/... | `vincent/training/algolab/` | a50202e28e093b7e7 | claude/wip-a50202e28e093b7e7 | active |
| ws_improve | Compounding loop + results DB | `vincent/improve/` | a3a21d90b9c1c8fef | claude/wip-a3a21d90b9c1c8fef | active (next to verify and integrate) |
| ws_merge | Fisher/RegMean/merge search | `vincent/training/merge_lab/` | afd3e1f519d56ae17 | claude/wip-afd3e1f519d56ae17 | pending (partial) |
| ws_autoarch | NAS/BO/PBT/Pareto | `vincent/research/autoarch/` | a656c5dd055e4e119 | none | pending (nothing yet) |
| ws_data | Scaled data factory + generators | `vincent/datafactory/scale/`, `generators/` | a47345007f4ae4d8a | claude/wip-a47345007f4ae4d8a | active (batch 2) |
| ws_bench | Benchmark adapters (fixtures only) | `vincent/benchmarks/` | a89e1832622450386 | claude/wip-a89e1832622450386 | active (batch 2) |
| ws_memory | Memory systems | `vincent/memory/` | a2b4a74811bd44aad | claude/wip-a2b4a74811bd44aad | active (batch 2) |
| ws_routing | Routing + held-out dataset | `vincent/routing/`, `data/routing/` | a161cef14bfee50d0 | claude/wip-a161cef14bfee50d0 | active |
| ws_gpu | GPU estimates/configs | `vincent/training/gpu/`, `configs/gpu/` | a0bff975901f68193 | none | pending (nothing yet) |
| ws_infer | Inference infra | `vincent/serve/infra/`, `configs/serve/` | a9a58fa493f47c547 | claude/wip-a9a58fa493f47c547 | active |
| ws_knowledge | Symbolic/scientific reasoning | `vincent/knowledge/` | a7375e8760c9f8f34 | claude/wip-a7375e8760c9f8f34 | active (batch 2) |
| ws_agents | Agent runtime + sim env | `vincent/agents/` | ae00bd2a40832a800 | none | pending (nothing yet) |
| ws_security | Security + stress tests | `vincent/security/`, `tests/stress/` | a3a6b520387a5e4d8 | claude/wip-a3a6b520387a5e4d8 (branch not found 404 on 2026-12-07) | pending (backup missing) |
| ws_mathaudit | Math correctness audit (may fix existing algos) | existing modules + `tests/test_ws_mathaudit.py` | acb9698be88762b55 | claude/wip-acb9698be88762b55 | **merged** (code + tests; see 3a) |
| ws_review | Research review + license verification | `docs/research/ws_review*.md`, `licenses.yaml` notes | a70c026718bd9605b | none | pending (nothing yet) |

Full assignment text for each workstream is in the coordinator transcript; the essential spec is: implement in owned dir, tests in `tests/test_<ws>.py`, experiment `experiments/<ws>.py` -> `docs/results/<ws>.json`, doc `docs/research/<ws>.md` (math, results with >=3 seeds mean+-std, limitations, GPU migration).

### 3a. ws_mathaudit integration notes (2026-12-07)
Integrated from `claude/wip-acb9698be88762b55@722b447` onto the integration branch (commits 92f5479, 2d86e24, a39ffdc, 45df53b, 8fcd902, cdacf94). Files: `vincent/training/{hpo,trainer,algos,estimator,lora,tinylm}.py`, `vincent/datafactory/dedupe.py`, `vincent/engine/reasoning.py`, `tests/test_ws_mathaudit.py`. Note the first commit message (92f5479) says everything was integrated but it carried only `hpo.py`; the remaining files arrived in the later commits.
Fixes: GradScaler overflow path (`scaler.update()` on a non-finite grad norm), early-stop best-weight restore without `ckpt_dir` (`_best_mem`), HPO NaN trial never promoted, `generate` max_len overflow guard, `upcast` never downcasts fp64, LoRA estimator optimizer double count, MinHash 2^64 multiply-add-shift with xor-shift, Calibrator doc corrections, GRPO token-level normalisation documented, `fuse_adapters` scale caveat documented.
Known gaps: `docs/research/ws_mathaudit.md` and `experiments/ws_mathaudit.py` / `docs/results/ws_mathaudit.json` were NOT on the backup branch (code comments reference the doc). Still to write. Documented-not-fixed finding: MoE aux loss is averaged over padded positions, so the total MoE loss depends on padding (CE does not).

## 4. How to resume a workstream (without the original agent)
```bash
git fetch origin claude/wip-<agentid> claude/admiring-hypatia-iloc4j
git checkout -b ws-resume origin/claude/wip-<agentid>      # or origin/claude/admiring-hypatia-iloc4j if no backup
# read docs/AGENT_BRIEF.md + the WS row above; finish code/tests/experiment/doc
/opt/vvenv/bin/python -m pytest tests/test_<ws>.py -q
```
## 5. How to integrate
```bash
git checkout claude/admiring-hypatia-iloc4j
git merge --no-ff ws-resume            # owned paths are disjoint; conflicts should be rare
/opt/vvenv/bin/python -m pytest tests -q -x
git push origin claude/admiring-hypatia-iloc4j
```
Then update the status table above and `docs/RESULTS.md`.

No-clone variant (used in the 2026-12-07 recovery session, GitHub connector only): fetch files from the backup branch, run the workstream tests in a scratch venv with only the needed modules plus stubs, then `push_files` the verified files to the integration branch. The connector's token cannot open pull requests (403), so integration is by direct push to the integration branch only, never `main`.

## 6. Remaining coordinator tasks (after all workstreams merge)
1. Run `vincent/improve/resultsdb.py` importer over `docs/results/*.json` -> experiment results DB.
2. Architecture comparison report, consolidated docs, prioritized roadmap based on measured results.
3. Final full regression run; record counts here.
4. Write the missing ws_mathaudit deliverables (research doc, experiment, results JSON).

## 7. Test log
| Date | Branch@commit | Result |
|---|---|---|
| 2026-12-07 | claude/admiring-hypatia-iloc4j@e811974 | 170 passed |
| 2026-12-07 | scratch reconstruction of cdacf94 sources (torch 2.15 CPU, scipy, sympy) | `tests/test_ws_mathaudit.py`: 32 passed, 1 warning (float() on a requires_grad tensor in `dml_loss`). Only the audited modules were present; `vincent.verifiers` and `vincent.evalab.tasks` were stubbed. Full suite NOT yet run on the integration branch. |

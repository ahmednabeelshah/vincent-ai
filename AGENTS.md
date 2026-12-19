# Vincent AI Operating Rules — Isolated Branch `research/gemini-recursive-adaptive-intelligence`

Base lineage: branched from `research/vincent-unified-autonomous-lab` (`ee2067b9687fd3fc034e4854cb8910a8ad02e650`); canonical `main` (`09b4dd1f`) and Claude's integration branch `research/vincent-unified-intelligence-20261219` (`a362cca0`) remain untouched. Refer to commit `ee2067b9:AGENTS.md` and `main:AGENTS.md` for full historical directives.

## Permanent Invariants Preserved
- Free CPU only (`CUDA_VISIBLE_DEVICES=""`, no GPU, no paid compute, no external LLM APIs during operation).
- Production deployment locked (`vercel.json` `git.deploymentEnabled === false`); no changes to `main`.
- Original 617,426,443-parameter / 27-bank / 56-block checkpoints and 29 registered datasets remain strictly immutable.
- No new autonomous cron schedulers; use existing GitHub Actions push/manual workflows and existing Databricks `research-cpu-v1` review/prepare/submit flow.
- Do not repeat previously completed experiments (including Claude's falsified naive `looped_depth_2` or completed actual 617M runs `428409781880058`, `697849198775270`, `468794554374217`, `936059276166914`, `1069911621680495`).

## Recursive Reasoning & Adaptive Compute Branch Rules
- Feature switch `RecursiveAdaptiveConfig.enabled=False` MUST preserve exact bitwise baseline identity (`max_abs_logit_diff == 0.0`).
- Enabled initialization MUST preserve step-0 logits (`<= 1e-6`, exact `0.0` with antithetic zero-init) while keeping step-0 inner gradients active.
- Additional reasoning iterations alone NEVER qualify as an intelligence improvement; every candidate must be judged against a wall-clock compute-matched 1-pass control (`baseline_compute_matched`) with paired-seed & question-clustered uncertainty and retention checks.
- Synthetic benchmark results NEVER substitute for actual 617M Databricks CPU evidence.

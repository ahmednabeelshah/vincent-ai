# Jarvis Research Record

This directory is the canonical, living research record for the Jarvis project. It separates the founding vision from current evidence, architecture decisions, experiments, and future hypotheses.

## Documents

1. [Founding vision and progress ledger](FOUNDING_VISION_AND_PROGRESS_LEDGER.md) — preserves the original Jarvis ambition and tracks what is implemented, what is experimentally supported, what remains unproven, and how future work should be judged.
2. [Dense vs MoE architecture review](DENSE_VS_MOE_ARCHITECTURE_REVIEW_2026-12-30.md) — consolidated record of Claude's nine-page review, its comparison, caveats, recommendations and decision gates.
3. [Next tasks and acceptance gates](NEXT_TASKS_AND_ACCEPTANCE_GATES.md) — the ordered experimental plan, with the current inference baseline kept separate from training and architecture research.

## Decision status (30 December 2026)

- **Working foundation:** retain Qwen3.8-27B Dense as the current baseline.
- **Candidate:** evaluate Qwen4-35B-A3B MoE in one controlled, equal-task comparison before choosing any long-term foundation.
- **Architecture principle:** keep Jarvis's engine, tools, permissions, memory/DRMB, verification and model interface outside the replaceable foundation model.
- **Training principle:** freeze the foundation initially; test separately versioned adapters and promote only when independent held-out evaluation shows a real gain.
- **Inference principle:** Muse's GPU inference optimisation and the planned CPU/GPU hybrid inference host are separate from model training decisions.
- **No implementation or training is authorised by these documents.** They record research direction and proposed experiments, not completed work.

## Evidence labels

- **Reported:** stated in an existing report or chat, not independently reproduced here.
- **Measured:** accompanied by an actual run/log and defined measurement conditions.
- **Validated:** independently reproduced with a suitable control and acceptance test.
- **Hypothesis:** plausible research direction without proof.
- **Decision:** current owner-approved direction; may change after evidence.

Never promote a reported result to validated without its raw logs, configuration, denominator and reproducible test.
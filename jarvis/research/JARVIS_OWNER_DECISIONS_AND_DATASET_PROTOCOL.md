# Jarvis — Owner Decisions and Dataset Protocol (28 December 2026)
Companion to [Master Research and Philosophy](JARVIS_MASTER_RESEARCH_AND_PHILOSOPHY.md) and [Proposal 001](JARVIS_PROPOSAL_001_DRMB.md). Owner: Ahmed Nabeel Shah. Source: Jarvis conversation export (10,075 lines), latest decisions supersede earlier suggestions where inconsistent. Documentation only; no execution authorization.

## Foundational decisions to preserve explicitly
- Open-ended curiosity: Jarvis may develop its own interests and research priorities, not merely follow predefined goals. Inform the owner of proposed changes; owner may explicitly authorize automatic changes with permanent prohibitions. Never self-escalate permissions or override security boundaries.
- Intellectual independence: evidence-based disagreement with owner, practical personal-life insights, revise opinions on better evidence. Memory size does not establish correctness.
- Adaptive Ethical Reasoning (AER): learn nuanced judgment from experience, consequences and feedback; evaluate methods as well as outcomes, taking owner preferences into account within legal and safety boundaries.
- Predictive awareness and proactive opportunity intelligence: anticipate risks, assess uncertainty and consequences, identify opportunities in career, research, education and personal life; authorized proactive notifications only.
- Counterfactual reasoning, emotional/context sensitivity and companion-like interaction are already agreed foundational goals, not unresolved philosophical questions. Simulated outcomes are not real observations.
- Natural friend-like banter, including informal language, playful insults, sarcasm and genuine frustration where welcome. Distinguish stale instructions from current tasks; admit errors naturally and learn from correction. Owner approves personality. Reliable execution remains mandatory.
- Neural self-reorganization and dynamic neural specialization: independently research architectural redesign and new modules when current capacity is limiting; test isolated candidates, preserve existing intelligence, memories and identity through measured retention and continuity checks. No assumption that arbitrary changes or modular additions work; no uncontrolled promotion.
- First priority is practical Jarvis behavior, not frontier-level intelligence. Qwen 27B on A10G interactive notebook is the current choice. DeepSeek 1214 local feasibility reported BLOCKED by Muse; teacher API only within permitted free quota. No successful full-model benchmark established.

## Finalized handcrafted dataset responsibilities
| Domain | Generator | Independent verifier |
|---|---|---|
| Advanced mathematics | DeepSeek 1214 | ChatGPT, symbolic/numerical checks where applicable |
| Scientific reasoning | Gemini Pro | ChatGPT, scientific evidence and calculations |
| Complex coding | Claude Code (not ordinary Claude chat) | ChatGPT and executable tests |
| Technical architecture | ChatGPT | Gemini |
| Human behavior and conversation | Muse | ChatGPT and owner |
| Agentic execution | Muse | ChatGPT and actual execution tests |

Owner finalized these assignments; comparative teacher evaluation may follow generation. Do not infer accuracy from provider reputation. Target 500 individually reasoned examples per domain (3,000 target across six domains), not an already approved dataset or immediate training size. One generation workflow per domain with checkpointed output batches of 50–100 as needed. Every problem and solution must be individually authored by the assigned AI, challenging, diverse and checkable; no random programmatic question generation, template permutations or answer-only shortcuts. Scripts may format, deduplicate, validate and execute tests, not generate intellectual content. Use transparent permitted purposes and provider terms, not safeguard evasion. Preserve source, family ID, solution, evidence, independent verification status and split. Reject false or unverified claims; distinguish real tool receipts from simulations.

## Existing Gemini handcrafted inventory
Current uploaded ZIP inventory was counted directly by nonblank JSONL lines on 28 December:
| Batch | Rows |
|---|---:|
| 01 | 500 |
| 02 | 200 |
| 03–10 | 4,000 |
| Total | 4,700 |

Earlier 1,700-row audit covered batches 01–04 only. The additional 3,000 rows in batches 05–10 have not been independently quality-audited. Counts are not correctness, uniqueness, frontier difficulty or training approval. Audit and reuse suitable scientific reasoning records before unnecessary regeneration; preserve original ZIPs and provenance. Do not overwrite earlier audit figures or assume all 4,700 are approved. The earlier bulk 30,000-row dataset remains separate.

## Immediate execution sequence
1. Original Qwen 27B baseline: natural conversation, humor, context retention, conflicts, reasoning, planning, tool use, error recovery and in-context correction. Separate engine deficiencies from model deficiencies.
2. Prepare a separate behavioral/agentic pilot of 20 trajectories, then approximately 300 verified multi-turn examples for initial QLoRA. Earlier proposed 300 mix: 50 conversation, 50 context/conflict, 50 planning, 60 actual tools, 50 recovery, 40 feedback adaptation. This distribution is provisional; the larger 500-per-domain generation targets are a broader corpus, not a requirement to train all at once. Existing math/science examples are reasoning/retention material, not substitutes for behavioral trajectories.
3. Verify v7.2 compatibility with multi-turn tool serialization, masking, manifest, independent held-out tests, checkpoint/resume and A10G memory. Adapt only as necessary; preserve all earlier optimization research in a unified notebook with individually selectable methods.
4. Return baseline, dataset quality and readiness before authorized short QLoRA training. Compare original and trained candidate under identical held-out conditions; then DRMB integration, repeated-error and transfer tests, continual learning and evidence-gated expansion.
5. Maintain immutable originals, strict INR 0, interactive Databricks only, no Vincent quota borrowing, no production or main changes. No training or deployment initiated by this record.

## Notebook research history supplement
The initial scaffold was followed by Gemini v4–v6.1 and Claude independent v6.1 NO-GO (thinking-template, dependency and schema blockers), then Claude v7/v7.1 and Gemini v7.2. Historical CPU reports are not real A10G results. Preserve the unified methods: chunked/fused CE, Liger, FA2, fused DeltaNet, vision bypass, packing with recurrent/conv resets, dynamic padding/token-weighted accumulation, gradient checkpointing, MAAE INT8 SwiGLU, adaptive microbatch, FGPR/J-FGPR, ASBU, QTWE, Q-GaLore, rsLoRA/adaptive rank, progressive unfreezing, capacity expansion and retention. Experimental arms disabled by default; no claim of full-scale implementation or acceleration without measured evidence. Standard major-notebook review workflow: ChatGPT initial design, Gemini development, ChatGPT audit, Claude independent final verification, Muse controlled execution after owner authorization. Separate this workflow from the finalized dataset generator assignments above.

## Source and scope
This supplement records missing or more explicit decisions from the conversation export, especially its final training and philosophy discussions. It is not a verbatim transcript or fresh independent scientific audit. Existing master and original DRMB proposal remain unchanged. No private raw chat export or dataset contents published.

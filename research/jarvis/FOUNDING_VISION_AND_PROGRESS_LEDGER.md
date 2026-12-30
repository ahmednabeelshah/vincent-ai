# Jarvis — Founding Vision and Progress Ledger

**Version:** 1.0  
**Updated:** 30 December 2026  
**Status:** Research baseline; not an implementation specification  
**Purpose:** Preserve the original idea and compare actual progress against it without confusing aspiration, implementation, and proof.

---

## 1. Founding objective

Jarvis is intended to become an autonomous, continuously evolving intelligence system — not merely a chatbot, a Q&A model, or a fixed collection of scripts.

The starting Qwen 27B model is a first cognitive foundation, not a permanent intelligence or parameter ceiling. The long-term ambition is for Jarvis to reason, learn from experience, acquire unfamiliar capabilities, execute tasks, inspect its own limitations, improve its software and, where justified and safely validated, improve or expand its trainable neural components.

This is an AGI-oriented research ambition. A complete AGI outcome is not established or guaranteed. Each capability must be made testable and demonstrated independently.

## 2. Original capabilities to preserve

### 2.1 Intelligence and reasoning
- General-purpose reasoning and problem solving.
- Identify uncertainty, missing knowledge and capability gaps.
- Develop better strategies for unfamiliar or difficult tasks.
- Evaluate its own decisions and explain the basis for corrections.
- Maintain useful reasoning across multi-step work.

### 2.2 Continuous and experiential learning
- Learn from environment, permitted interactions and human feedback.
- Retain successful and unsuccessful experiences with evidence.
- Retrieve relevant lessons during live operation.
- Adapt behaviour without requiring a neural weight update after every interaction.
- Consolidate repeatedly verified experiences into trainable components later.

### 2.3 Agentic execution and skill acquisition
- Plan and execute multi-step tasks using tools, APIs, MCP, browser, code and files.
- Detect failures, recover, retry safely and verify completion.
- Acquire unfamiliar skills by researching, creating or adapting tools.
- Improve execution efficiency without bypassing permissions.
- Distinguish a successful tool call from a verified task outcome.

### 2.4 Self-improvement and neural evolution
- Identify capability gaps and research candidate improvements.
- Prepare and verify training examples.
- Propose code, adapter, model or architecture changes.
- Train candidate components under explicit authorisation.
- Evaluate candidates on unseen tasks and regression suites.
- Preserve checkpoints and the original foundation; roll back regressions.
- Investigate expandable adapters, specialist experts, continual learning, neural architecture changes and (if justified) MoE.

Progressive parameter expansion and autonomous architecture redesign are research hypotheses, not current demonstrated capabilities.

### 2.5 Metacognition and personality
- Functional introspection: track confidence, limitations, strategy and errors.
- Adapt communication style, rhythm, humour and conversational behaviour.
- Understand context-sensitive tone without claiming certainty about a person's emotional state.
- Admit errors, suggest alternatives and disagree when evidence warrants it.

Functional metacognition can be engineered and tested. Subjective consciousness has no agreed engineering test and must not be claimed.

### 2.6 Multimodal perception
- Voice conversation and speech understanding.
- Audio perception beyond transcription where suitable audio models are available.
- Visual understanding of images and relevant environments.
- Use separate perception components where the language model alone cannot access the signal.

### 2.7 Resource and autonomy boundaries
- Begin with available pretrained models and free resources; target ₹0 additional expenditure for the current proof-of-concept stage.
- Do not assume zero cost is a permanent long-term constraint; future scale may require resources after a successful proof of concept and owner approval.
- No unauthorised compute, spending, data collection, training, deployment or destructive repository changes.
- Keep secrets out of prompts, logs and public repositories.
- Preserve user control, permissions, provenance and rollback.

---

## 3. DRMB — original experiential-memory proposal

**Dynamic Reinforcement Memory Bridge (DRMB)** is the project's provisional name for the user's proposed mechanism. It is not an established scientific architecture name.

The idea is a dynamic bridge between parametric intelligence and live reasoning. It stores compact, interconnected experience units such as:
- observations and contextual knowledge;
- prior tasks, decisions and strategies;
- successful and failed approaches;
- user feedback and corrections;
- objective rewards and negative outcomes;
- evidence, verified results and reusable principles.

During inference, Jarvis should retrieve only relevant experience chunks, follow useful relationships, identify what previously failed and adapt its current strategy. This enables experiential adaptation without immediately updating model weights after each interaction. Repeated, independently verified lessons may later be considered for neural consolidation.

### Three learning levels
1. **Immediate adaptation:** follow instructions, preferences and corrections in the current task.
2. **Experiential adaptation:** retrieve validated lessons from previous tasks and reuse them.
3. **Neural consolidation:** train separately versioned adapters or other components from verified examples, with held-out evaluation and rollback.

### Required safeguards
- Memory is evidence-bearing context, not authority or executable instruction.
- Do not reward an answer merely because it agrees with the user.
- Use independent objective checkers where possible.
- Detect stale, contradictory, irrelevant, poisoned or low-confidence memories.
- Permit abstention when evidence is insufficient.
- Keep provenance, validation state, version and correction history.
- Prevent Jarvis from modifying the checker or permissions that determine success.

DRMB's ability to outperform ordinary retrieval has **not yet been validated**. A prior simulated four-case loop reported false approvals falling from 3 to 0, but it did not use live Qwen inference. A later Qwen proxy evaluation did not show a reliable improvement and showed worse results for some gated variants. The current DRMB improvement claim must therefore remain unproven/rejected pending a better-controlled experiment.

The aspiration to support millions, billions or trillions of compact chunks is a scalability goal, not an achieved capacity.

---

## 4. Intended system architecture

Jarvis should be designed as a system around a replaceable foundation model.

### Core layers
1. **User interface and perception:** Android, chat, voice, image and audio input/output.
2. **Jarvis Engine / orchestrator:** task understanding, planning, state, routing, permissions, retries and coordination.
3. **Foundation-model interface:** one stable interface allowing Dense or MoE models to be evaluated and swapped.
4. **Specialist adaptation:** separately versioned LoRA/adapters or specialist agents, selected by the engine per task.
5. **Memory and DRMB:** evidence-backed experience retrieval and task history.
6. **Tools and execution:** MCP, APIs, browser, code, files, GitHub and other authorised integrations.
7. **Independent verification:** external checkers, regression tests, provenance and rollback.
8. **Offline improvement loop:** verified failures → corrected examples → candidate adapter/module → held-out tests → promote or rollback.

A neural MoE router chooses neural experts at token/layer level. It does not replace Jarvis's task planner or orchestrator. Task-level coordination remains the responsibility of the Jarvis Engine.

### CPU/GPU hybrid inference concept
The intended hosting direction is:
- simple or lightweight requests → CPU parallel workers;
- demanding reasoning requests → an available Databricks A10G inference notebook;
- if an eligible GPU session is already active, reuse that same session and keep the model loaded rather than repeatedly starting a new notebook for each request;
- use a queue, health check, availability check, retry/reconnect and safe fallback when the session ends or is unavailable.

This is a proposed architecture, not yet a validated production service. Session reuse is the intended behaviour during continuous user activity; unlimited uptime is not assumed. Muse's current GPU inference optimisation is a separate workstream from model training.

---

## 5. What has been achieved vs what remains

The table distinguishes reports from proof. Historical numbers below are reported in the source material and have not all been independently reproduced.

| Capability | Current evidence/status | What is still needed |
|---|---|---|
| Qwen 27B foundation | Existing inference and notebook work reported | Reproducible baseline with exact model, quantisation, prompt set and logs |
| Tool calling / MCP | Agent prototype and tool-calling work reported | Held-out end-to-end tasks and failure recovery tests |
| Parallel agents | Prototype integration reported | Concurrency, coordination and correctness evaluation |
| CPU inference | Historical report: about 0.07 tok/s at best | Measure on the exact current CPU setup; use CPU for appropriate lightweight tasks, not assume large-model CPU inference is practical |
| A10G inference | Historical Claude source table: 4.51 tok/s over 50 tasks; separate later Muse report: 24.70 tok/s single and 52.72 tok/s batch 8, about 20 GB memory | Preserve the latest config, repeat runs, measure TTFT/latency/throughput/quality and verify raw logs |
| CPU/GPU hybrid routing | Architecture proposed | Implement a classifier/router, queue, persistent-session reuse and fallback; benchmark routing accuracy and end-to-end latency |
| Dense adapter training | One training step reported on RTX PRO 6000; A10G training OOM in historical setup | Reproduce, verify adapter on/off behaviour, evaluate held-out tasks and regression suite |
| MoE training | Candidate identified; no Jarvis-specific training result established | Fair model test, compatibility/offloading test and verified LoRA training step |
| DRMB | Unit tests reported; simulated false-approval reduction 3→0 on four cases without Qwen | Controlled no-memory vs retrieval vs DRMB experiment on live model and held-out tasks |
| Self-correction | Seven seed examples reported from external/Muse work | Jarvis-generated corrections with independent evidence and repeatability |
| Training data | 11,200 Gemini examples reported; 88 computationally checked, 84 judged valid; independent audit pending | Record-level provenance, independent review and strict train/test separation |
| Behaviour data | 19 selected WhatsApp replies and 1,835 Instagram candidates reported; training permission unresolved in source report | Keep out of training until permission is verified |
| Neural growth / parameter expansion | Research ambition | No demonstrated autonomous neural expansion |
| Consciousness | No agreed test | Do not claim or use as an acceptance criterion |

### Latest Muse inference result to track separately
Reported configuration: A10G 24 GB, Qwen 27B NF4, **24.70 tokens/sec single**, **52.72 tokens/sec batch 8**, approximately **20 GB GPU memory**. Treat this as the current reported best configuration until repeated benchmark logs and quality checks validate it. This is inference only; it is not a training result.

---

## 6. Dense vs MoE: current decision, not permanent ideology

The Claude review dated 30 December 2026 compared:
- Option A: Qwen3.8-27B Dense with adapters.
- Option B: Qwen4-35B-A3B MoE with specialised adaptation.

Current direction:
- Keep Dense Qwen3.8-27B as the working baseline because it already has a running setup and the current pipeline is more mature.
- Keep the foundation model swappable through a stable model interface.
- Give Qwen4-35B-A3B one fair, controlled comparison on the same 100 held-out Jarvis tasks.
- Do not assume built-in MoE experts are ready-made semantic skills. The MoE token router and Jarvis task-level specialist selection solve different problems.
- Do not assume specialist training requires MoE. Adapters and external specialist agents can work with either foundation.
- Consider switching only when quality, hardware compatibility, inference speed and adapter training gates are all met.

See [Dense vs MoE Architecture Review](DENSE_VS_MOE_ARCHITECTURE_REVIEW_2026-12-30.md) for the full comparison and proposed gates.

---

## 7. Evidence discipline and project rules

Every future result must state:
- exact model/checkpoint and tokenizer;
- hardware, runtime, library and configuration;
- dataset version, provenance and permissions;
- train/validation/held-out split and denominator;
- prompt/task set, decoding settings and seed where applicable;
- latency, throughput, memory and quality metrics where relevant;
- raw logs/artifact paths and reproducible command/notebook;
- regressions and failure cases, not only successful examples.

Use the labels **reported**, **measured**, **validated**, **hypothesis** and **decision** consistently.

A completed notebook, green unit tests, successful workflow or “done” message does not by itself prove the research objective.

### Governance
- The owner is the final decision-maker.
- Propose research scope before assigning work to Muse; obtain explicit approval before pushing new tasks.
- Do not modify Vincent/Rupaiyya production or unrelated code.
- Keep Jarvis research isolated in dedicated branches and preserve checkpoints, datasets and neural banks.
- No training, deployment, destructive changes or additional spending without explicit approval.
- No secrets, passwords, tokens, private chat exports or unverified personal data in public GitHub.
- Do not train on WhatsApp/Instagram material unless permission and data rights are established.
- Do not bypass Databricks authentication or resource controls.

---

## 8. North-star evaluation

Jarvis should be judged by whether it can reliably complete unfamiliar, multi-step tasks and improve from verified experience — not by parameter count, benchmark marketing, number of agents, number of memory chunks or claims of autonomy.

The central cycle remains:

**Receive task → assess capability → identify gap → research/develop capability → execute → independently verify → retain validated lesson → evaluate future improvement.**

The long-term architecture may be Dense, MoE, hybrid, or a later design. The founding vision remains stable; model choice is an evidence-driven implementation decision.


---

## 9. Hybrid inference benchmark correction — 30 December 2026

The initial Muse report claimed a **2.48×** hybrid speedup. The subsequent read-only audit of Databricks notebook `3337120247377678` (cells 13, 14, 59, 60, 79, 80 and 81) found that this ratio is **partially validated only** and is not a fair end-to-end comparison.

### Correct interpretation
- **2.48×:** retain as a historical reported ratio, but do not present it as a confirmed Jarvis performance improvement. Its numerator and denominator combine different execution modes/workloads: GPU sequential mixed-task execution versus GPU batch-4 complex-only execution plus a separately measured CPU exact lane. The comparison excludes routing/queue overhead and does not establish equivalent end-to-end task populations or timing boundaries.
- **1.17×:** the current fairer comparison reported from the audit is the meaningful hybrid result to track. It is based on GPU-batched all-12 timing (8.67 s) versus routed timing (7.40 s). The audit notes that engine/order differences remain, so preserve the underlying qualification and do not overstate it as a fully controlled universal speedup.
- **GPU microbenchmarks remain separate:** the later Muse validation reports 22.86 tok/s single-request and 46.29 tok/s batch-8, with quality reported unchanged over three repeats. These do not themselves prove hybrid speedup.
- **CPU lane:** exact output reported for 8/8 predefined simple tasks. The audit notes that this was a deterministic AST lane with a predefined split, not evidence of a learned or dynamically validated router.

### Evidence and follow-up requirements
Bridge report #36 contains the Muse validation summary; report #37 contains the detailed audit; report #38 records the owner's corrected interpretation. Preserve all original reports rather than overwriting historical claims.

Future hybrid benchmarks must use the same task population and correctness criteria, disclose prompt/output token counts, include routing/queue/scheduling overhead, define timing boundaries, report per-task CPU/GPU/hybrid timings and failures, and repeat the full end-to-end comparison. Until then, **1.17× is the current fairer reported result, not a general performance guarantee; 2.48× remains partially validated only.**

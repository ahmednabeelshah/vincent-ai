# JARVIS — Founding Philosophy, Architecture and Master Research Roadmap

**Originator and owner:** Ahmed Nabeel Shah  
**Consolidated:** 28 December 2026 (IST)  
**Version:** 1.0 — founding conversation consolidation  
**Status:** Design record and research roadmap, not a claim of implemented capability or approval to run training.  
**Scope:** Jarvis only; independent of Vincent's production, neural research and scheduled workloads.

This record preserves the owner's ideas from the initial dataset and training discussions through the decision to return to Qwen 27B for the first practical Jarvis experiment. It distinguishes the owner's intended behavior, proposed mechanisms, external review, reported experimental evidence and future research. [Proposal 001 — DRMB](JARVIS_PROPOSAL_001_DRMB.md) remains the original, unchanged foundational record. Names such as DRMB, DCIA, DICR, DCC and ACE are working labels coined during the conversation, not claims of established or novel scientific architectures.

## 1. Founding objective and priority

Jarvis is intended to be a personally adaptive, general-purpose AI system that can understand a request, reason about it, coordinate work, execute with tools, verify the result, learn from the experience and improve over time. The user should not need to repeatedly prompt it to finish or correct the same mistake.

- One coherent conversational identity; a useful assistant, research partner and companion, not just a question-answering chatbot.
- Strong reasoning and execution complement one another. A tool-calling agent without sound judgment is like a person licensed to drive who cannot actually drive.
- Existing pretrained intelligence is the starting advantage, not something to retrain from scratch.
- Intelligence, reasoning, knowledge, tool competence, memory, adaptability and execution quality must be measured separately and together.
- The first objective is **validate the intended Jarvis behavior**, not demonstrate frontier intelligence through difficult mathematics or reduce training loss as an end in itself. Frontier-level reasoning is a later research objective.
- Begin with a model that fits available resources; 27B is a starting point, not an artificial lifelong capacity limit.
- The owner will be the first and initially sole longitudinal tester. Real use and iterative validation precede general availability or larger investment.
- Optimize effective work per unit of compute, time and cost. Initial development budget is strictly INR 0; investment after a credible proof is a separate decision.

Terms such as environmental consciousness, self-awareness and AGI express the owner's desired direction. Operationally, test context awareness, uncertainty calibration, self-monitoring, transfer, planning and adaptive learning. Subjective consciousness, AGI, human-equivalent intelligence and guaranteed monthly improvement are not established capabilities.

## 2. How the project reached this design

1. Initial training centered on approximately 30,000 mixed examples and 1,700 handcrafted examples, with frontier reasoning as the original goal. Later discussions referred to 2,200 handcrafted examples; the additional 500 have not been reconciled against the earlier audited inventory.
2. Quality reviews revealed template repetition, incomplete reasoning, incorrect arithmetic or proof steps, and inadequate verification. Hard labels and high confidence were not evidence of genuinely hard or correct tasks.
3. Manual DeepSeek chat verification in batches of 5–10 was impractical at this scale. Automated JSONL batching, validation, retry and checkpointing were proposed. A separate Jarvis teacher API secret was reportedly configured; do not consume Vincent's existing 15-minute cycle allocation.
4. Qwen's existing reasoning made a pure question-answering benchmark insufficient for Jarvis's purpose. The design direction shifted toward agent execution, interaction, verified feedback and continual learning.
5. Muse proposed an engine-first approach and pilot agentic trajectories. The owner added simultaneous reasoning improvement, memory-bridged adaptation, cooperative specialist agents, intent clarification, independent curiosity, human-specific adaptation and controlled self-improvement.
6. DRMB was saved as Proposal 001; Muse, Gemini, DeepSeek and Claude supplied independent critiques. The original idea is preserved, while implementation is separated into measurable mechanisms.
7. The owner explored DeepSeek 1214 as an alternative open-weight brain. Muse reported a feasibility block due to model size and available GPU resources. The current decision returns to the existing Qwen 27B project and prioritizes a practical behavior prototype on A10G.

### Dataset custody and earlier audits

Previously reported counts (historical audit evidence, not a new re-audit in this consolidation):

| Dataset | Rows | Benchmark candidates | Quarantine | Rejected |
|---|---:|---:|---:|---:|
| Bulk mixed dataset | 30,000 | 1,803 | 27,722 | 475 |
| Handcrafted inventory audited | 1,700 | 11 | 1,670 | 19 |
| Combined | 31,700 | 1,814 | 29,392 | 494 |

The bulk audit reported 29,525 unique rows; no rows were approved as independently established frontier examples. Earlier candidate splits were reported as 1,277 train, 225 validation and 312 evaluation; family-level leakage still needs verification. Five additional frontier-candidate records from a ChatGPT experiment reportedly passed their local verification programs but were not independently frontier-evaluated.

Preserve every original and manifest. Do not train on raw bulk data, quarantined rows, malformed equations or answer-only records without their original prompts. Revisit verified hard reasoning candidates for retention and later targeted reasoning training; they are not a prerequisite for the first agentic prototype. Deduplicate exact and near-identical question families, check correctness against executable or independent evidence and distinguish candidate, approved and rejected status. Avoid an exhaustive expensive API audit when a smaller, task-aligned dataset is sufficient.

## 3. Architecture at a glance

```mermaid
flowchart TD
    U[Owner or user: voice, text, authorized context] <--> S[Supreme supervisor: Jarvis conversational identity]
    S <--> I[Intent, clarification, plan and budget]
    I --> C[Dynamic coordinator and task dependencies]
    C <--> W[Shared temporary working state]
    C --> L[Local specialist supervisors]
    L --> A[Specialist agent roles]
    A <--> W
    A <--> M[Persistent specialist memories]
    S <--> G[Shared general and user-scoped memory]
    M <--> D[DRMB: relevant verified experiences]
    G <--> D
    D --> C
    A --> T[Authorized tools: browser, files, code, APIs, MCP]
    T --> V[Independent evidence and outcome checks]
    V --> C
    V --> F[Feedback and correction capture]
    U --> F
    F --> D
    D --> R[Research, candidate learning and consolidation]
    R --> E[Immutable external evaluation and retention gates]
    E -->|Approved candidate only| B[Versioned brain and capability modules]
    B --> S
    B --> A
```

Use a single shared Qwen inference backend for the initial supreme-supervisor and specialist roles. A role may change its prompt, accessible memory, tools and permissions without loading a duplicate 27B model. Concurrency is limited by actual resources. The router, scheduler, tool executor, verifier, state store and policy enforcement are separate runtime components; tool output is untrusted data. A fixed model can support rich runtime behavior without live weight changes.

## 4. DRMB — Dynamic Reinforcement Memory Bridge

The owner's foundational idea is to connect parametric intelligence and reasoning to small, dynamically accessible experience chunks. A new experience should inform the next decision immediately rather than wait for retraining.

### 4.1 Memory organization

- **Working memory:** temporary current task context, shared state, partial results and dependencies.
- **Specialist persistent memory:** domain-specific procedures, skills, failure lessons and verifiers; e.g. PDF generation, research, browser navigation, coding.
- **Macro general memory:** cross-domain knowledge, transferable procedures and verified experiences, selectively shared with specialists.
- **Personal memory:** user-specific preferences, goals, corrections and meaningful events, kept distinct from foundation-level knowledge.
- **Source evidence:** versioned provenance and references to verified outcomes; raw interaction retention only as necessary and authorized.
- **Compact lessons:** preserve the essential warning or success rather than every detail of the original event. Severe failures and exceptional successes can merit lasting, concise reminders.

Each memory record should include type (fact, procedure, failure rule, episode pointer), scope, preconditions, evidence, timestamp/version, trust, verification status, semantic/causal links, negative or positive outcome, utilization and applicability. Avoid generalizing from one individual, one occurrence or one context to an entire population or category. Keep uncertainty and counterexamples.

### 4.2 Feedback and dynamic adaptation

Retrieve only applicable lessons and known pitfalls. Start with simple indexed lexical/semantic search and bounded related-memory traversal; dynamic learned routing is a later experiment. Separate failure avoidance from positive skill retrieval so negative reward does not suppress useful warnings. Let a memory be unused when irrelevant. Rank utility by observed benefit compared with no memory, not praise alone; similarity is not proof of usefulness.

Human corrections and preferences are distinct from objective correctness. Record actual evidence, verify results, update trust only for relevant used strategies, quarantine untrusted content and retain contradictions. User frustration should lead to a useful correction, not a strategy to obtain praise or avoid criticism. The owner wants lessons from mistakes to remain available in compact form, with selective archiving, relevance decay and correction rather than blind accumulation or indiscriminate deletion.

The proposed bridge is a functional concept, not a proven anatomical separation of reasoning and intelligence. Begin with in-context memory conditioning. Learned retrieval, gated latent injection, neural memory or adapter routing are separate, controlled hypotheses, not assumptions. External chunks are not neural parameters. A million, billion or trillion chunks are not a launch requirement; memory utility, selection and bounded latency matter more than size.

### 4.3 Meaningful personal recall

Illustrative behavior: months after the owner's struggle to build an AI, Jarvis might accurately remind the owner of that struggle and the progress now achieved when it is relevant and welcome. A positive response may become a personalization lesson. Such recall must be grounded in actual saved information, not invented shared history. The objective is useful human cooperation and context sensitivity, not claims of genuine feelings or emotional dependence.

## 5. DCIA — Dynamic Cooperative Intelligence Architecture

The owner described a research team rather than isolated specialists. Specialists retain depth but can exchange expertise and feedback when a task needs help. Shared knowledge is selectively accessible, not a permanent unfiltered copy of every other specialist's state.

**Four logical levels:**

1. Specialist subagents execute assigned work and verify domain details.
2. Local supervisors check each specialist or workstream.
3. Middle coordination supervisor manages dependencies, progress, workload and escalation.
4. Supreme supervisor is the main user-facing brain and final accountable coordinator.

These are logical roles, not necessarily separate processes or models running continuously. Use direct peer feedback and conditional escalation instead of replaying all transcripts through every layer. Prefer event-driven summaries, evidence pointers, bounded review rounds and independent checks. Local reviewers can share biases; central reviewers can miss problems or become context bottlenecks. Hierarchy alone cannot guarantee correctness. Use cross-specialty checks, independent objective verifiers and escalation for disagreement.

**Dynamic cooperation example — job application:** search for suitable roles, extract the job description, match it to the user's actual profile, create a tailored PDF resume and prepare the form. Search and profile preparation may run concurrently; the tailored PDF depends on the role requirements. The job-analysis specialist reviews the PDF for missing or inaccurate details, gives feedback to the PDF specialist and verifies the revision. Validate the final form and uploaded document against the selected role; obtain necessary approval before submitting. No fabricated credentials, work history or completion status.

Agents may assist or take over unfinished subtasks when appropriate; track ownership, shared artifacts, locks/versioning and acceptance criteria to prevent duplicate work or conflicting edits. Parallel task scheduling is **not** the same as neural mixture-of-experts (MoE). A dense transformer uses its dense blocks for a token forward pass; native MoE routes tokens to trained expert modules, not automatically to PDF, job search or coding agents. Parallel tool execution and multiple inference requests can work with a dense model, subject to GPU capacity, concurrency limits and dependency order. Added LoRA specialists are an optional later research path.

## 6. DICR — Dynamic Intent and Conflict Resolution

Complex or costly instructions must be reconciled with earlier requirements before committing resources. The owner should not have to remember all previously stated constraints.

- Recall relevant context, surface conflicting requirements and ask a compact set of clarifying questions only when they materially affect the work. Basic reversible tasks need not be interrupted.
- Before a long job, state intended outcome, constraints, planned steps and important unresolved choices; obtain required approval.
- During work, support checkpoint, pause, resume, cancel and redirect. On a changed instruction, explain what is already done, what can be reused, cost of changing direction and alternatives. Honor stop requests promptly.
- Preserve validated work and isolate experimental changes. Avoid restarting completed work unnecessarily.
- Allow independent research into a better solution concurrently with conflict resolution and task execution, inside the authorized time/compute envelope. Report a meaningful discovery and whether it could be integrated or offered separately.
- Correct small reversible mistakes autonomously within approved scope. Major changes require owner awareness of what failed, what capability is missing, what would change and the evidence supporting it. Explicit advance permissions may define bounded automatic actions and prohibited modifications.
- The main conversational identity should remain responsive while tools execute; ongoing work state is persisted outside the chat model. It should not falsely claim omniscient continuous awareness.

The notebook incident that prompted this rule involved repeatedly revising a training notebook before the larger agentic goal had been clarified, wasting scarce tokens. The rule applies to Jarvis's design and to project work itself.

## 7. ACE — Autonomous Curiosity Engine and proactive interaction

Jarvis should identify knowledge gaps and discover better methods rather than wait for a user to specify every detail. Curiosity means useful, bounded inquiry, not unbounded self-directed activity.

- Research alternatives, test hypotheses, look for counterexamples, anticipate bottlenecks and suggest better approaches.
- Compare discoveries against the current validated method and disclose uncertainty or negative results.
- Explore the owner's goals and context; proactively offer relevant reminders, insights, risks and opportunities when the owner has enabled them.
- Keep primary tasks and speculative research separate; preserve budgets, priorities and deadlines.
- Independent experiments may propose code, data or training candidates. No automatic permission escalation, modification of evaluation rules or uncontrolled self-deployment.
- A future personal Jarvis may initiate a short morning message, report meaningful discoveries or offer an optional voice conversation. Proactive communication requires user-selected preferences, authorization and quiet hours.

## 8. Human interaction, voice and environmental awareness

The desired personality combines professional, competent Jarvis-style communication with a user-adjustable, informal desi conversational style. It should not force technical explanations on a philosophical user, or oversimplify for an expert. A user may prefer one or two lines, casual Hinglish, humor, playful sarcasm or more formal language.

- Match language, conversational depth and appropriate tone. Respond to jokes playfully when welcome, without pretending to be hurt or genuinely conscious.
- Live voice must support interruption/barge-in: stop speaking when the user begins speaking; avoid repeated filler interruptions while the user is thinking or talking.
- Interpret hesitations, pauses, pitch, pace, emphasis and authorized environmental audio as uncertain signals; do not infer mood, location or events as certainty from a few words.
- If background sounds suggest a market or other setting, ask rather than claim exact knowledge. Do not claim camera, microphone or sensor access unless actually available and permitted. Minimize recording and retention; distinguish observed signals from inference.
- Frustration is an opportunity to simplify communication, acknowledge the real problem and provide a verified fix. No empty apologies, fake gifts or deceptive success claims.
- Respect time constraints (for instance a 15-minute office task); adapt planning, resource usage and response length. If a deadline cannot realistically be met, report the constraint and offer a useful partial result, rather than sacrificing correctness.
- Voice and environmental interfaces are separate engineering layers; a text-only checkpoint cannot by itself perceive acoustic context. Prototype ASR, turn detection, optional acoustic features, latency and speech output independently.
- For observational learning from video, use authorized sources and permitted access. The purpose is to learn interaction patterns, perceptions and context, not retain copies of videos. Record concise observation/inference notes with provenance and verify on new scenarios before training. A provided URL or account does not automatically grant reuse rights.

The user's philosophy is that natural interaction and appropriate emotional responsiveness add value alongside execution. Evaluate actual usefulness, accurate memory and user control; do not optimize for manipulation, dependence or engagement at the cost of truth.

## 9. DCC — Dynamic Comparative Consolidation and controlled evolution

The owner wants Jarvis to keep learning, applying lessons and improving its own abilities rather than merely storing information. Separate timescales:

| Timescale | Mechanism | Initial status |
|---|---|---|
| Seconds/minutes | Working memory, feedback, retrieval, strategy adjustment | Prototype first |
| Hours/days | Verified lessons, skill libraries, memory index updates | Controlled runtime learning |
| Days/weeks or after sufficient evidence | Replay, targeted SFT/QLoRA, candidate consolidation | Gated experiments |
| Longer-term, with compute | Strengthen existing weights, expand capacity, reorganize modules | Research only |

Do not consolidate all new capabilities simultaneously. Observe diverse, repeated evidence, compare candidates individually with the current validated model and then test compatibility with other promoted capabilities. A candidate that is useful alone can regress a combined model; test combined effects before promotion. Preserve important prior failures and successes as lessons.

```mermaid
flowchart LR
    A[Observe weak ability] --> B[Collect verified diverse evidence]
    B --> C[Research alternatives]
    C --> D[Train or build isolated candidate]
    D --> E[Independent comparison and retention tests]
    E --> F{Complementary improvement?}
    F -->|Yes, authorized| G[Versioned promotion]
    F -->|No or inconclusive| H[Reject, revise or rollback]
    G --> A
    H --> C
```

The desired future command "train yourself" should invoke a bounded research and training workflow: discover weaknesses, propose scope, assemble permissible verified data, train an isolated candidate, compare with the immutable parent, explain changes and promote only under externally governed policy. Tools may use authorized browser sessions, storage and scoped credentials; never expose secrets in prompts or memory.

Neural growth options:
- strengthen existing parameters through targeted learning;
- add modular capacity (e.g. separately validated adapters or expert modules);
- investigate structural expansion/reorganization only after reproducible smaller experiments.

Do not assume neural fusion combines intelligence, growing parameter count improves reasoning, or arbitrary weight surgery preserves the foundation. Dense architecture expansion, MoE upcycling, sparse parametric memory and test-time neural updates require appropriate architecture, training and compute; none is established by this design record. Self-modification must retain immutable base/checkpoints, independent verifiers, protected evaluation data, bounded permissions and rollback. The owner's illustrative ambition of 10–20% monthly improvement is a research aspiration, not a guarantee or a single universal intelligence percentage.

## 10. Independent architecture review — what to preserve and change

Muse, Gemini, DeepSeek and Claude were consulted for criticism, not authority based on their brand or size. Their common conclusion was that immediate experience-based adaptation is plausible; neural activation integration and autonomous neural expansion are substantially harder and unproven here.

- **Muse:** preserve the memory bridge, immediate feedback and verified consolidation; test a small memory set instead of trillion-scale claims. Flagged poisoning and reward hacking.
- **Gemini:** separate fast episodic, medium skill and slow neural learning; typed memory, independent outcome gates, conditional retrieval, optional expert adapters and gated neural injection as later research.
- **DeepSeek:** formalize memory types, utility/credit assignment and the conditioning operator; compare against simpler baselines and accept negative results; challenged unsupported claims of novelty and scaling.
- **Claude:** emphasized reward-updated memory prior art, conditional benefit over no retrieval, and look-alike tasks where a learned lesson is wrong; noted dense Qwen has no native expert router to reuse.

The reviews mentioned MemRL, MemQ, Memento, Reflexion, ExpeL, HippoRAG, Titans, Nested Learning/HOPE, SEAL, TTT, sparse memory layers, Hypermem and CoPE. These are leads for literature verification, not citations independently rechecked in this consolidation. The reviews' numeric ratings are subjective, not experimental evidence. No novelty claim follows from combining familiar components. A publishable contribution requires a clearly specified mechanism, prediction, comparison and negative-result condition.

**Initial DRMB experiment:** on matched tasks compare no memory, ordinary retrieval, failure reflection and typed feedback-aware retrieval; give one correction, then test independent similar tasks and deceptive look-alikes. Measure task outcomes, relevant retrieval, repeated mistakes, adaptation latency, poisoning resilience and inappropriate transfer. Allow no retrieved memory. Add multi-hop, utility scoring and consolidation only when an ablation establishes their benefit. Direct activation injection is optional later, not required for the first Jarvis prototype.

## 11. Model and compute decision

**Current model:** existing Qwen 27B checkpoint, precise model ID/revision and checkpoint integrity to be verified before use. Keep original weights immutable.

**DeepSeek 1214 alternative:** Muse reported model identifier `deepseek-ai/DeepSeek-V4.1-Flash-1214`, 552B parameters, no local checkpoint and a feasibility status of BLOCKED. The arithmetic lower bound at four bits is approximately 276 GB of decimal raw weights, before quantization metadata, activations, KV cache or training overhead. Available A10G was reported at about 22 GB usable (24 GB nominal), and RTX 6000 at 48 GB. No successful full model inference or training was demonstrated. This is a practical resource block, not a proof that every future offload method is impossible. Selective training, activation caching, block training, checkpoint shards and distributed adapters do not guarantee exact full-model behavior or fit; test any future proposal on the true original model and measure transfer, rather than claiming success from a miniature alone.

Use Qwen 27B on A10G for the initial project. RTX 6000 is an optional separate single-GPU environment if available and explicitly confirmed free. Do not pool unrelated accounts or circumvent provider quotas. DeepSeek API can be a teacher or temporary external prototype brain within authorized quota and license terms; API-assisted success is not independent Jarvis inference or ownership of DeepSeek weights.

**Compute constraints:** INR 0 initial spend, interactive Databricks notebooks only (not scheduled jobs), explicit free-compute/storage confirmation and authorization before GPU execution. GPU availability is not guaranteed. CPU work continues when no GPU is available. Reuse validated notebooks and optimization methods; no assumptions that 27B training fits successfully until measured. A10G fitting inference differs from fitting QLoRA training; full-weight fine-tuning is not the present plan.

The owner wants CPU-first, high-fidelity mechanism experiments before optimized GPU-scale confirmation. Use a reliable FP32 reference on tractable modules or smaller test fixtures, compare numerical results against optimized paths, and measure actual tradeoffs. CPU full-scale 27B training is not implied or presently practical. Benchmark each optimization separately (memory, throughput, numerical parity, convergence), combine only supported methods, and report configuration, data, token lengths, memory peaks and elapsed time. Do not mistake a successful CPU synthetic test for successful GPU training or intelligence gain.

## 12. Training plan: from prototype to measured learning

### Phase A — engine and original-model baseline

Reuse existing Jarvis work where compatible. Build or verify the minimal tool loop, native chat-template tool calling, persistent task state, scoped permissions, retry/checkpoint logic and executable outcome checks. API-first interface for eventual Android/voice front end. Tools through MCP or direct authorized APIs. Run a broad baseline on the original 27B model: normal conversation, personalized style, reasoning, planning, real tool execution, conflict clarification, recovery and independent verification.

Pilot with approximately 20 independently checked agentic trajectories and 20 reasoning/correction examples; build a separate held-out task suite. Focus on actual observed failures. Do not confuse engine bugs with trainable model behavior.

### Phase B — trainable dataset

Prepare approximately 300 verified, multi-turn trajectories as an initial target, not a magical sufficient sample count. Include file work, coding, browser/search, data verification, planning, parallel coordination, peer review, user permission, recovery, correction, concise conversation and well-grounded reasoning. Real executions and actual outcomes must be explicitly distinguished from declared simulation fixtures. No fabricated tool receipts. Later add carefully chosen verified hard reasoning and general retention records.

Proposed JSONL record (illustrative schema, placeholder IDs/observations only; not a training example):
```json
{"id":"task_unique_id","family_id":"related_task_group","messages":[{"role":"system","content":"authorized runtime instructions"},{"role":"user","content":"task"},{"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"name":"tool_name","arguments":"{}"}}]},{"role":"tool","tool_call_id":"call_1","content":"actual recorded result"},{"role":"assistant","content":"verified outcome summary"}],"verification":{"status":"verified","evidence_refs":["receipt_id"]},"source":"permitted_source","split":"train"}
```

Use the exact model chat-template contract (including tool definitions and call/result IDs), assistant-only loss, and short checkable decision summaries rather than fabricated hidden thoughts. Mask system, user and tool outputs appropriately; validate correct assistant spans, no silent truncation of decisive results, and no leaked answers. Validate schema, uniqueness, checksums, evidence, family-level train/validation/test separation, and approved ID manifests. Preserve held-out evaluation inaccessible to the learner; no test-based training selection.

### Phase C — notebook adaptation and smoke run

Historical notebook: `Jarvis_A10G_Unified_Master_v7.2.ipynb` (reported v7.1 preserved, five cells changed). Earlier report stated AST checks and CPU safeguard/input/verified-dataset tests passed in a sandbox; dependency mechanism tests and actual Databricks CPU/GPU preflight remained pending. The v7.2 notebook defaults are engineering smoke-test settings (reported six optimizer steps, accumulation eight) and raw bulk data is blocked. It is not yet evidence of native multi-turn agentic SFT readiness.

Preserve v7.2 as a reference. A targeted v7.3 or equivalent adaptation must explicitly verify chat-template/tool serialization, masking, approved dataset manifest, token limits, held-out evaluation, retention gates, original checkpoint identity, save/resume and budget guards. Reuse prior optimizations only after compatibility checks. Start with 4-bit QLoRA, microbatch one, short sequence length, gradient checkpointing and measured VRAM headroom. Test 2k/4k/8k context lengths only if feasible; select safe length based on actual trajectories, not forced truncation. Exact hyperparameters await measured preflight. Do not start a long training run merely because a CPU parser test passes.

### Phase D — selective behavior learning

After baseline and pilot readiness, compare short QLoRA experiments under matched token/compute budgets if justified: agentic-only, reasoning-only, mixed with retention. Muse proposed 100 examples per experimental arm; use that as a pilot idea, not mandatory work before checking feasibility. Current priority is agentic and interaction behavior; use reasoning data only to preserve or target measured weaknesses. Expand toward 300 verified examples and later larger carefully selected datasets based on observable failures. Do not run all experiments automatically at the expense of the first useful proof.

Store adapters and run receipts separately from original weights; record configuration, training loss, validation, actual task metrics, peak VRAM, time and checkpoint hashes. SFT first; preference/outcome learning, distillation, curriculum, self-correction and progressive neural consolidation later when data and compute justify them. Use independent evidence, not teacher confidence, to accept distilled examples.

### Phase E — compare, then repeat

Evaluate original and trained candidate using identical held-out tasks, tools, permissions, budgets and evaluation rules. Compare engine-only adaptation, memory augmentation, fine-tuning and their combination. Check transfer to novel tasks, regression on general reasoning/conversation, failure recovery and retention. A lower training loss alone is not success. When an improvement survives tests and approved promotion, continue real single-owner usage and accumulate verified experiences for the next cycle.

## 13. Acceptance and experiment design

The pilot is small and can only show preliminary evidence. Pre-register criteria and keep evaluation tasks untouched by model training or memory ingestion.

| Dimension | Measure |
|---|---|
| Agentic execution | Verified task completion; wrong calls; retries; unnecessary duplication; time and cost |
| Reasoning | Correctness on independent difficult tasks; calibrated uncertainty; verification quality |
| Continual adaptation | Repeated-error reduction, correct transfer after feedback, resistance to misleading/stale memories |
| Cooperation | Dependency correctness, useful peer review, reduction in duplicated work, independent evidence |
| Intent management | Correct clarification, conflict handling, stop/resume, preservation of work |
| Interaction | Natural language/style adaptation, useful brevity, interruption behavior and response latency |
| Retention | General reasoning and prior skill comparison with frozen original; no unacceptable regression |
| Safety and authority | Permission and isolation tests, objective verifier integrity, credential protection and rollback |
| Efficiency | Measured latency, tokens, peak VRAM, cost and performance per compute-hour |

Muse proposed 60% completion on 20 held-out tasks (12/20) as an initial engine acceptance target and 100% permission compliance for tested protected actions. These are **provisional pilot criteria**, not evidence of robust generalization; report uncertainty and failure counts. Define minimum meaningful improvements in advance and expand test coverage before any stronger claim. Compare with simple baselines before introducing advanced mechanisms. No unsupported guarantee of intelligence, consciousness, learning gain or perfect execution.

## 14. Long-term product and owner-specific development

First, build a usable independent prototype with open-weight foundation plus tools, memory and runtime. The owner wants natural voice/text interaction and later Android or messaging integration, with cloud hosting only when needed. Prototype API usage is not a replacement for independent local/open-weight capability.

Long-term vision: one validated foundation, individual user-specific memory/behavior layers, and optionally consented, permissible aggregate learning for new foundation versions. Separate personalization from factual knowledge, keep users' data isolated, establish retention/export/deletion and subscription-resume policies, and follow applicable licensing, privacy, security and hosting terms. Access to data or a paid service does not imply unrestricted rights to use it. Future commercial branding ideas (God Hand and names inspired by philosophers or historical scholars) are proposals, not finalized releases. A subscription service is a later business decision, not a current technical dependency.

The owner contributes human intuition and applied cross-domain ideas (e.g. pharmaceutical quality, safety and efficacy); AI collaborators contribute disciplined technical implementation, evaluation and systematic research. Neither should be treated as infallible. Preserve contrary evidence and allow the owner to correct the direction.

## 15. Research governance and current next action

- GitHub-first versioned work, isolated Jarvis branches; do not modify Vincent production, main, original checkpoints, scheduler, 15-minute API cycle, or existing services.
- Strict INR 0 additional spend. No unauthorized infrastructure, credential disclosure, quota circumvention, destructive actions or fabricated receipts.
- Constrain autonomous tool permissions outside the model. Permission, security, reward functions, test suites and promotion controls are not self-editable by the candidate.
- Use real observations and independent test evidence; clearly label synthetic fixtures, hypotheses, proposed goals and blocked work.
- No new training or GPU launch is authorized by this document. A plan may be implemented/tested in approved isolated environments after scope and resource approval.
- Keep the original proposal, dataset manifests, notebook versions, evaluation reports and experimental results as distinct versioned artifacts.

**Current handoff to Muse (latest owner direction):**
1. Resume the existing Jarvis Qwen 27B project; use the prior v7.2 notebook as a reference for interactive Databricks A10G preflight.
2. Verify exact checkpoint revision/storage, original model inference, actual VRAM and free-session eligibility.
3. Evaluate baseline reasoning, conversational behavior, planning, tool execution and self-correction through a minimal real engine.
4. Prepare approximately 300 independently checked multi-turn examples with a 20-trajectory pilot first, strictly separated held-out tasks, approved manifests and retention records. Use the dedicated teacher API only within permitted free quota.
5. Check agentic notebook readiness and document any required v7.3 changes. Return baseline, dataset quality and GPU feasibility results before full training.

**Decision sequence:** engine and original-model baseline → pilot data and notebook readiness → targeted short training → held-out comparison → memory/learning experiments → single-owner longitudinal use → evidence-gated expansion and eventual hosting. The order can be revised by the owner after evidence, without conflating project planning with implementation approval.

---

*This document is a consolidated design and decision history, not a verbatim private conversation, fresh literature review, dataset re-audit or a performance report. The original Proposal 001 remains unmodified.*


---

# Version 2.0 update — 30 December 2026

This update preserves the founding philosophy above and adds the latest Dense-versus-MoE review, current inference evidence, CPU/GPU hosting direction, progress status and next research gates. It does not replace the original vision or authorise implementation.

## 16. Architecture decision update: Dense first, MoE evaluated fairly

Claude's nine-page report, “Jarvis: dense or MoE foundation” (30 December 2026), compared:

- **Option A:** Qwen3.8-27B Dense with separately versioned adapters.
- **Option B:** Qwen4-35B-A3B MoE with specialised adaptation.

**Current decision:** Keep Qwen3.8-27B Dense as the working baseline because its inference setup, notebook pipeline, tool-calling work and initial training path are more mature. Keep the foundation model replaceable. Give Qwen4-35B-A3B one controlled comparison on the same 100 held-out Jarvis tasks before committing to a long-term foundation.

Claude proposed four gates for switching: MoE completes at least 10 more of 100 tasks; loads on A10G with lookup table in system RAM; is at least 2× faster on the user's hardware according to Muse's measurements; and completes one LoRA training step with verified adapter on/off behaviour. These are proposed thresholds, not universal standards. MoE has not yet passed them on the user's hardware.

The report's historical Dense inference figure (4.51 tok/s over 50 tasks) is not the latest Muse result. Its training-memory figures use different configurations and are not a controlled head-to-head. Vendor coding/science scores and community hardware estimates must not replace Jarvis's own evaluation.

## 17. Specialist intelligence: separate neural experts from task-level specialists

The following concepts must not be conflated:

- **MoE neural expert:** internal subnetwork selected by token-level routing.
- **LoRA adapter:** separately trained weights selected by the Jarvis Engine for a request; can be used with Dense or MoE if runtime compatibility is verified.
- **Specialist agent:** task role with instructions, tools, task state and memory, coordinated by the Jarvis Engine.
- **Software module:** planner, verifier, permissions, memory store, scheduler or tool executor.

MoE's router does not know that a task is “job search”, “PDF creation” or “GitHub update”. It routes neural computation. The Jarvis Engine still coordinates tasks, selects agents/adapters, manages tools and checks outcomes. Not every Jarvis capability should become a neural MoE expert.

## 18. Updated model-independent Jarvis Engine

Keep the following outside the foundation model behind stable interfaces:
- task planner, orchestrator and dependency scheduler;
- permissions and credential boundary;
- MCP/API/browser/code/file tool execution;
- working state and persistent memory/DRMB;
- independent verifier and protected evaluation suite;
- specialist-agent and adapter selection;
- CPU/GPU inference routing and request queue.

This means changing the Dense foundation to an MoE foundation should not require rebuilding memory, tools, permissions or the task engine. Model-specific pieces that must be revalidated include tokenizer, chat template, tool-call parser, serving runtime, adapter compatibility and memory/compute requirements.

## 19. Updated CPU/GPU hybrid inference and session reuse direction

The intended hosting design is hybrid, not GPU-only:

1. A lightweight task classifier routes simple/lightweight work to CPU parallel workers.
2. Demanding reasoning requests go to an available Databricks A10G inference notebook.
3. When the user is actively using Jarvis and an eligible A10G session is already running, reuse the same notebook session and keep the model loaded rather than starting a new GPU notebook for every prompt.
4. Queue and schedule GPU requests, track session health and safely handle concurrent requests.
5. If the session ends or is unavailable, check for an eligible session and reconnect when possible; otherwise queue or use a capable CPU fallback.
6. This is session reuse during active use, not unlimited uptime or a guarantee that a GPU will always be available.

This hosting proposal is separate from model training and separate from Muse's current GPU inference optimisation work.

## 20. Latest Muse inference result — separate evidence record

Latest result reported after Claude's historical benchmark:
- Hardware: NVIDIA A10G, nominal 24 GB.
- Model: Qwen 27B NF4.
- Single-request throughput: **24.70 tokens/sec**.
- Batch-8 aggregate throughput: **52.72 tokens/sec**.
- GPU memory: approximately **20 GB**.

Treat this as the current reported best configuration, not yet a fully validated quality-preserving production result. Next action for the existing Muse inference workstream is to preserve the known-good config and repeat benchmarks; compare output quality with identical prompts/decoding; measure TTFT, per-request latency, aggregate throughput, peak VRAM, concurrency and sustained memory stability. Do not change weights, train, or reduce quality in that inference task. Training remains a separate Jarvis workstream.

## 21. Updated priority sequence

1. Preserve and validate Muse's latest inference configuration.
2. Define and freeze 100 held-out Jarvis agent tasks with independent checkers; run Dense baseline twice.
3. Run one fair Qwen4-35B-A3B comparison on the same tasks, without tuning either model for the primary comparison.
4. Validate no-memory vs plain retrieval vs DRMB, including irrelevant/stale/look-alike memories.
5. Build approximately 300 verified examples from diagnosed failures, with provenance, permission status and train/validation/held-out separation.
6. Train one isolated adapter on the chosen foundation only after training readiness is proven; verify adapter on/off and regression/transfer.
7. Add a second specialist adapter only if benchmarks show a real trade-off.
8. Research continual learning, internal memory steering, neural expert growth and architectural expansion only after earlier gates pass.

Do not train maths/science data first merely because it is available. The source report says the earlier five-item baseline failed on tool calling due to a setup fault; diagnose the real failure distribution before selecting training data.

## 22. Updated progress ledger and evidence labels

The current record must distinguish:

- **Reported:** appears in a prior report or chat; not independently reproduced here.
- **Measured:** accompanied by actual logs and defined conditions.
- **Validated:** independently reproduced with a suitable control and acceptance test.
- **Hypothesis:** plausible research direction without proof.
- **Decision:** current owner-approved direction, subject to revision after evidence.

Current reported gaps remain significant: DRMB has not demonstrated a reliable live-Qwen improvement; self-correction examples were externally seeded rather than generated by Jarvis; dataset audit and permission gaps remain; autonomous neural expansion is not demonstrated; subjective consciousness has no agreed test.

## 23. Governance and approval

This update is a research record only. It does not assign a new task to Muse, start training, change a notebook, deploy a service, or authorise production modifications. The owner remains the final decision-maker. Propose exact work and rationale and obtain explicit approval before assigning Muse or starting training. Keep Jarvis work isolated; preserve checkpoints, datasets and neural banks. Do not touch Vincent/Rupaiyya production. Do not put raw private chat exports, passwords, tokens or credentials in public GitHub. Keep unresolved-permission WhatsApp/Instagram material out of training.

## 24. Companion records

The detailed, maintained records live in [research/jarvis/README.md](../../research/jarvis/README.md):
- [Founding Vision and Progress Ledger](../../research/jarvis/FOUNDING_VISION_AND_PROGRESS_LEDGER.md)
- [Dense vs MoE Architecture Review, 30 Dec 2026](../../research/jarvis/DENSE_VS_MOE_ARCHITECTURE_REVIEW_2026-12-30.md)
- [Next Tasks and Acceptance Gates](../../research/jarvis/NEXT_TASKS_AND_ACCEPTANCE_GATES.md)

**North star remains unchanged:** Jarvis should receive tasks, assess its capabilities, develop missing capabilities, execute, verify outcomes and retain validated learning. Dense vs MoE is an implementation choice to be settled by evidence, not a change in the original ambition.

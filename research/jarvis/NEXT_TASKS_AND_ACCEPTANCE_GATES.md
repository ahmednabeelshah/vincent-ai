# Jarvis — Next Tasks and Acceptance Gates

**Updated:** 30 December 2026  
**Status:** Proposed sequence; no new task is assigned to Muse by this document.

This is the actionable companion to the founding vision and Dense-vs-MoE review. Run phases only after the preceding evidence is available. The owner approves every new Muse assignment and every training or implementation change.

---

## Workstream 0 — Preserve and validate current inference result

**Owner/workstream:** Muse's existing GPU inference optimisation task. Keep separate from training.

Current reported best:
- A10G 24 GB
- Qwen 27B NF4
- Single-request throughput: 24.70 tokens/sec
- Batch 8 aggregate throughput: 52.72 tokens/sec
- GPU memory: approximately 20 GB

### Required next task: validation and stabilisation
1. Preserve the current configuration as known-good.
2. Repeat runs to measure variance and stability.
3. Compare output quality using identical prompts, decoding settings and model weights.
4. Measure TTFT, per-request latency, aggregate throughput and peak VRAM separately.
5. Test realistic concurrent requests and batch sizes.
6. Run sustained inference and check for memory growth or fragmentation.
7. Identify the remaining bottleneck before any additional optimisation.
8. Keep a rollback path to the known-good configuration.

**Pass gate:** Repeatable results, quality parity on a defined test set, no unexplained memory growth, complete logs and config.

Do not train or fine-tune in this workstream. Do not reduce precision, truncate context or change model weights to inflate speed. No duplicate inference optimisation assignment while Muse is working.

---

## Workstream 1 — Define the CPU/GPU hybrid inference host

This is a proposed Jarvis serving architecture, not yet implemented or validated.

### Target flow
1. User request enters the Jarvis Engine.
2. A lightweight task classifier estimates task complexity and model/tool requirements.
3. Simple or lightweight work is routed to CPU parallel workers.
4. Demanding reasoning is routed to the A10G inference notebook.
5. If an A10G notebook session is already active, reuse that session and keep the model loaded.
6. Use a request queue and concurrency controls for GPU work.
7. Track session health, availability, startup/load time, idle time and failures.
8. If a session ends, reconnect only when an eligible session is available; otherwise queue, report unavailability or use a safe CPU fallback where capable.
9. Verify the result before returning it.

### Acceptance gates
- Correct CPU/GPU routing on a labelled task set.
- End-to-end latency measured, including GPU session startup and model loading.
- Persistent session reuse demonstrated across multiple prompts.
- Queueing and concurrency do not corrupt or mix requests.
- Safe handling of session expiry, notebook failure and GPU unavailability.
- CPU fallback is used only for tasks it can complete reliably.
- Resource usage and Databricks Free Edition constraints are respected.

Do not assume unlimited session uptime. The intended benefit is reuse during an active session, not a guarantee that the session cannot end.

---

## Workstream 2 — Establish the 100-task foundation benchmark

**This is the first architecture-decision experiment.**

Create 100 held-out Jarvis tasks from the actual founding vision. Cover:
- multi-step tool use and MCP;
- planning and task-state management;
- coding/debugging;
- research with source checking;
- memory use and distractor resistance;
- correction after explicit feedback;
- execution recovery and verification;
- conversational behaviour where objectively testable.

Each task must have:
- a precise prompt and expected outcome;
- an independent checker or scoring rubric;
- a failure category;
- a defined token/output budget;
- no overlap with training examples.

Run the current Dense baseline twice with fixed settings. Save raw outputs, logs, exact model/tokenizer/runtime, latency, throughput, peak VRAM and checker results.

**Pass gate:** Two baseline runs are close enough to be repeatable; every failure is categorised; task set and checkers are frozen before the MoE comparison.

---

## Workstream 3 — One fair MoE comparison

Candidate named in Claude's report: Qwen4-35B-A3B MoE.

- Run the same 100 tasks with the same task instructions, tool environment, timeouts and checkers.
- Do not tune one foundation while leaving the other untuned for the primary comparison.
- Record model load success, system RAM, GPU RAM, throughput, TTFT, task latency, tool-call correctness and task completion.
- Confirm chat template, tokenizer, tool parser and serving integration.
- Reuse Muse's inference benchmarking where possible; do not duplicate current work.
- Record vendor benchmark scores separately from Jarvis's own task results.

### Proposed switch gates from Claude
1. At least 10 more tasks completed out of 100 than Dense.
2. Loads on A10G with lookup table in system RAM.
3. At least 2× faster on the user's hardware, based on Muse measurements.
4. One LoRA step succeeds and adapter on/off behaviour is verified.

These are proposed thresholds. Review whether all four are appropriate after the benchmark design is frozen. A model must not be selected solely because of a vendor score or theoretical active parameter count.

**Pass gate:** Reproducible head-to-head report with raw logs, comparable settings, quality and speed results, memory footprint, integration issues and recommendation.

---

## Workstream 4 — DRMB validation

Compare three arms:
- A: no memory;
- B: plain retrieval;
- C: DRMB retrieval/linked experience chunks.

Include tasks where:
- a stored lesson is correct and relevant;
- a stored lesson is irrelevant;
- a stored lesson is stale or contradicted;
- a similar-looking task requires a different strategy;
- a prior failure should be corrected;
- no memory should be retrieved.

Measure task accuracy, verified completion, false approvals, irrelevant-memory harm, retention, transfer, latency and token overhead. Use multiple seeds where practical and disclose all denominators. Keep the test set held out.

**Pass gate:** DRMB beats plain retrieval on predeclared metrics without increasing false approvals or harming distractor/look-alike tasks. Otherwise reject the improvement claim and investigate causes.

---

## Workstream 5 — Verified training data

Start with approximately 300 corrected examples, as proposed by Claude, but build them from actual diagnosed failures rather than arbitrary topics.

Each example needs:
- source and provenance;
- permission/terms status;
- task category and intended capability;
- original failure and corrected behaviour;
- executed independent checker or evidence;
- split assignment (train/validation/held-out);
- deduplication and contamination checks.

Keep material with unresolved training permission out of the training corpus. Keep held-out evaluation tasks isolated.

**Pass gate:** Every training example has a traceable source and an executed verification check; split integrity is audited.

---

## Workstream 6 — First adapter experiment

- Freeze the chosen foundation model.
- Train one small, separately versioned adapter on the verified examples.
- Preserve foundation checkpoint and checksum.
- Verify adapter on/off behaviour in the actual serving stack.
- Compare base vs adapter on unseen target tasks and the old-task regression suite.
- Do not merge adapters initially.
- Roll back any candidate that degrades old skills or safety.

**Pass gate:** Improvement on unseen target tasks, no unacceptable regression on old tasks, reproducible adapter activation, saved config/checkpoint and independent evaluation.

Only after this should a second specialist adapter be considered.

---

## Workstream 7 — Specialist coordination and long-term research

Keep the distinctions clear:
- neural MoE experts: internal token-level sparse subnetworks;
- adapters: trainable low-rank weights selected by the Jarvis Engine;
- specialist agents: task roles with prompts/tools/memory;
- software modules: planner, verifier, permissions, memory, scheduler and execution.

Start with one model and one adapter. Add another specialist adapter only if tests show a real skill trade-off. The Jarvis Engine coordinates task-level work; the MoE router does not replace the planner.

Future research, only after the earlier evidence:
- continual learning with regression protection;
- expert growth and router training;
- DRMB influence on internal activations or routing;
- memory-guided capability acquisition;
- autonomous research and candidate code changes;
- neural architecture expansion and parameter growth.

These remain research hypotheses. Coding agents can help implement experiments, but generated code is not proof of capability.

---

## Approval and safety gates

- This roadmap does not itself assign work to Muse.
- Propose the exact task and rationale; obtain explicit owner approval before sending it.
- No training, implementation, deployment, destructive changes or spending without separate approval.
- Keep Jarvis research on isolated branches.
- Do not touch Vincent/Rupaiyya production.
- Preserve checkpoints, datasets, neural banks and working baselines.
- Never put secrets or raw private chat exports in public GitHub.
- Do not bypass platform authentication or resource controls.


---

## Workstream 0A — Re-run the fair hybrid comparison (protocol prepared; not assigned)

**Purpose:** Resolve the remaining comparability limitations in the 30 December 2026 notebook audit before treating the 1.17× figure as validated.

### Frozen comparison design
1. Freeze one exact set of 12 tasks, with identical prompts, expected outputs, correctness checkers and output limits for every arm.
2. Run three arms on the same task set:
   - **GPU-only:** all 12 tasks on the GPU path.
   - **Hybrid:** the predefined CPU-simple / GPU-complex split, with the split declared before execution.
   - **CPU-only:** include only if all 12 tasks are within a declared CPU capability envelope; otherwise report it separately and do not use it as the hybrid denominator.
3. Use the same model/checkpoint, tokenizer, quantisation, decoding settings and tool environment wherever the arm uses the model. Explicitly identify deterministic CPU tasks that do not invoke the model.
4. Randomise or counterbalance arm order; perform a declared warm-up; run at least five complete paired repetitions if the existing session/resources permit. Do not start or restart paid/extra compute.
5. Use the same timing boundary for every arm: request accepted → routing/queue → execution → verification completed. Report model-only time separately from end-to-end wall time.
6. Capture each task's route, correctness, input/output tokens, queue wait, execution time, verification time, retries, errors and completion status.
7. Report total makespan, per-task median/p95 latency, aggregate throughput, TTFT for model-backed requests, peak VRAM/RAM, and run-to-run variance. Never divide incompatible throughput figures and label the result task speedup.
8. Include all failed, timed-out and retried tasks in the denominator; disclose exclusions with reasons.
9. Compare quality using the same independent checkers. A speed gain with a correctness regression is not a pass.
10. Preserve notebook, source cells, configuration, run IDs and raw per-task result artifacts. Do not overwrite the historical 2.48× or 1.17× reports.

### Acceptance gate
A hybrid speedup may be called validated only if the paired end-to-end comparison uses the same task population and timing boundaries, includes routing/queue/verification overhead, preserves correctness, and is repeatable with raw evidence. Until then:
- 2.48× = partially validated historical ratio, not a fair end-to-end speedup.
- 1.17× = current fairer reported comparison, still qualified by engine/order differences.
- 22.86 single and 46.29 batch-8 = separate GPU inference microbenchmarks, not hybrid speedup.

**Execution boundary:** This protocol is prepared for owner review. It does not assign Muse, run a notebook, alter the serving stack, or authorise compute. A new Muse task requires explicit owner approval.

# Jarvis — Owner decision: CPU-first hybrid inference

Date: 30 December 2026. Owner: Ahmed Nabeel Shah.
Status: approved design direction only; implementation and benchmarks pending.

## Work allocation
- CPU is the default for normal conversational responses, subject to acceptable measured quality and latency. Evaluate optimized Qwen CPU inference; do not silently substitute a weaker model.
- A single on-demand Databricks interactive A10G notebook is the preferred GPU backend for complex reasoning, planning and neural inference. Owner reports A10G allocation is easier and faster than RTX 6000 allocation. RTX PRO 6000 remains optional when available, not a dependency.
- Parallel CPU workers handle research, MCP/tool calls, code execution, files, retrieval, memory, scheduling and independent verification where appropriate. Route neural-heavy subtasks to the GPU only when needed.
- Keep a coherent Jarvis identity and shared task state. Use dependency-aware scheduling, checkpoint completed stages, idempotent retries and resume after session interruption. Activate GPU for incoming complex work and release it when no longer needed, subject to platform rules.
- Prefer one active GPU backend. Multiple notebooks only for independent work when expressly permitted; no account rotation or quota bypass. Strict INR 0 additional expenditure; no AWS credits or paid resources without separate approval.

## Next research question
Investigate whether the entire workflow can operate efficiently on CPU, including normal and complex neural inference, without unacceptable quality loss. Benchmark precision, RAM, prefill/decode throughput, latency, context length, concurrency and task success against the GPU baseline. Explore optimized kernels, caching, quantization and scheduling; do not assume equivalence or commit to a weaker model. This is an open research question, not an approved implementation change.

## Continuation instruction
Read this decision alongside JARVIS_MASTER_RESEARCH_AND_PHILOSOPHY.md before future inference architecture work. Preserve original checkpoints, existing dataset verification and Vincent production. No training, deployment or compute activation authorized by this document.

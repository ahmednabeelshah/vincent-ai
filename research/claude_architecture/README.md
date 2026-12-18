# Vincent agent harness research

Scope: independent implementation, no proprietary source import, no weight changes.

## References
- https://arxiv.org/abs/2604.14228 — academic architecture analysis
- https://github.com/VILA-Lab/Dive-into-Claude-Code — design guide and architecture
- https://github.com/cablate/claude-code-research — report catalog; verify individual claims and licenses before reuse
- https://www.youtube.com/watch?v=julbw1JuAz0 — creator interview
- https://github.com/anthropics/claude-code — official project documentation

## Experiments
1. Bounded model/tool loop with deterministic stop conditions.
2. Token-budget context reduction preserving task constraints and tool-call/result pairs.
3. Append-only durable session journal and crash recovery.
4. Isolated subagents with bounded budgets and independent result verification.
5. Tool permission policy and extension hooks.
6. Provenance-aware persistent memory and retrieval.

## Qualification
Compare against unchanged Vincent baseline on frozen tasks, using identical model weights and budgets. Measure correctness, latency, peak RAM, tokens, tool failures, recovery fidelity and regressions. Use CPU-first synthetic tests, then held-out real tasks. No automatic merge or training changes. Record failures and uncertainty. No results claimed yet.

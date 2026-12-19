# Adaptive agentic repair — isolated pilot (2026-12-19)

Base: bf501d43309c116c5dc5aa5b7c750284caecdfd3 (nine complete licensed
trees). Scope is a new proposal-only capability, not a model architecture change.
No main merge, private checkpoint read, training, paid compute or deployment.
Latest main AGENTS.md governs. No active neural research branch edited.

## Design and upstream provenance
Reviewed the pinned source trees under research/claude_architecture/acquired/github.com
(provenance.json records all revisions and licenses). The implementation is original
Vincent-compatible Python, not transplanted proprietary code. Each reviewed upstream
file informed a mechanism or boundary:
- mini-swe-agent agents/default.py: bounded generate/observation loop.
- SWE-ReX deployment/abstract.py: separate execution lifecycle; trusted verifier boundary.
- smolagents memory.py: structured attempt records and usage accounting.
- LLMLingua prompt_compressor.py: explicit context budget; preserve full task/source,
  discard optional feedback before failing closed. No LLMLingua model loaded.
- ProjectMem commands/attempt.py: attempt attribution and duplicate avoidance.
- MCP Python client/session.py and TypeScript shared/protocol.ts: explicit message
  schema and capability separation; no old SDK runtime or remote MCP access enabled.
- OpenAI Swarm core.py: separation of agent roles (proposer vs verifier).
- AgentForge agent/persistence.py: immutable base version and serializable attempt
  receipts; durable journal persistence is not implemented in this pilot.

Vincent's existing BackendBase.generate contract is reused directly; no external
backend is contacted by default. Existing agents/runtime is a simulated-world
runtime with oracle/noisy mock policies. Existing security/sandbox.py explicitly
lacks filesystem isolation, so arbitrary candidate execution and automatic application
remain disabled. Only trusted verifier callbacks are accepted. A caller must enforce
sandbox isolation, timeouts, and confidential hidden tests; this module is not a
sandbox and does not prove callback independence. Candidate output must pass fixed
target and regression counts, exact path/hash, budgets and duplicate detection.
No direct Git/network/filesystem write authority or model-controlled tools.

## Measurements
Public, paired synthetic fixture: 5 seeds x 30 cases, one-shot, matched maximum 3
attempts open-loop, 3-attempt feedback. Scripted backend gets a synthetic explicit
public diagnostic about the operator; this intentionally tests feedback plumbing,
not learned reasoning, real SWE-bench or intrinsic model improvement. Candidate
expressions are interpreted by a fixed AST grammar, never executed as Python.
Report acceptance, model calls, regressive candidates rejected; no claim until run.
Code path is opt-in and returns candidate only; no automatic application integration.

## Neural bottleneck boundary
Prior research reported poor held-out accuracy, gradient interference, and
representation/transfer limitations. Native-representation diagnostic branch
d0764275c5db06eeeedd6ddbcf9e3b32a1648f2a and round8 branch
2e6c5afd4ee8af06ae8aefcdce870c4fe0a93b1b are separate ongoing work.
Private receipt 697849198775270 documents 27 banks, 56 blocks unchanged and
zero optimizer steps; it explicitly disallows quality claims. External verification
can compensate for weak outputs, not change intrinsic intelligence.
Next qualification: on separately admitted private CPU, frozen actual 617M backend
vs same backend+repair; identical held-out tasks, budgets, seeds and blind tests;
report accepted tasks and neural accuracy separately. No weight updates or promotion
until objective independent evidence exists and owner-approved. Do not queue a
duplicate native job or use GPU/paid execution.

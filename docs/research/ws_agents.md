# ws_agents: model-agnostic agent runtime + simulated-world benchmark

Code: `vincent/agents/` (world, tools, tasks, policies, coord, runtime, bench). Tests: `tests/test_ws_agents.py` (23, ~0.3 s).
Experiment: `experiments/ws_agents.py` -> `docs/results/ws_agents.json` (7.5 CPU-s, 5 seeds, 60 tasks, 3-20 steps).

## What is built
- **Tool registry** (`tools.py`): JSON-schema validator (type, enum, required, additionalProperties, length, pattern, min/max, items), per-tool permission strings checked against the caller's grants, alternative tools with argument remapping (e.g. `fs_write` <-> `fs_put`), token-overlap tool selection, hallucinated-name repair (`write_file` -> `fs_write`).
- **Sandboxed world** (`world.py`): in-memory FS (all paths normalised under `/work`, traversal/NUL rejected, read-only files), AST-whitelist calculator, KV DB, small document web, snapshot/restore, simulated clock. No host I/O.
- **Fault injection**: transient failure, slow call (timeout when monitored), silent write corruption, per-episode permanent outage (levels `none`/`moderate`/`severe`).
- **Runtime** (`runtime.py`): monitoring = step assertions (every write must match the task contract), unit postconditions, end-state verification before accepting "finish", loop detection (repeat / ABAB), budgets (tool calls, model calls, simulated time), per-step timeouts. Recovery levels: `off` (abort), `basic` (retry with exponential backoff, alternative tool, tool-name repair), `full` (+ re-proposal with feedback, step-snapshot rollback, transactional unit rollback + replan, up to 3 replays).
- **Policies** (`policies.py`, `Source` protocol): single ReAct loop; plan-and-execute (decomposition into units, plan errors persist until the unit is replanned = plan repair); multi-agent (planner, three executors with different permission grants and one flaky generalist, critic, contract-net allocation over a typed `MessageBus`, `Blackboard` failure statistics, `find_cycle` deadlock detector, `LoopDetector`).
- **Tasks** (`tasks.py`): 60 generated tasks, lengths 3..20, fact lookup -> KV, file write/read/copy, KV read -> calc -> file. End-state predicate = exact equality of the final FS and KV with the spec obtained from a fault-free oracle run (so spurious extra files/keys also fail).

## Setup of the comparison (read before the numbers)
Policies are **mock**: each knows the oracle plan and corrupts it with seeded noise (wrong value, bad args, wrong/hallucinated tool, path traversal, skipped step; ReAct also premature finish and repeat-loops). Parameters (assumptions, not measurements): ReAct per-turn error 0.10 growing 3% per step; planner per-step error 0.06 (persistent); executor slip 0.03; critic detects 0.75 / false-rejects 0.03; worker C error x2.5. Because noise is memoryless, a re-proposal is a fresh draw, which flatters recovery. `steps` = model calls (planner/executor/critic), `tool_calls` includes retries, `recovery_rate` = P(success | at least one error observed). CIs are t-intervals over 5 seed-level means.

## Results (moderate faults; mean over 60 tasks, 5 seeds, +- 95% CI)
| policy | mon | recovery | success | model calls | tool calls | recovery rate |
|---|---|---|---|---|---|---|
| react | off | off | 0.130 +- 0.061 | 5.9 | 4.5 | 0 |
| react | on | off | 0.110 +- 0.048 | 4.6 | 3.6 | 0 |
| react | off | full | 0.497 +- 0.081 | 17.0 | 13.7 | 0.48 |
| react | on | full | **0.990 +- 0.019** | 19.1 | 15.8 | 0.99 |
| plan_exec | off | off | 0.187 +- 0.017 | 1.0 | 4.7 | 0 |
| plan_exec | on | full | **0.977 +- 0.011** | 1.9 | 17.2 | 0.97 |
| multi_agent | off | off | 0.267 +- 0.021 | 7.2 | 5.2 | 0 |
| multi_agent | on | full | **0.993 +- 0.011** | 15.4 | 14.6 | 0.99 |

No faults, monitoring+full: react 1.000, plan_exec 0.997, multi_agent 1.000; with everything off: 0.30 / 0.42 / 0.57. Severe faults, mon+full: 0.917 / 0.913 / 0.947 (off+off: 0.04 / 0.07 / 0.09). Full 54-config grid incl. `basic` recovery (react basic ~0.27, plan_exec ~0.40, multi_agent ~0.55 at moderate) is in the JSON.

Paired seed-level contrasts (moderate faults): recovery full vs off +0.78..+0.88 (all significant); monitoring on vs off under full recovery +0.49 (react), +0.31 (plan_exec), +0.22 (multi_agent), all significant. Monitoring without recovery does not help (detection only aborts earlier: fewer steps, same success).

Noise sweep (mon+full, moderate faults; noise scale 0.5 / 1 / 2 / 4): react 0.99/0.99/0.99/0.89; plan_exec 0.98/0.98/0.94/0.61; multi_agent 1.00/0.99/0.99/0.95. At the default noise the three architectures are within ~2 points (only multi_agent > plan_exec is nominally significant, +0.017). At 4x noise plan_exec is significantly worse than both (persistent plan errors force whole-unit replans, -0.29 vs react), multi_agent vs react (+0.06) is not significant.

Failure taxonomy (JSON `taxonomy`, `failure_cause`): with recovery off most failures are `abort_tool_error` (dominated by permanent outages), then `abort_assertion`, `wrong_end_state:premature_finish/wrong_value/extra_side_effect`, rare `budget_exhausted` (loops) ; with monitoring off + full recovery the residue is silent `wrong_end_state:wrong_value` (monitoring-blind slips); with monitoring+full the only failure is `recovery_exhausted` (outage with no alternative / replay limit).

## Honest reading
- The headline gains (recovery, monitoring) are mechanics evidence: they show the runtime detects and repairs *injected* faults. They are inflated by a ceiling effect: contracts are exact (assertions derive from the oracle end state) and noise is i.i.d., so re-sampling nearly always succeeds. A real LLM has correlated, persistent errors and imperfect/unavailable contracts.
- Policy ranking depends entirely on the assumed noise parameters; the sweep shows the ordering flips with noise level. It says nothing about real ReAct vs planner vs multi-agent LLM quality.
- Multi-agent advantage at high noise comes from the critic's assumed detection rate and from bids steering away from the flaky worker; both are modelled, not observed.

## Limitations
Simulated environment (4 tool families, tasks from 5 templates, deterministic tools); mock policies; contracts equal the oracle; fault processes are independent; no adversarial prompt injection in documents; only 5 seeds with 60 tasks each (CI is over seeds, task difficulty is shared); runtime is synchronous (no parallel workers).

## Migration to Qwen3 + vLLM
1. Implement the `Source` protocol (`propose/commit/rewind/next_unit/break_loop/model_calls`) with a vLLM client: serve Qwen3 (e.g. `vllm serve Qwen/Qwen3-32B --enable-auto-tool-choice --tool-call-parser hermes`), send `Registry` schemas as OpenAI `tools=[{"type":"function","function":{name,description,parameters}}]` (the registry schemas are already JSON Schema), and map returned `tool_calls[].function.arguments` (JSON string) to `Action`. Parse failures map to `ToolError("invalid")`; the existing recovery path re-prompts with the error text.
2. Plan-and-execute: ask Qwen3 (thinking mode for the planner, `enable_thinking=false` for executors) for a JSON plan of units/steps validated against a plan schema; `rewind(u)` re-prompts with the failure feedback (this is where real feedback should improve accuracy, unlike the mock).
3. Multi-agent: one served model with role-specific system prompts for planner/critic/workers, or a small model for the critic; the bus/blackboard/contract-net code is unchanged (bids can use measured failure rates).
4. Contracts: replace oracle assertions with task-derived checkers (file/KV predicates written by the task author or an LLM judge plus execution-based verifiers); keep the read-back effect check.
5. Run the same 60-task suite with temperature > 0 and >= 5 seeds, and report real error autocorrelation; expect much lower recovery rates than above.

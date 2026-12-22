# Vincent OpenCode research engine

Branch `research/opencode-autonomous-engine-20261223` is based on the staged CPU admission branch at `f3667f532faf9d33e78b9cae79f83295e24de3da`. The deployed OAuth repair remains the existing read-only integration. No Cloudflare deployment, grant, private compute, checkpoint mutation or merge is part of this branch.

## Termux and Debian proot

From the reviewed branch inside Debian, run `python3 tools/opencode-engine/install.py`. It reuses a verified installed CLI at v2.6.7 or fetches the official pinned Linux release with a SHA-256 check. The managed snapshot lives in `${XDG_DATA_HOME:-~/.local/share}/vincent-opencode/current`. An update preserves the prior snapshot and `python3 tools/opencode-engine/install.py --rollback` switches back. Your existing OpenCode OAuth config and credentials stay in their existing locations. Managed research has no Python dependencies, local inference or local training.

Use `python3 tools/opencode-engine/interactive.py` from the branch for the opt-in profile or `python3 tools/opencode-engine/engine.py --help` for the persistent worker. Interactive research uses the existing [MCP OAuth runbook](OPENCODE_MCP_OAUTH_REPAIR_20261222.md). Automated proposal workers use a clean OpenCode home, no integrations and no execution tools. Their only input is the explicit public source manifest and bounded journal context. Run `engine.py models` to verify the live free catalog. Python files can be invoked directly with the full path through the installed managed snapshot.

## Durable operations

Add a JSON task graph with `engine.py add --public-source plan.json` from an isolated `research/` branch. The graph pins the current commit and rejects forward references. Set `"expand":true` on a planning task to allow the model to add up to eight scoped child tasks. Insertions and task completion use the same transaction. For example:

```json
{
  "tasks": [
    {"id":"plan","role":"plan","prompt":"Plan a routing parity diagnostic","paths":["README.md"]},
    {"id":"design","role":"research","needs":["plan"],"prompt":"Preregister matched controls and retention stops"},
    {"id":"verify","role":"verify","needs":["design"],"prompt":"Independently assess scientific and reproducibility gaps"}
  ]
}
```

`engine.py work` drains ready tasks. `engine.py work --watch` waits for eligible work. Two workers can claim independent tasks against the same local journal. Run the worker from the same checkout on restart. SQLite persists immutable graph identity, outcomes, attempt limits, leases and quarantine state across session loss. Workers reconstruct context from the exact commit, dependency outputs, negative outcomes and cited memories. Owner-visible `handoff` emits structured progress, errors, session IDs where recorded, patch proposals and resumable state. `remember TOPIC receipt.json` links a bounded finding to GitHub evidence. A memory entry is operator-supplied and retains its outcome label.

Coding and debugging roles generate up to two alternatives. A disposable Git index and object directory check each diff against the exact base and declared file scope, preserving the original working tree and index. Invalid or repeated proposals are rejected. A dependent verification task runs in a fresh OpenCode session. Accepted patch shapes remain review proposals. Use reviewed GitHub Actions for executable regression on an isolated candidate. This branch does not install an automatic patch publisher or a second scheduler. Configuration preserves existing GitHub-first orchestration and handles only public context in the OpenCode worker.

`engine.py register protocol.json` pins the experiment and criteria. `engine.py assess EXPERIMENT observations.json` rejects stale or mismatched designs, incomplete controls, duplicated observations, integrity failures and regressions. Passing rules are a recommendation pending independent evidence review. The scientific skill describes the Vincent neural designs and stopping rules. No actual-model weights or data are included. Continuation contracts bind the next session to an immutable parent manifest, protocol and monotonic bounded updates. They produce a review decision only.

OpenCode v2.6.7 was inspected from official release and source `e78283a2217c8c7501c5b45a4687ab1781f8e8c2`. This profile uses its Promise API plugin package, named agents, configured skills, foreground automatic compaction, explicit model selection and noninteractive JSON events. OpenCode has automations, but the managed profile disables them to avoid competing schedules. The external queue handles durable retries, provider-wide rate-limit cooldown and handoff. It honors a longer provider retry window when one is returned. Initial routing uses DeepSeek and only price-verified alternatives. Role preferences require measured evidence.

## Databricks gate

The candidate uses the existing exact GitHub-source verifier, CPU job creation and settings readback, idempotent start, shared legacy reservation and lifecycle journal, and registered-run monitor. The Worker hides the CPU tool without both the protected binding and exact known owner configuration. Keep the existing OAuth client read-only until review and genuine attestations.

`python3 tools/opencode-engine/notebook.py DRIVER_COMMIT session.json notebooks/research/cpu_new.py` renders a new Git-backed wrapper for an exact tracked driver. It refuses overwrite, pins driver bytes, requires the private Databricks environment, disables CUDA visibility in the child, enforces an application deadline and checks the session receipt. A reviewed driver must implement `--vincent-session REQUEST --result RESULT` and use the existing checkpoint writer and immutable parent/unique output custody. No current driver is enrolled. No change is made to the existing CPU provider timeout contract.

`vincent_opencode_cpu_status` polls only the exact approval-linked run. It checks the Git snapshot, task and bounded result, then asks the same protected authority to independently verify checkpoint bytes, optimizer state, immutability and retention. Provider success alone yields no continuation. Each next session needs its own immutable reviewed workload and authorization.

The new server-side adapter sends a nonce-bound request to the protected `VINCENT_OPENCODE_CPU_EVIDENCE` service binding. It checks all six immutable receipt hashes against the exact plan, repeats GitHub source and CI verification, reads the scoped provider inventory and checks both journals plus the CPU group. Authoritative quota, complete inventory including interactive/external launches, current exact runner ACL and output emptiness must come from independently authorized provider inspection by that service. A normal Jobs list, Free Edition enrollment or a historical scoped checkpoint smoke test cannot supply these facts. The service is absent, so the gate stays closed.

| Gate | Current evidence |
| --- | --- |
| Exact owner review | No reviewed, separately authorized OpenCode workload enrolled |
| CPU tests | Offline engineering suites cannot be substituted for exact workload approval and CI |
| ACL | Existing bounded storage and parent tests establish historical path-specific access |
| Free compute | Free Edition enrollment exists; remaining exact CPU and storage allowance is unverified |
| Coordination coverage | Existing code has a shared atomic reservation; dedicated verifier cannot prove all legacy paths are covered |
| Inventory | Live scoped inventory returned one active run; global visibility is unattested |

Vincent MCP independently reported Claude run `1013599147294018` as RUNNING on the secondary CPU workspace. Continue to hold. The protected binding needs real provider access and a reviewed implementation of its evidence sources. Preserve prior checkpoint lineage and no-overwrite rules. Approve only the eventual exact workload after all evidence, scoped permissions and idle/reconciled journals are demonstrated. Databricks provides no validated new timeout contract here. Existing CPU Jobs uses its current provider settings; a continuation notebook needs its own tested in-process limits. No notebook was submitted. The staged v137 patch from the parent branch is a historical baseline patch for the initial admission tool. A fresh deployment-matched review is required for this branch’s expanded candidate.

## Evaluation

The paired synthetic benchmark uses exact OpenCode v2.6.7, same model and no mutation tools for both arms. It varies prompts, named agents and recovered context. It records rubric success, provider errors, CLI token counters, local wall time, peak RSS when available and owner interventions. The rubric covers repository change, multi-file debugging, dependency ordering, context recovery, self-correction, research planning and independent verification. These small text tasks do not establish production coding performance, phone resource usage or underlying model intelligence. Preserve aborted runs and rate-limit outcomes. Issue #19 is for bot-authored offline workflow receipts.

### Verified history and benchmark outcomes

- Final implementation `70944d88a93dd439964bb47ddee57427e04ffe12` passed eight Python and 97 Node contracts in [engineering CI](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51148041615). The [pinned reviewed-research workflow](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51148041939) passed 12 frozen Python, 15 executor and 97 MCP tests on the same SHA. [Issue #19 bot receipt](https://github.com/ahmednabeelshah/vincent-ai/issues/19#issuecomment-7964495034).

- Initial [engineering CI](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51146357139) passed six Python tests and 96 Node tests. [Issue #19 bot receipt](https://github.com/ahmednabeelshah/vincent-ai/issues/19#issuecomment-7964250030).
- Follow-up [engineering CI](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51146907147) passed seven Python tests and 96 Node tests. [Issue #19 bot receipt](https://github.com/ahmednabeelshah/vincent-ai/issues/19#issuecomment-7964333129).
- Initial [benchmark](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51146357032) stopped on an HTTP 403 from the catalog with the default urllib identity. With an explicit client identity and JSON accept header, [the follow-up benchmark](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51146907041) reached OpenCode and stopped after the first provider error. The first standard-arm request lasted 1.426 s and peak CLI RSS was 365,004 KiB. No token usage or paired result was returned.
- [Instrumented benchmark](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51147686198) confirmed HTTP 429 on the first standard-arm DeepSeek request. It stopped after 1.324 s and 330,332 KiB peak RSS with zero paired results and no token receipt. These are failed-request resource observations. No model routing rankings or capability gains are established.
- [Notebook and result recovery CI](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51147686177) passed seven Python and 97 Node tests. [Pinned reviewed-research CI](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51147686185) passed 12 frozen Python, 15 executor and 97 MCP tests. [Issue #19 bot receipt](https://github.com/ahmednabeelshah/vincent-ai/issues/19#issuecomment-7964447992).
- The initial and second pinned reviewed-research workflows hit the inherited Cloudflare ESM module issue when run without a preload. Tests on this branch now register the existing test shim before dynamically importing the Worker module. The pinned review workflow source does not change.

Related source recovered during planning includes [agentic repair pilot](https://github.com/ahmednabeelshah/vincent-ai/tree/research/agentic-self-correction-20261219), [autonomous scientist](https://github.com/ahmednabeelshah/vincent-ai/tree/research/vincent-autonomous-scientist), [adaptive fusion](https://github.com/ahmednabeelshah/vincent-ai/tree/research/adaptive-functional-fusion-20261216), [native gradient audit](https://github.com/ahmednabeelshah/vincent-ai/tree/research/native-gradient-audit-20261220), [CPU lane enrollment](https://github.com/ahmednabeelshah/vincent-ai/tree/research/cpu-lane-enrollment-20261222), [continuous operations](https://github.com/ahmednabeelshah/vincent-ai/tree/research/continuous-operations-v5-20261222) and the [existing main controller](https://github.com/ahmednabeelshah/vincent-ai/blob/68a57c976e06141279e8e841c6b4f0de2e94b572/docs/research/autonomous-controller.md). Their synthetic, private and production evidence does not attest this new workload.

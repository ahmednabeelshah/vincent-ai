# Vincent OpenCode research engine

Branch `research/opencode-autonomous-engine-20261223` is based on the staged CPU admission branch at `f3667f532faf9d33e78b9cae79f83295e24de3da`. The deployed OAuth repair remains the existing read-only integration. No Cloudflare deployment, grant, private compute, checkpoint mutation or merge is part of this branch.

## Termux and Debian proot

Run this single command from Termux with the Debian proot named `debian`. Debian needs `bash`, `curl`, `git`, Python 3.9 or newer and CA certificates.

```sh
proot-distro login debian -- bash -o pipefail -c 'r=bcfd0a5620eeef646ce9c7f27c22366ea0e9116b; curl -fsSL "https://raw.githubusercontent.com/ahmednabeelshah/vincent-ai/$r/tools/opencode-engine/bootstrap.sh" | bash -s -- "$r"'
```

The bootstrap fetches the pinned Git commit and checks out only the engine. It reuses an existing v2.6.7 binary or verifies the official Linux release checksum. The installer prints the launch and queue paths. From inside Debian, run `python3 "${XDG_DATA_HOME:-$HOME/.local/share}/vincent-opencode/current/interactive.py"`. The managed update keeps the prior profile. Roll back with `python3 "${XDG_DATA_HOME:-$HOME/.local/share}/vincent-opencode/current/install.py" --rollback`.

Interactive OpenCode continues to read the existing global config and MCP OAuth store. The launcher adds a temporary profile with the OpenCode config overlay, so the existing Vincent URL, scopes and credentials stay in place. Automated proposal workers use a clean OpenCode home with no integrations or execution tools. Their inputs are the explicit public source manifest and bounded journal context. Run `engine.py models` to verify the live free catalog. The engine uses the Python standard library and remote free inference.

## Interactive runtime permissions

OpenCode v2.6.7 uses `shell`, the shared `edit` action for edit/write/patch, and `subagent`. The old profile granted the same four read tools to every role. The installed launcher now loads role-specific permissions while preserving the existing global config, MCP OAuth store, and queue journal.

| Interactive role | Shell, GitHub and tests | Edits | Delegation |
| --- | --- | --- | --- |
| Vincent-Plan | Approved Git and GitHub reads | None | Research, Code, Debug, Verify |
| Vincent-Research | Approved Git and GitHub reads | None | Verify |
| Vincent-Code | Approved Git and GitHub reads and recognized test commands | Approved edit, write and patch on a `research/` branch | Research, Debug, Verify |
| Vincent-Debug | Approved Git and GitHub reads and recognized test commands | Approved edit, write and patch on a `research/` branch | Research, Verify |
| Vincent-Verify | Approved Git and GitHub reads and recognized test commands | None | None |

Every role may invoke `vincent_vincent_general_connection_probe` through the existing named `vincent` server. Other MCP tools, unrestricted shell commands, paths outside the selected workspace, protected config/workflow writes and Databricks operations are blocked. GitHub operations cover read-only repository, issue, pull request and Actions inspection through the installed `gh` CLI. Shell and file changes require one-time approval. Approved test commands execute trusted repository code under the owner's local OS account. The queue's autonomous proposal workers remain tool-free.

The managed launcher disables repository-local OpenCode configuration for the enhanced session, so a checkout cannot replace the managed permissions or MCP route. Other OpenCode sessions continue to use their ordinary configuration. Run the update command again to switch the managed profile, then start a new enhanced session to reload its tool definitions.

[Runtime CI](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51210793037) passed all five agents at `2b680483b4f58ac2bd26796fbd13168c3876c85d` using the installed OpenCode v2.6.7 binary and launcher. A scripted inference transport and local GitHub/MCP fixtures exercised actual native tool execution. The API issued and received one-time approvals, ran Git and tests, wrote and edited a research file, started a native child session, returned the read-only probe for every role, redacted protected grep results, and denied an external write and the Databricks command. Global fixture config remained byte-for-byte intact. The [pinned reviewed suite](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51210793002) passed, and [issue #19](https://github.com/ahmednabeelshah/vincent-ai/issues/19#issuecomment-7973771324) carries the workflow receipt. The separate live read-only MCP probe still reported one visible active workload and all six standing attestations missing. No provider mutation or paid inference was performed for this update.

## Scoped GitHub commands

Use `gh auth status` or `gh auth status --hostname github.com` in Code or Verify. The enhanced session defaults GitHub CLI reads to `ahmednabeelshah/vincent-ai` and returns a short authentication result. Supported reads cover repository details, issues, pull requests, and Actions runs, including `gh run watch RUN_ID`. The CLI runs with the existing authentication. Commands that reveal tokens, target another repository, merge, dispatch, cancel or rerun CI remain denied.

Vincent-Code can stage, commit and push from the checkout root on the current `research/` branch. Give each command one-time approval.

```sh
vincent-git add src/example.py
vincent-git commit "Review source change"
vincent-git push
```

The helper checks the exact Vincent origin and live same-branch remote base, rejects protected paths including workflows and deployment settings, and sends one non-force update to the checked-out research branch. For a new branch it requires ancestry from remote main. Main, force pushes, tags and direct Git pushes stay blocked. Verify can inspect changes and CI. The zero-model diagnostic checks these permission decisions without accessing GitHub or submitting any commands. [Runtime CI](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51215369720) verified both roles' auth status calls with sanitized fixture output, all five diagnostic roles and the Git push guard contracts. No live publishing was used to test the helper.

## Phone workspace and model-free diagnostic

Start a fresh enhanced session after updating. Existing session-specific denials stay in the saved session. Run the managed launcher with `--workspace "/absolute/path/to/vincent-ai"` inside Debian. The launcher resolves aliases to a canonical directory and starts OpenCode there. Without an explicit workspace it uses the current Git checkout root. The native `external_directory` action can ask once for the selected directory or a canonical descendant. Parent directories, sibling paths, unrelated mounts and paths whose symlinks resolve outside that workspace stay denied. Run `pwd`, `ls -la` or `git status --short` through the shell tool with one-time approval. The shell remains limited to the profile's explicit command families.

Run this standalone check from inside Debian. It starts a private OpenCode v2.6.7 instance, queries the actual permission API for all five roles, rejects the probe approval requests, and exits. It sends no inference prompt and checks the local MCP permission rules without connecting the MCP server. It uses disposable session state and preserves the existing global config and OAuth files.

```sh
python3 "${XDG_DATA_HOME:-$HOME/.local/share}/vincent-opencode/current/interactive.py" --diagnose --workspace "/absolute/path/to/vincent-ai"
```

The primary response guard checks the free provider's stream for repeated reasoning, a 24,000-character reasoning limit, a 55-second step deadline, and incomplete or unknown finishes. It buffers each bounded step until validation, which delays partial text display and prevents unvalidated tool calls from running. On a guarded failure the interactive runtime retries that step on a verified free alternate and keeps previously completed steps. DeepSeek Max is reduced to Low in the managed interactive profile. Response fallback is separate from the shared HTTP 429 cooldown. A failed model is skipped in that session for 15 minutes. Provider safety filters and explicit quota exhaustion remain authoritative.

[Runtime CI](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51213104318) verified `bc69bce0decd9441d44b90bbfaad33edfd495d67` with the installed OpenCode v2.6.7 launcher, a fixture storage alias, native one-time approvals, scope denials, protected symlink rejection, and read-only MCP. A scripted DeepSeek response with repeated reasoning and one with an unknown finish both switched to MiMo Free before dispatch of any tool from the rejected step. The standalone diagnostic evaluated all five roles with zero model calls. Phone-side MCP connectivity was reported by the owner. The checkout and stream tests ran on GitHub, with no Databricks execution or production change.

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

OpenCode v2.6.7 was inspected from official release and source `e78283a2217c8c7501c5b45a4687ab1781f8e8c2`. This profile uses its Promise API plugin package, named agents, configured skills, foreground automatic compaction, explicit model selection and noninteractive JSON events. OpenCode has automations, but the managed profile disables them to avoid competing schedules. DeepSeek is preferred when the catalog verifies its zero price. On a transient HTTP 429, the queue records a provider-wide pause of at least 120 seconds or the reported retry window, whichever is longer. After the pause, it routes to a currently verified free alternative, with a further 15-minute cooldown on the rejected model. The interactive plugin uses the native retry and same-provider model-resolution hooks. A provider response explicitly indicating exhausted free quota parks the provider and blocks switching. The worker never uses paid models or a different credential to escape a limit. Role preferences require measured evidence.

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

The earlier Claude run `1013599147294018` reached terminal success. The current read-only probe still reports one visible active workload, incomplete global inventory and all six standing attestations missing. Continue to hold. The protected binding needs real provider access and a reviewed implementation of its evidence sources. Preserve prior checkpoint lineage and no-overwrite rules. Approve only the eventual exact workload after all evidence, scoped permissions and idle/reconciled journals are demonstrated. Databricks provides no validated new timeout contract here. Existing CPU Jobs uses its current provider settings; a continuation notebook needs its own tested in-process limits. No notebook was submitted. The staged v137 patch from the parent branch is a historical baseline patch for the initial admission tool. A fresh deployment-matched review is required for this branch’s expanded candidate.

## Evaluation

The paired synthetic benchmark uses exact OpenCode v2.6.7, same model and no mutation tools for both arms. It varies prompts, named agents and recovered context. It records rubric success, provider errors, CLI token counters, local wall time, peak RSS when available and owner interventions. The rubric covers repository change, multi-file debugging, dependency ordering, context recovery, self-correction, research planning and independent verification. These small text tasks do not establish production coding performance, phone resource usage or underlying model intelligence. If either arm encounters a transient 429, retain its attempt and restart the case on the same free alternate for both arms after the shared cooldown. Compare only completed same-model pairs. The benchmark stops on explicit free-quota exhaustion or when continuing would exceed its bounded window. Issue #19 is for bot-authored offline workflow receipts.

### Verified history and benchmark outcomes

- Source `db8d0be0e519ed9d8caa245dfe826a916aa9d404` passed 11 Python and 98 Node tests in [engineering CI](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51203581575). The [pinned review](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51203581456) passed. [Issue #19 bot receipt](https://github.com/ahmednabeelshah/vincent-ai/issues/19#issuecomment-7972672387).
- [Benchmark attempt 1](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51203581512/attempts/1) verified the pinned bootstrap, profile update and rollback, and byte-identical existing MCP and credential fixtures. DeepSeek returned HTTP 429 with a 3,716-second retry window. The benchmark stopped before attempting an alternate because the shared retry window exceeded its job budget. Zero pairs completed and no performance comparison is available. The scheduled follow-up ran after the retry window.
- [Benchmark attempt 2](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51203581512/attempts/2) reran the same pinned source `db8d0be0e519ed9d8caa245dfe826a916aa9d404`. The installer and OAuth fixtures passed, and the benchmark reported `HOLD_RATE_LIMIT`. DeepSeek Free returned HTTP 429 after 1.676 seconds with `Retry-After` of 3,792 seconds. The benchmark stopped at the first standard-arm request because the cooldown exceeded the job budget. Zero same-model pairs completed. No further retry was scheduled.

- Final implementation `70944d88a93dd439964bb47ddee57427e04ffe12` passed eight Python and 97 Node contracts in [engineering CI](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51148041615). The [pinned reviewed-research workflow](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51148041939) passed 12 frozen Python, 15 executor and 97 MCP tests on the same SHA. [Issue #19 bot receipt](https://github.com/ahmednabeelshah/vincent-ai/issues/19#issuecomment-7964495034).

- Initial [engineering CI](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51146357139) passed six Python tests and 96 Node tests. [Issue #19 bot receipt](https://github.com/ahmednabeelshah/vincent-ai/issues/19#issuecomment-7964250030).
- Follow-up [engineering CI](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51146907147) passed seven Python tests and 96 Node tests. [Issue #19 bot receipt](https://github.com/ahmednabeelshah/vincent-ai/issues/19#issuecomment-7964333129).
- Initial [benchmark](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51146357032) stopped on an HTTP 403 from the catalog with the default urllib identity. With an explicit client identity and JSON accept header, [the follow-up benchmark](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51146907041) reached OpenCode and stopped after the first provider error. The first standard-arm request lasted 1.426 s and peak CLI RSS was 365,004 KiB. No token usage or paired result was returned.
- [Instrumented benchmark](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51147686198) confirmed HTTP 429 on the first standard-arm DeepSeek request. It stopped after 1.324 s and 330,332 KiB peak RSS with zero paired results and no token receipt. These are failed-request resource observations. No model routing rankings or capability gains are established.
- [Notebook and result recovery CI](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51147686177) passed seven Python and 97 Node tests. [Pinned reviewed-research CI](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/51147686185) passed 12 frozen Python, 15 executor and 97 MCP tests. [Issue #19 bot receipt](https://github.com/ahmednabeelshah/vincent-ai/issues/19#issuecomment-7964447992).
- The initial and second pinned reviewed-research workflows hit the inherited Cloudflare ESM module issue when run without a preload. Tests on this branch now register the existing test shim before dynamically importing the Worker module. The pinned review workflow source does not change.

Related source recovered during planning includes [agentic repair pilot](https://github.com/ahmednabeelshah/vincent-ai/tree/research/agentic-self-correction-20261219), [autonomous scientist](https://github.com/ahmednabeelshah/vincent-ai/tree/research/vincent-autonomous-scientist), [adaptive fusion](https://github.com/ahmednabeelshah/vincent-ai/tree/research/adaptive-functional-fusion-20261216), [native gradient audit](https://github.com/ahmednabeelshah/vincent-ai/tree/research/native-gradient-audit-20261220), [CPU lane enrollment](https://github.com/ahmednabeelshah/vincent-ai/tree/research/cpu-lane-enrollment-20261222), [continuous operations](https://github.com/ahmednabeelshah/vincent-ai/tree/research/continuous-operations-v5-20261222) and the [existing main controller](https://github.com/ahmednabeelshah/vincent-ai/blob/68a57c976e06141279e8e841c6b4f0de2e94b572/docs/research/autonomous-controller.md). Their synthetic, private and production evidence does not attest this new workload.

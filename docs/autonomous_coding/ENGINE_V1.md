# Vincent Autonomous Coding Engine V1

**Status:** isolated research implementation; model selection pending CPU benchmark receipt.  
**Branch:** \`research/autonomous-coding-engine-v1-20261221\`

## Goal

Run coding tasks locally with public open-weight CPU models and no Claude/ChatGPT API dependency. The coding runtime is additive: it does not modify Vincent's native model, training controller, checkpoints, Qwen480 experiments, or existing semantic-memory subsystem.

## Framework choice

V1 uses **Aider CLI** as the code-editing agent framework. Aider provides repository-aware editing, git integration, and support for local model providers. It is simpler to operate on a small CPU host than deploying a complete agent control plane. Source: [Aider](https://github.com/Aider-AI/aider).

**OpenHands Software Agent SDK** was evaluated as the broader alternative. It provides typed tools, conversations, event-sourced state, local/remote workspaces, and an agent server. It is a good future option if Vincent needs multi-agent orchestration or a remote sandbox control plane, but V1 deliberately avoids adding that operational footprint before a local model passes the coding benchmark. Source: [OpenHands Software Agent SDK](https://github.com/OpenHands/software-agent-sdk).

Ollama supplies the local CPU inference endpoint; its official Linux installation supports selecting a specific release. V1 pins runtime version 0.40.21 in the benchmark workflow and disables cloud inference. Source: [Ollama Linux docs](https://docs.ollama.com/linux).

## Components

| Component | Implementation | Responsibility |
|---|---|---|
| Agent/edit loop | Aider CLI | Understand task, inspect repo, propose and apply code edits |
| Local inference | Ollama HTTP API | CPU-only local model execution |
| Candidate models | Qwen2.5-Coder 3B and 7B | Small CPU-compatible candidates; selection awaits measured results |
| Workspace isolation | Git worktree | Separate feature branch and disposable coding workspace |
| Debug/self-correction | Vincent engine loop | Run independent tests, feed failure output back to Aider, bounded repair cycles |
| Persistent memory | SQLite journal | Store short task summary, branch, commit, changed paths and verification outcome |
| GitHub integration | Git + GitHub CLI | Optional push and draft PR; never auto-merge |
| Independent verification | Test command + \`git diff --check\` | Verify changes outside the model's own claims |

## Install and run

Requirements: Python 3.11+, Git, Aider dependencies, and a local Ollama CPU server.

\`\`\`bash
python -m pip install -r requirements-autonomous-coding.txt
OLLAMA_NO_CLOUD=1 OLLAMA_HOST=127.0.0.1:11434 ollama serve
ollama pull qwen2.5-coder:3b
\`\`\`

From a clean, non-main feature/research branch:

\`\`\`bash
python -m vincent.autonomous_coding.cli \\
  --repo . \\
  --model ollama_chat/qwen2.5-coder:3b \\
  --task "Fix the parser edge case and add the implementation change" \\
  --test-cmd "python -m pytest -q"
\`\`\`

The engine creates a separate branch under \`vincent/agent/\`, keeps the worktree outside the source checkout, and commits only after independent tests and diff checks pass. To push that branch and create a **draft** PR, pass \`--publish\` with GitHub CLI authentication configured. Publishing is never implicit. The model process does not receive GitHub tokens.

## Guardrails

- Refuses to start from \`main\` or \`master\`, or from a dirty source checkout.
- Keeps edits out of Qwen480, checkpoints, weights, existing Vincent agents/memory/security/training/serving, V9B resource admission, dataset, and workflow paths.
- Existing test files are immutable by default; \`--allow-test-edits\` is an explicit override.
- Uses a separate worktree and bounded Aider/test timeouts.
- Runs tests independently and retries with actual failure output; commits only after a passing test run and \`git diff --check\`.
- GitHub writes require explicit \`--publish\`; the PR is draft and never auto-merged.
- Persistent memory excludes raw prompts, model transcripts, source contents, and credentials.
- Local test execution is still execution of repository code. Use a disposable host/container for untrusted repositories; V1 does not claim a full OS sandbox around arbitrary project test suites.

## CPU benchmark

Workflow: \`.github/workflows/autonomous-coding-engine-v1.yml\`.

Candidates: \`qwen2.5-coder:3b\`, \`qwen2.5-coder:7b\`. The benchmark records Ollama version, model digest/size, decode tokens/s, load time, runner capacity, per-task wall time, test outcome, changed paths, and error output. Tasks cover a bug fix, a small feature, and a multi-file package/export change. A model wins by the number of independently passing tasks; decode speed breaks ties. If neither candidate passes any task, no winner is selected.

The benchmark is intentionally bounded and runs only on a standard GitHub-hosted CPU runner after a RAM/disk preflight. No GPU, paid runner, cloud model, private Vincent checkpoint, or production deployment is used. Benchmark receipts are sanitized and uploaded as short-retention artifacts.

## Verified versus pending

**Implemented in source:** Aider adapter, isolated worktree flow, protected-path checks, immutable-existing-test default, bounded test-feedback repair loop, SQLite run journal, optional draft-PR publishing, unit tests, and CPU benchmark workflow.

**Not yet verified:** CI execution of the new unit tests, Ollama model downloads, actual tokens/s, end-to-end Aider edits, model task accuracy, and the winning candidate. Do not call V1 operational or claim Claude/ChatGPT replacement until the benchmark run succeeds and a real coding task passes on the selected local model.

## Preservation invariants

No change to original Qwen480 research or assets, BF16 native checkpoint precision, 617,426,443 semantic coefficients, 27 neural banks, 56 expansion blocks, existing dataset candidates, the additive 360-row original dataset, native training state, production, or Vercel deployment configuration.

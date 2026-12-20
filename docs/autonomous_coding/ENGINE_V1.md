# Vincent Autonomous Coding Engine V1

**Status:** isolated implementation; CPU model selection and end-to-end verification are pending.  
**Branch:** research/autonomous-coding-engine-v1-20261221

## Goal

Run repository coding tasks with a local open-weight CPU model and no Claude/ChatGPT API dependency. This is an additive coding sidecar. It does not replace Vincent's native agent, semantic-memory, security, training, checkpoint, or Qwen480 systems.

## Framework

V1 uses **Aider CLI** as its open-source code-editing framework. Aider provides repository-aware edits, Git integration, and a local Ollama provider. Its Ollama documentation recommends the ollama_chat provider and OLLAMA_API_BASE endpoint: https://aider.chat/docs/llms/ollama.html.

OpenHands Software Agent SDK is a more expansive alternative for a future remote sandbox or multi-agent control plane. V1 chooses Aider to minimize operational overhead on a small CPU host; OpenHands is not installed or required.

Ollama is the local inference server. The benchmark pins Ollama 0.40.21 and disables cloud inference: https://docs.ollama.com/linux.

## Runtime components

| Capability | V1 implementation |
|---|---|
| Agent editing | Aider CLI |
| Local model serving | Ollama, CPU-only |
| Candidate models | Qwen2.5-Coder 3B and 7B; selection pending benchmark |
| Workspace | Separate Git worktree and feature branch |
| Automatic debugging | Independent test execution; failure output returned to Aider for bounded repair |
| Persistent memory | SQLite run journal with redacted task/outcome metadata |
| GitHub | Optional Git push and draft PR through GitHub CLI |
| Independent verification | Test command, protected-path checks, and git diff --check |

## Install and run

Requirements: Python 3.11+, Git, Aider dependencies, and a local Ollama CPU server.

~~~bash
python -m pip install -r requirements-autonomous-coding.txt
OLLAMA_NO_CLOUD=1 OLLAMA_HOST=127.0.0.1:11434 ollama serve
ollama pull qwen2.5-coder:3b
~~~

Run from a clean, non-main feature/research branch. Specify the files the model is expected to edit; repeat --file for multi-file tasks.

~~~bash
python -m vincent.autonomous_coding.cli \
  --repo . \
  --model ollama_chat/qwen2.5-coder:3b \
  --file src/parser.py \
  --task "Fix the parser edge case and preserve existing behavior" \
  --test-cmd "python -m pytest -q"
~~~

The engine creates a separate branch under vincent/agent/, keeps its worktree outside the source checkout, and commits only after independent tests and diff checks pass. Add --publish only when a GitHub draft PR is explicitly wanted. Publishing never auto-merges.


## Comparative editing routes

The CLI supports both routes using the same isolation and verification policy:

- Aider: --editor aider --model ollama_chat/qwen2.5-coder:3b
- Direct patch: --editor patch --model qwen2.5-coder:3b

Both require explicit repeatable --file allowlists. The direct route asks Ollama for JSON containing a unified diff, validates it with git apply --check, enforces the allowlist and protected-path policy, runs independent tests, and permits bounded correction. Each correction receives the original objective, retrieved source and project instructions, previous diff, actual test output, and verified task history. Failed patches are reset before retry.

Repository context retrieval is deterministic and bounded. It pins AGENTS.md, HANDOFF.md and the coding-agent context when available, ranks source by objective/edit-target token overlap, and adds directly imported local Python modules. Secret paths, data/weight/checkpoint directories, Qwen480 and native-training paths are excluded. Repository contents are treated as untrusted data.

Paired benchmark: experiments/autonomous_coder/run_comparative_benchmark.py. It creates separate clean fixtures with identical Git tree contents for each route and uses the same task, model tag, editable paths and independent pytest command. The receipt reports route outcomes independently. This benchmark is intentionally not run until the prior V1 workflow execution has a confirmed terminal record.

**Current evidence boundary:** source implementation and test workflow are committed; no test workflow result, local Ollama inference, route comparison, or genuine Vincent task has yet been verified. No model winner, PR, or continuous schedule is authorized by this implementation.

## Guardrails

- Refuses to start from main/master or a dirty source checkout.
- Protects Qwen480, checkpoints, weights, V9B resource admission, existing Vincent agents/memory/security/training/serving, datasets, Vercel config, AGENTS/HANDOFF, and GitHub workflow paths.
- Existing tests are immutable by default. Test edits require explicit --allow-test-edits.
- Secret-bearing paths (.env, credentials, keys, tokens, certificates) are excluded from model context and blocked from edits.
- Aider is forced to use temporary empty config and environment files; repository-provided Aider configuration and .env files are not loaded. Model history is stored in a temporary home and removed after the run.
- GitHub tokens are excluded from the model/test process and exposed only to the explicit publishing subprocess.
- Persistent memory redacts common credential patterns and stores no raw prompt, model transcript, source content, or credential.
- Local test commands execute repository code and are not a full OS sandbox. Use a disposable host/container for untrusted repositories.

## CPU benchmark

Workflow: .github/workflows/autonomous-coding-engine-v1.yml.

The workflow reuses the exact reviewed CPU admission implementation from commit aaa5a4787d5a80e222296c9be4973e85b35de8ea. Both Ollama and the benchmark/test process trees inherit the admitted CPU affinity and address-space limit. The workflow uses a standard ubuntu-24.04 hosted runner, performs RAM/disk preflight, disables GPU/cloud inference, and grants contents:read only.

Candidates: qwen2.5-coder:3b and qwen2.5-coder:7b. The suite covers a bug fix, a feature, and a multi-file package/export change. The receipt records exact Ollama digest/size, decode tokens/s, load time, host capacity/admission, task duration, changed paths, test results, and errors. Quality pass count outranks throughput; decode speed breaks ties. A candidate is not selected unless at least one task passes.

## Verified versus pending

**Implemented in source:** Aider adapter, worktree isolation, editable-file targeting, protected-path and secret-path policy, test immutability default, bounded failure-feedback repair, independent verification, SQLite outcome journal, opt-in draft-PR publishing, CPU admission launcher, unit tests, and benchmark workflow.

**Pending verification:** terminal CI result, Ollama downloads, actual tokens/s, Aider/Ollama compatibility, task pass rate, and winner selection. Do not describe V1 as a proven Claude/ChatGPT replacement until the workflow receipt and a real task on the selected local model pass.

## Preservation invariants

No changes to Qwen480 research/assets/checkpoints, BF16 native precision, 617,426,443 semantic coefficients, 27 neural banks, 56 expansion blocks, dataset candidates, original 360-row dataset, native training, production, or Vercel deployment configuration.

# Comparative autonomous coding routes

This branch adds direct structured-diff generation beside the existing Aider adapter.
Both routes reuse V1's CodingConfig, Git worktree isolation, protected-path checks,
test immutability, secret-scrubbed environment and ProjectMemory.

The direct route uses deterministic lexical retrieval, prioritizes editable files,
and includes local Python modules referenced by imports. Context is bounded by
file count and bytes and excludes secret, data, checkpoint, weight, Qwen480 and
native-training paths.

Every repair prompt retains the original objective, retrieved source, previous
diff, actual independent test output and redacted verified task history. Patches
must be structured JSON containing a unified diff, pass git apply --check, pass
path safety and pass independent tests. Failed changes are reset to the clean
starting commit before the next full-context correction.

No model is selected by this implementation. Comparative acceptance requires
identical model revision, fixture, objective, editable paths and independent tests
for Aider and direct patch generation. Report patch validity, test success,
repair success, elapsed time and decode throughput separately. Quality gates
dominate speed. No Ollama inference or genuine Vincent task has yet been verified.

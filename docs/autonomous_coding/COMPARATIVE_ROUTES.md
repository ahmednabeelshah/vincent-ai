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


## Recovered comparative decision and corrective validation

The original comparative run 50672092314 passed; selected Qwen2.5-Coder 7B + Aider (3/3, 5.0818 tok/s). 3B+Aider 1/3; both direct routes 0/3. Real task retry 50674295242 failed at Aider timeout with no edit or test. New unit CI 50707142565 passed 17 tests; corrected real task 50707142466 is IN_PROGRESS, no real-task success or PR claim. The earlier 'no model selected' paragraph above is historical. See OPERATIONAL_CONTINUATION_20261221.md. Do not rerun the benchmark.

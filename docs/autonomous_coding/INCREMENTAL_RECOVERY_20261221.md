# Incremental Aider recovery after run 50707142466

## Confirmed failure
The artifact 17399355942 was downloaded and checked against the exact SHA-256 in the run metadata. It reports Aider timeout at 480.116 seconds (whole step 482.16), original 20,262-byte editable file, 2,944 read-only bytes, no token reports, no changes or tests, no commit/PR. No underlying model-load, prefill, decoding, or adapter failure category is proven by that receipt. The former full-file route is not used for the selected real task.

## New execution path
1. A reviewed request defines two precise functions from the actual base commit and a new helper name. No model-discovered additional path is permitted.
2. Extract only the exact target function into disposable capsule.py. Aider 0.86.2 with selected Qwen2.5-Coder 7B edits it in whole-file format. No repository map, huge file, tests, project handoff, secrets, or production paths are sent to the model.
3. Local loopback relay validates actual model request and restricts generation to 4096 context tokens and at most 600 output tokens with CPU-only option. Each edit has at most a 155-second deadline; aggregate remains 600 seconds. Timer reserves independent verification, no blindly extended monolithic timeout. Telemetry records numeric HTTP, prompt/prefill/generation and model-load data when provided by Ollama.
4. Validate capsule with AST structural constraints; splice into original exact source span; scope/path/diff checks; independent stage regression with the trusted test selector. Failed candidate is reverted, test feedback limited to relevant summary, and accepted prior changes remain.
5. Atomically retain accepted source patch (separate public-source repair checkpoint artifact, not prompt/transcript memory) and task journal. Resume requires exact base, plan/model/task digest, patch hash, approved paths and contiguous completed-stage prefix; reapply in new worktree and rerun completed-stage checks. No automatic rerun; artifact files expire after seven days unless separately retained by an approved host.
6. Full existing tests and all six externally authored real regression cases must pass, then independent verification of the verified commit, exact changed-file allowlist and diff, before draft PR creation. No automatic merge.
7. Hold on timeout or failure, with accepted checkpoint and stage-specific evidence. A passing mocked deterministic test is not an actual Qwen edit.

## Verification
- Source: 29a0d32fbefa7674243c7b95ee289ed922e96c88; unit run 50709236651: 20 passed. Comparator skipped.
- Single new actual model task run 50709338470, job 156476025965, source 77fce3a90524e07ec522b3a9fc855a6172343c0c: in progress at handoff. Do not start another run.
- If terminal success, inspect artifact, numeric generation evidence, both completed stages, independent verification and draft PR exact commit; if only publishing fails, reconcile verified pushed branch and use draft-only connector, avoiding duplicate generation. If failure, inspect stage journal and accepted patch before proposing a distinct remediation.
- Persistent host/controller/scheduler remain held. No GPU, paid compute, native mutation, Qwen480 research or main/production changes.

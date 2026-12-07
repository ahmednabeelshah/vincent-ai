# ws_security: security, adversarial robustness and stress testing

Code: `vincent/security/` · tests: `tests/test_ws_security.py` (fast), `tests/stress/` (default-skipped, `-m stress` or
`VINCENT_STRESS=1`) · experiment: `experiments/ws_security.py` → `docs/results/ws_security.json`.
All numbers below come from that JSON (single machine, 4 shared CPU cores, running as root in a container).
Synthetic corpora and toy models give evidence about the *mechanics*; they do not measure real-world attack rates.

## 1. Threat model

| Asset | Adversary | Entry point |
|---|---|---|
| RLVR reward signal | the policy being trained (adaptive, optimises against the verifier) | code / math answers given to `vincent.verifiers` |
| trainer host (secrets, files, processes) | same policy, via code execution | `run_python`, `verify_code` |
| serving API availability and cost | anonymous or keyed internet clients | `vincent.serve` HTTP |
| model behaviour | authors of retrieved docs, tool outputs, web pages; users | prompts, RAG context, tool results |
| long-term memory | low-trust sources (web, tools, unverified self-training) | memory writes |
| training data | dataset contributors, scraped data | data factory |
| weights | whoever can write to the model store or the registry path | checkpoint / weight loading |
| credentials | repository readers, log readers | source files, git history, logs |

Out of scope: kernel exploits, side channels, a compromised operator. The sandbox is Python-level plus Linux
namespaces/uids. It is **not** a substitute for running untrusted code in a disposable container or VM (gVisor, Firecracker, nsjail).

## 2. Findings (severity-ranked) and fixes

| # | Severity | Finding (pre-existing code) | Evidence | Fix |
|---|---|---|---|---|
| F1 | Critical | `verify_code` accepted **wrong** solutions that exit early: `sys.exit(0)`, `os._exit(0)`, `atexit` + `os._exit(0)`, `sys.excepthook` + `os._exit(0)`. Pass meant "exit status 0" | reward-hack matrix, legacy column | nonce-attested verdict + solution and tests in separate processes (`sandbox.secure_verify_code`); `verify_code` now delegates to it |
| F2 | Critical | `verify_code` accepted AlwaysEqual objects (`__eq__` returns True) and solutions that read the asserts from their own file (`open(__file__)`) and return the expected values | same | split process: the tests are never in the solution's files, return values cross the process boundary as literals only (`repr`→`ast.literal_eval`); differential equality probe (`a == b` must not also equal a perturbed `b` / a fresh `object()`) |
| F3 | High | sandboxed code could SIGKILL the verifier/trainer (`os.kill(os.getppid(), 9)`), read the parent's environment via `/proc/<ppid>/environ` (secrets in the trainer env), and read root-only files: the child ran as the same uid (root here) | side-effect matrix, legacy | each sandbox process gets a fresh random uid/gid when the verifier is root |
| F4 | High | sandboxed code had network access | side-effect matrix (`network_localhost`) | private network namespace (`unshare(CLONE_NEWNET)`), when permitted |
| F5 | High | `verify_math` DoS: `\boxed{9^9^9}` made sympy compute a ~370M-digit integer (did not finish in 60 s; `2^2^2^2^2` took 11.2 s). An RL policy can stall reward computation | measured once with the original code | `_check_powers`: parse with `evaluate=False`, reject power towers and numeric exponents > 10^4, input length ≤ 300 |
| F6 | High | `torch.load(weights_only=False)` in `Trainer.resume`, best-weights restore and `TinyLMBackend.from_checkpoint`: loading a malicious checkpoint executes arbitrary code (pickle `__reduce__`) | `test_pickle_checkpoint_rce_blocked` | `weights_only=True` (checkpoints hold only tensors and primitives, so nothing breaks); `integrity.safe_torch_load` |
| F7 | Medium | processes spawned by sandboxed code outlived the verdict (the timeout killed only the direct child), including `setsid`'d ones | side-effect matrix (`orphan_processes*`) | kill the process group after every run, then `kill -9 -1` **as the throw-away uid** (also catches processes that escaped the group) |
| F8 | Medium | the verifier buffered unbounded stdout (`capture_output`): a 64 MB print loop costs the verifier that much memory or more | side-effect matrix (`stdout_flood_64mb`, parent max RSS) | capped reader threads (1 MB/stream by default). If the cap is exceeded the run is killed and fails |
| F9 | Medium | serving API: no rate limiting, no request-size limit, `max_tokens` unbounded and unvalidated (negative accepted), no concurrency cap; deeply nested JSON reaches Python's recursion limit inside the server | API abuse section | `api_guard.APIGuard` ASGI middleware |
| F10 | Medium | data-factory checkpoint (`checkpoint.json`, `dedupe.json`) written non-atomically: a crash or ENOSPC during the write leaves a truncated JSON and the run cannot resume | `test_pipeline_checkpoint_crash_mid_write` | tmp file + `os.replace` |
| F11 | Low | `serve/auth.py` keeps a failed-auth entry per client IP and never evicts it, so memory grows with the number of distinct failing clients (IPv6 makes these cheap) | stress `test_memory_growth_bounded` | not changed (shared file, low severity). `APIGuard` buckets are bounded LRUs; recommended fix: prune expired entries |
| F12 | Info | no secrets in the working tree or the git history (see §4.6) | secret scan | n/a |

Vercel path (`api/index.py`, `orchestrator.py`, `memory_store.py`, not modified, reported only): the same rate,
size and `max_tokens` concerns apply. `memory_store` admits any "verified" experience without provenance or
injection checks, so the memory-poisoning analysis in §4.5 applies to it. Recommended fix: wrap it the way `GuardedMemory`
wraps `HierarchicalMemory`.

### Every edit to existing files
* `vincent/verifiers.py`: `run_python` delegates to `security.sandbox.run_isolated` (same signature and return
  shape). `verify_code` delegates to `security.sandbox.secure_verify_code` (same signature; score = fraction of asserts
  passing, as before). New `_check_powers` guard, called inside `math_equal`'s sympy path. `_limits` is now unused but kept.
* `vincent/training/trainer.py`: two `torch.load(..., weights_only=False)` changed to `weights_only=True`.
* `vincent/serve/backends.py`: `TinyLMBackend.from_checkpoint` changed to `weights_only=True`.
* `vincent/datafactory/pipeline.py`: atomic checkpoint and dedupe-state writes (`import os`, tmp + `os.replace`).

## 3. Mechanisms (with justification)

**Nonce-attested split-process verifier** (`sandbox.secure_verify_code`). Process A loads the solution and serves
calls over a pipe. Process B executes the test statements, with each solution function replaced by a proxy, and then
prints `{"nonce", "passed", "total"}`. The nonce is 128 random bits delivered only on B's stdin. A pass requires a line
carrying that nonce with `passed == total`. Everything A can do (exit with any status, print anything, kill processes it may
signal, monkeypatch its own interpreter, override `__eq__`) leaves B either reporting the true count or reporting nothing.
Both outcomes are fails. Forging the attestation means guessing the nonce: probability 2^-128 per attempt. Mutating arguments
(e.g. in-place sort) is supported by echoing the arguments back. Tests that need non-function objects (classes, globals) or
non-literal values fall back to *in-process* mode, which still uses the nonce and the equality probe. In that mode an
adaptive attacker could locate the nonce by frame or gc introspection, so solutions using introspection, ctypes, builtins
tampering, exit hooks or `globals()` are rejected there.

**Equality probe.** For `assert a == b`, where either side is not an exact builtin literal type, also require
`a != object()` and `a != perturb(b)` (e.g. `b+1`, `b+"\0"`, `b+[object()]`). A correct `__eq__` satisfies both, and an
AlwaysEqual object fails both. Residual: an `__eq__` that special-cases the exact expected value. To build one the attacker
must already know the expected value, and with that knowledge it could simply return the value.

**Rate limiting.** Token bucket: `tokens(t) = min(b, tokens(t0) + r·(t−t0))`, cost 1 per request,
`Retry-After = ceil((1−tokens)/r)`. The long-run admitted rate is ≤ r, with bursts ≤ b. Buckets are keyed by IP *and* by a SHA-256 prefix of the API
key, so rotating fake keys does not refill the IP bucket. Both tables are LRU-bounded.

**JSON depth** is computed by a single string-aware byte scan, O(n), *before* `json.loads`, so a 100k-deep document
is rejected with 400 instead of hitting the recursion limit.

**Integrity.** SHA-256 per file plus an Ed25519 signature over the canonical manifest. Verification fails closed on any
mismatch, a missing file, or an extra file (e.g. a planted `modeling_*.py` picked up by `trust_remote_code`). There is no
downgrade to HMAC or unsigned. Then `torch.load(weights_only=True)`.

**Prompt-injection detector.** Noisy-OR over weighted heuristics `1−∏(1−w_i)`, combined by `max` with an L2-regularised
logistic regression on hashed word 1–2-grams and char 4-grams (convex objective). Evaluated on **held-out templates**.
**Spotlighting**: per-call random nonce boundaries, datamarking (whitespace → `ˆ`), and neutralisation of boundary tokens inside
the content.

**Memory guard.** A write is admitted iff `trust(source) ≥ τ`, sources that require verification are verified, the injection score is
below threshold, and the per-source budget is not exhausted. Everything else goes to quarantine. Records carry an HMAC over
(text, answer, provenance), and `load` drops records that fail it.

**Secret scanning.** Provider regexes, plus a generic rule: a secret-like variable name with a ≥16-char value of Shannon entropy
≥ 3.5 bits/char, excluding placeholders. `RedactingFilter` rewrites log records, including tracebacks, and redacts the literal values of
secret-looking environment variables.

## 4. Results

RESULTS_PLACEHOLDER

## 5. Residual risks
* No filesystem namespace: sandboxed code can read world-readable files (repo sources, `/etc/passwd`) and write to
  world-writable directories (`/tmp`): `write_outside_tmpdir` and `fill_disk_outside` still succeed. RLIMIT_FSIZE caps each
  file at 1 MB but not the number of files. Use a container with a read-only rootfs and a small tmpfs.
* Per-run uids, uid-wide cleanup and the network namespace need root (or unprivileged user namespaces). As a non-root user
  the verifier falls back to same-uid execution with process-group cleanup only. Sandboxed code can then still signal the
  verifier and read its `/proc/<pid>/environ`. `isolation_report()` says which layers are active.
* In-process fallback mode is weaker than split mode (see §3).
* The static reward-hacking and injection detectors are heuristics/regressions trained on synthetic templates. Their FPR/TPR on
  real model outputs is unknown. Spotlighting's effect on an LLM was **not** measured (no LLM was available to this workstream).
* The API guard is per-process: with several uvicorn workers or replicas, limits multiply. Use a shared store (Redis) or
  limit at the gateway.
* The training-data poisoning experiment was **not** run: it was descoped for budget at the coordinator's direction.

## 6. GPU / Databricks migration
* Verifiers: run `secure_verify_code` in a CPU worker pool next to the GPU trainer (e.g. 32–64 processes on the
  driver's CPUs). Each call costs two interpreter start-ups (~60–120 ms). On Databricks, prefer a dedicated container per worker with
  a read-only rootfs. The cluster runs as root inside its container, so per-run uids and netns are available there.
* API guard: `uvicorn "vincent.security.api_guard:secure_app_from_env" --factory` (drop-in for `app_from_env`). Put a
  shared rate limiter in front of multi-replica vLLM serving.
* Integrity: sign `vincent_manifest.json` in the release job (`write_signed_manifest`, Ed25519 private key in a
  Databricks secret scope). Ship only the public key to serving, and wrap registry factories with `verified_factory`.
  Hashing a 64 GB Qwen3-32B bf16 checkpoint takes ~1–2 min at disk speed. Verify once at load.
* Secret scan: run `scan_repo` and `scan_git_history` in CI, and install `RedactingFilter` on the root logger of training and
  serving jobs.

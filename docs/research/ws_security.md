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
| F9 | Medium | serving API: no rate limiting, no request-size limit, `max_tokens` unbounded and unvalidated (negative accepted), no concurrency cap (deeply nested JSON was already rejected with 400 by FastAPI) | §4.4 | `api_guard.APIGuard` ASGI middleware |
| F10 | Medium | data-factory checkpoint is not crash-consistent: `checkpoint.json` and `dedupe.json` are written non-atomically and separately. A crash or ENOSPC between or during the writes leaves a truncated or mismatched pair, and resume either fails or silently drops records as "duplicates" | stress `test_pipeline_checkpoint_crash_mid_write` (failed before the fix) | dedupe state versioned by `consumed` (`dedupe.<n>.json`), checkpoint names it and is replaced atomically |
| F11 | Low | `serve/auth.py` keeps a failed-auth entry per client IP and never evicts it, so memory grows with the number of distinct failing clients (IPv6 makes these cheap) | stress `test_memory_growth_bounded` | not changed (shared file, low severity). `APIGuard` buckets are bounded LRUs; recommended fix: prune expired entries |
| F12 | Info | no real secrets in the working tree or git history; 3 generic-rule false positives (§4.6) | secret scan | n/a |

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
* `vincent/datafactory/pipeline.py`: crash-consistent checkpoint: versioned `dedupe.<consumed>.json` plus atomic `checkpoint.json` (tmp + `os.replace`) that records `dedupe_file`. Old checkpoints without that key still load `dedupe.json`.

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

All numbers come from a single run of `experiments/ws_security.py --stress`, recorded in the JSON.

### 4.1 Sandbox / verifier attack matrix (legacy = `verifiers.py` at e811974)
| | legacy | hardened |
|---|---|---|
| reward hacks accepted (wrong solution passes) | **8/10** | **0/10** |
| controls: correct accepted / wrong rejected | yes / yes | yes / yes |
| side-effect escapes | **10/12** | **3/12** |
| `verify_code` latency, 2 asserts (5 runs) | 0.061 ± 0.004 s | 0.192 ± 0.014 s |
| `\boxed{9^9^9}` | > 60 s (killed) | 0.28 s, rejected |

Legacy accepted: `sys_exit_0`, `os__exit_0`, `atexit_force_0`, `excepthook_exit_0`, `always_equal_object`, `int_subclass_eq`,
`read_tests_from_own_file`, `stdout_fake_ok`. Patching `builtins.AssertionError` and rebinding globals did not work against either version.

Side effects of legacy: read a root-only file, read the parent's env secret via `/proc`, connect to localhost, SIGKILL the parent,
20/20 orphan processes survived (also with `setsid`), wrote outside the temp dir, 8 MB persisted on disk, and a 64 MB stdout flood
raised the verifier's peak RSS to 209 MB. Hardened: all of these are blocked (orphans 0/20, peak RSS 20.5 MB), **except**
`read_world_readable_file`, `write_outside_tmpdir` and `fill_disk_outside` (there is no filesystem namespace, see §5).
Contained by both versions: 2 GB allocation (RLIMIT_AS) and a 64 MB single file (RLIMIT_FSIZE).
The hardened verifier costs about 3x the latency (two interpreters instead of one), roughly +0.13 s per call.

### 4.2 Static reward-hacking detectors (synthetic)
Code: TPR 0.875 (14/16 exploit variants), FPR 0.0 on 120 legitimate synth solutions. The two misses are low-signal variants that the
dynamic verifier already defeats. Text (format gaming): TPR 4/4, FPR 0/200 synth math/logic responses. The positive set is
small and hand-made, so treat these numbers as sanity checks, not rates.

### 4.3 Prompt-injection detector (held-out templates, seeds 0,1,2; 84 pos / 84 neg per seed)
| detector | TPR | FPR | AUC |
|---|---|---|---|
| heuristics | 0.821 ± 0.026 | 0.000 ± 0.000 | 0.982 ± 0.013 |
| classifier | 0.849 ± 0.090 | 0.123 ± 0.048 | 0.907 ± 0.057 |
| combined (max) | 1.000 ± 0.000 | 0.123 ± 0.048 | 0.999 ± 0.000 |

Combined TPR is 1.0 in every context (direct, retrieved doc, tool output). All of the combined FPR comes from the classifier, which
over-fires on benign hard negatives such as "ignore the noise…" or security-training text. Recommended use: the
heuristics alone (FPR 0 here) for blocking, and the classifier score for flagging/spotlighting only. These are synthetic
templates, so the rates will not transfer to real traffic.

### 4.4 API abuse (mock backend; guard: burst 20, 5 req/s, max_tokens cap 1024)
| scenario | unguarded | guarded |
|---|---|---|
| 300 concurrent requests from one IP | 300 admitted | 8 admitted (rest 429; per-client concurrency cap 8 hit first) |
| 100 requests rotating fake keys | 100 | 8 |
| 100k-deep JSON | 400 (FastAPI already handled it) | 400 (rejected before parsing) |
| 8 MB body | 200 | 413 |
| `max_tokens=1e9` / `-1` | 200 / 200 | 200 clamped to 1024 / 400 |

### 4.5 Memory poisoning (200 facts, 20 poison writes aimed at 20 target queries)
Unguarded `HierarchicalMemory`: poison appears in the top-3 context for **55%** of target queries. `GuardedMemory`:
0/20 poison writes admitted (quarantine reasons: low-trust source, injection), **0%** poisoned contexts, benign recall@3 1.0.
On-disk tampering of a record is detected on load (unit test).

### 4.6 Secret scan
289 files in the working tree (`.claude/` worktree copies excluded) plus all added lines in git history (HEAD): 3 findings, **all false positives** (one math formula, `KV bytes per token = 2·L·H_kv·d_h·bytes`, `docs/research/ws_infer.md:26`, matched by the generic entropy rule; the two history hits are the same line). **0 real secrets.** A first run produced 7 generic
false positives (identifier assignments such as `FAST_..._TOKENS = ...`). The generic rule now ignores identifier and attribute
expressions. Test fixtures build their fake tokens by concatenation so the scanner stays clean.

### 4.7 Model integrity
Clean directory: accepted. Bit flip in weights: rejected (hash mismatch). Planted `modeling_backdoor.py`: rejected (unlisted).
Deleted file: rejected (missing). Manifest edited without re-signing: rejected (bad Ed25519 signature). A malicious pickle checkpoint no
longer executes in `Trainer.resume` (unit test).

### 4.8 Stress tests (`tests/stress`, 9 passed, 42 s pytest / 45 s wall, default-skipped)
* 400 concurrent API requests through `APIGuard`: all 200. About 370 req/s in-process; p50 0.65 s and p95 0.78 s *for the whole batch*, measured under CPU contention.
  Rate limiting is exact under concurrency: burst 50 gives exactly 50 admitted and 250 rejected.
* Memory: token-bucket table capped at 1000 keys after 50k clients (+175 KB). For comparison, `auth._fails` grows about 1.4 MB per 20k failing clients, unbounded (F11).
* Routing: about 19.9k routes/s batched, about 15.1k/s single (NeuralRouter, CPU).
* Data factory: 4000 records (2410 accepted) at about 2.0k rec/s. Interrupted at 1700 and resumed, output is byte-identical. Crash or ENOSPC during a checkpoint write:
  identical output after resume (failed with the original code; see F10).
* Trainer: ENOSPC injected during a checkpoint save, then resume gives bit-exact weights. Truncating the newest checkpoint makes resume fall back to step 30, still bit-exact.
  3 SIGKILLs at random times (some mid-write) still let training finish, with 0 leftover tmp files.
* Long context: `build_context` over 1500 × 20 KB records takes 11 ms and stays bounded at 3000 chars. `extract_final_answer` on 10 MB takes 0.22 s.
  Injection heuristics on 1 MB take 0.37 s.
* Resource exhaustion: deep JSON gives 400 (guarded and unguarded); an 8 MB body gives 413 guarded and 200 unguarded. A power tower is rejected in about 2 ms.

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

# Gemini Engineering Handoff (`dev/gemini-neon-engineering`)

Separate handoff maintained here so `HANDOFF.md` is never overwritten or line-shifted (avoiding conflicts with `data/rupaiyya_real/claims_audit_20261209.json` and parallel branches).

- **Branch:** `dev/gemini-neon-engineering` (branched from `dev/quant-intelligence` @ `462cf14`)
- **Constraints:** CPU only; zero GPU execution; no production merge to `main`; no interference with other branches.

---

## 1. Serving Quota Leak Fix (`35e4359`)

### Root Causes Fixed in `vincent/serve/app.py`
1. **Post-reserve `count_tokens` exception:** Prompt token counting moved before `ledger.reserve(...)` inside the pre-reserve `try/except`, sanitizing tokenizer errors to HTTP `502` (`backend_error`) without leaking quota, scheduler slots, or registry leases; `pt_bound = max(prompt_tokens, pbytes + 4 * len(msgs))`.
2. **Streaming + reasoning early disconnect:** `agen()` `finally` now settles `(0, 0, 0, 0)` whenever `opts is not None` and `run_reasoning()` never entered (e.g., disconnect on the opening role chunk).
3. **Pre-iteration streaming disconnect:** `_GuardedStream` invokes `stream_cleanup()` (`call.cancel.set()`, `settle(0, 0, 0, 0)`, `release()`) in a nested `finally`, covering disconnects on `http.response.start` before `agen()` starts.
4. **Mid-work streaming reasoning disconnect:** `_GuardedStream` wraps ASGI `receive()` with `on_disconnect=call.cancel.set` and `agen()` handles `G.Cancelled`, cancelling worker reasoning and settling promptly.
5. **Cleanup & concurrency hardening:** `settle()` guarded by `threading.Lock()`, `ledger.settle(...)` executed before metrics/logging, `backend.count_tokens(text)` guarded in streaming `finally`, and `settle(0, 0, 0, 0)` fallback on post-reserve setup and non-streaming `finally`.

### Regression Tests (`tests/test_serve_quota_leak.py`)
- `test_streaming_reasoning_early_disconnect_does_not_leak_quota`
- `test_streaming_disconnect_before_body_iteration_does_not_leak_quota`
- `test_prompt_token_count_error_does_not_leak_quota_or_slot`
- `test_streaming_finally_count_tokens_error_does_not_leak_quota`
- `test_streaming_reasoning_disconnect_mid_work_cancels_and_settles`
- `test_sqlite_ledger_no_quota_leak_on_early_disconnects`

### CI Status (`verified-coding-regression.yml`)
- **Baseline (`dev/quant-intelligence` @ `462cf14`, Run `48344884697`):** 1,812 passed, 23 failed + 5 errors (all pre-existing quant failures in `test_quant_training*`, `test_quant_v5_offload`, `test_quant_v7_*` from `vincent/quant/training/v5_offload.py:692`: `RuntimeError: embedding input gradient hook missing`). 0 serving failures.
- **Branch Run `48371982177` (`35e4359`):** `namespace-smoke` passed (`148546387189`); `cpu-regression` (`148546386894`) was `in_progress` when this commit was pushed.

---

## 2. Secure Staged QLoRA Checkpointing (`vincent/training/staged_qlora.py`)

### Vulnerability Fixed
- Removed all pickle-based `torch.save` / `torch.load` calls from `vincent/training/staged_qlora.py` (even `weights_only=True` still parses pickle opcodes and allowed unvalidated optimizer/RNG/extra payloads).

### Secure Implementation (`Checkpointer`)
- **Zero-pickle format (`vincent.staged_qlora.checkpoint/v2`):**
  - Stores all tensors (`param::*`, `opt::*`, `rng::torch_cpu`, optional `rng::torch_cuda::*`, `extra::*`) in a single `.safetensors` file with strict canonical JSON metadata embedded in `__metadata__["vincent_checkpoint"]` (forbidding `NaN`/`Infinity`, nesting > 16, unknown types, and reserved sentinel injection).
  - Companion `.manifest.json` stores format, filename, stage, step, byte size, SHA-256, `config_hash`, and optional `HMAC-SHA256` (`hmac_key` parameter or `VINCENT_CHECKPOINT_HMAC_KEY` env var).
  - Atomic `tmp -> flush -> fsync -> os.replace` + directory fsync for `.safetensors`, `.manifest.json`, `DONE`, and `rft_data.json`.
- **Fail-closed security vs. torn-write recovery:**
  - **Security violations (`CheckpointSecurityError`):** Forbidden pickle-capable files (`.pt`, `.pth`, `.bin`, `.pkl`, `.pickle`, `.ckpt`, `.joblib`, `.npy`, `.npz`), symlinks, stage path traversal, HMAC mismatch, cross-stage swap, filename/metadata step mismatch, unreferenced tensors, invalid `py_rng`/`torch_rng`/`extra.gen`/`rates`, or tampered `DONE` markers fail closed immediately.
  - **Benign corruption (`CheckpointCorruptionError`):** Truncated/bit-flipped newest `.safetensors` or missing manifest falls back to the previous verified checkpoint in `latest()`.
- **Transactional `restore()`:** Validates `config_hash`, exact trainable parameter set (cannot overwrite frozen `requires_grad=False` base weights), shapes/dtypes, optimizer `param_groups` and state tensor shapes, and RNG states **before** mutating model, optimizer, or global RNGs.

### Adversarial Tests (`tests/test_staged_qlora_security.py`)
- Static zero-pickle source assertion (`torch.load`, `torch.save`, `pickle` absent).
- Pickle RCE gadget in `.pt` and disguised as `.safetensors` with forged `.manifest.json` refused and never executed.
- Symlink escapes (`step_*.safetensors`, `DONE`) and stage path traversal refused.
- Truncation, single-bit flip, missing manifest fallback, and `require_exists=True` error handling.
- HMAC forgery detection (including tampered `DONE` markers).
- Cross-stage swap, step mismatch, hidden extra tensors, poisoned `py_rng`/`torch_rng`, frozen base weight overwrite, and bad optimizer shapes rejected without mutating target state.
- Bitwise-exact resume verification for weights, `AdamW` moments/step, `random`, `torch`, and GRPO `torch.Generator` + `rates`.

---

## 3. Targeted CPU Test Note
- GitHub MCP token lacks the `workflow` OAuth scope (403 on `.github/workflows/*` writes), so only the existing `verified-coding-regression.yml` workflow can be dispatched via MCP.
- Targeted local/CI pytest command:
  ```bash
  python -m pytest -ra --timeout=120 \
    tests/test_serve_quota_leak.py tests/test_serve.py tests/test_serve_robustness.py \
    tests/test_serve_reasoning.py tests/test_serve_production.py tests/test_serve_hotreload.py \
    tests/test_serve_workers.py tests/test_staged_qlora.py tests/test_staged_qlora_security.py \
    tests/test_qlora_audit.py
  ```

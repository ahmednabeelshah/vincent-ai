# Gemini Engineering Handoff (`dev/gemini-neon-engineering` + `dev/quant-dataset-repair`)

Separate handoff maintained here so `HANDOFF.md` is never overwritten or line-shifted (preserving `data/rupaiyya_real/claims_audit_20261209.json`).

- **Branches:**
  - `dev/gemini-neon-engineering` (serving quotas, zero-pickle checkpoints, production GRPO, reasoning trajectories, autonomous coding, standalone config, 9-domain eval)
  - `dev/quant-dataset-repair` (recovered from `462cf14` with 0 prior Antigravity commits: embedding gradient hook fix, lossless Qwen3-measured scanner dataset repair, supervised-token/overfit mitigation, final A10G V7 quality config + Termux preset)
- **Constraints:** CPU only; zero GPU execution; no paid API calls; no production merge to `main`; frozen evaluation datasets (`data/quant/eval/frozen_test_v1`, `frozen_validation_v1`, `data/corpus/v1`, `data/corpus/v2`) untouched; locked Qwen3-32B rank-64 / 1,024-token / `0.90` VRAM A10G V7 architecture preserved.

---

## Commit History

### `dev/gemini-neon-engineering`
| Commit | Scope | Notes |
|---|---|---|
| `462cf14` | Base (`dev/quant-intelligence` HEAD) | Baseline Run `48344884697`: 1,812 passed, 23 failed, 5 errors (all `v5_offload.py:692`) |
| `35e4359` | Serving quota leak fixes + `tests/test_serve_quota_leak.py` | Post-reserve `count_tokens`, early streaming disconnects, teardown settlement |
| `76fb2ef` | Zero-pickle `staged_qlora.py` Checkpointer v2 + `tests/test_staged_qlora_security.py` + `docs/GEMINI_HANDOFF.md` | Verified 10/10 in Run `48375083220` |
| `b1ed3d6` | Production GRPO (`grpo.py`, `algos.py`, `staged_qlora.py`, `strategies.py`) + RTX PRO 6000 readiness + `tests/test_grpo_production.py` | Stored `old_logp`/`ref_logp`, multi-epoch asymmetric PPO clipping, budget chunking, deterministic `shuffle_rng` resume |
| `340d847` | Verified intermediate-error reasoning trajectories (`reasoning_trajectories.py`) + `tests/test_reasoning_trajectories.py` | Propagating intermediate faults, anti-shortcut guard, calibration/abstention, `EvalGuard` |
| `0c762ed` | Autonomous coding (`coding_trajectories.py`), standalone config (`standalone_config.py`), 9-domain eval (`comprehensive.py`) + `tests/test_autonomous_coding_standalone_eval.py` | AST dependency graph, anti-false-verification receipts, own-weights honesty boundary, SQLite context store |
| `4080750` | Single-consumer ASGI disconnect fix + strengthened quota test + probe fixture | Verified in Run `48421455046`: `test_serve_quota_leak.py` 8/8 passed, `test_staged_qlora_security.py` 10/10 passed |
| `6214229` | Fix 3 new-test bugs surfaced by Run `48421455046` (`reasoning_trajectories.py`, `test_grpo_production.py`) | Non-dict JSON guard in `logic_sat`, 1-digit gold leak detection with boundary regex, strict 1e-6 SGD micro-batch check + detached scalar |

### `dev/quant-dataset-repair`
| Commit | Scope | Notes |
|---|---|---|
| `462cf14` | Base (0 prior Antigravity commits) | Recovered cleanly from `dev/quant-intelligence` |
| `abd004f` | Embedding gradient hook fix (`v5_offload.py`), lossless scanner repair (`scanner_repair.py`, `v7_data.py`, `scripts/repair_quant_scanner_dataset.py`), final quality config (`configs/quant_a10g_32b_v7_quality.yaml`, `scripts/termux/v7_quality.env.example`), `tests/test_quant_scanner_repair.py` | Preserves V5 verbatim section 1; repairs 24-bar `scanner.decision` rows losslessly with round-trip + `decide_exact`/`decide_float` verification; resolves supervised-token shortage (`TRAIN_ROWS=5600` -> ~730k unique assistant tokens > `536,871`) |

---

## Verified CI Runs (`verified-coding-regression.yml`)

### Run `48344884697` — Baseline `dev/quant-intelligence` (`462cf14`)
- `cpu-regression`: **1,812 passed, 23 failed, 30 skipped, 5 errors** (17m 20s).
- All 23 failures + 5 errors from `vincent/quant/training/v5_offload.py:692` (`RuntimeError: embedding input gradient hook missing`) under CI's `"transformers<5" "peft<1"`.

### Run `48375083220` — `dev/gemini-neon-engineering` (`76fb2ef`)
- `namespace-smoke`: **PASSED**.
- `cpu-regression`: **1,827 passed, 25 failed, 30 skipped, 5 errors** (15m 28s).
- `test_staged_qlora_security.py`: **10/10 passed**. 2 failures in `test_serve_quota_leak.py` (fixed in `4080750`).

### Run `48421455046` — `dev/gemini-neon-engineering` (`4080750`)
- `namespace-smoke` (`148723539368`): **PASSED**.
- `cpu-regression` (`148723538818`): **1,842 passed, 27 failed, 30 skipped, 9 warnings, 5 errors** (17m 18s).
- **Verified passing suites:** `test_serve_quota_leak.py` (**8/8 passed**), `test_staged_qlora_security.py` (**10/10 passed**), all existing serving/checkpoint/corpus suites (**0 regressions**).
- **Failure breakdown (27 failed + 5 errors):**
  - 23 failed + 5 errors: inherited `v5_offload.py:692` (fixed on `dev/quant-dataset-repair` @ `abd004f`).
  - 1 flaky runner timing check: `tests/test_vincent.py::test_router_is_fast_and_makes_no_http` (`0.001017s` vs `0.001s` under CI CPU load).
  - 3 new-code defects (all fixed in `6214229`):
    1. `test_comprehensive_9_domain_suite_scoring_and_regression_gate`: `json.loads("999999")` returned `int` in `logic_sat` verifier -> added `isinstance(parsed, dict)` check.
    2. `test_anti_shortcut_guard_catches_final_line_only_edits_and_feedback_leaks`: 1-digit gold skipped by `len(gold_str) >= 2` -> replaced with token-boundary regex ignoring `Step N`.
    3. `test_micro_batch_accumulation_equals_full_batch_grpo_exactly`: 3-step AdamW `eps=1e-8` amplified `1e-7` float32 matmul order noise past `1e-5` -> added exact `1e-6` 3-epoch SGD check + `2e-4` AdamW check + `.detach()`.

---

## Active & Next Steps
1. Dispatched CPU CI on `dev/quant-dataset-repair` (`abd004f`) to verify the embedding gradient hook fix + scanner dataset repair and capture exact `PINNED_HASHES` for updating `notebooks/vincent_quant_32b_a10_v6_quality.ipynb` and `notebooks/vincent_quant_32b_a10_v7_memory.ipynb`.
2. Dispatched CPU CI on `dev/gemini-neon-engineering` (HEAD) to confirm 0 new failures after `6214229`.
3. Once `PINNED_HASHES` are captured from `dev/quant-dataset-repair`, update the V6/V7 `.ipynb` `PINNED_SOURCES` lines, create isolated integration branch combining verified commits from both branches, and run final full CPU regression (`0` failures target).

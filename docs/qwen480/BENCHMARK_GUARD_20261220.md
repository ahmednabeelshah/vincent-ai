# Qwen480 benchmark admission guard — 2026-12-20

This branch contains an offline-only repair for the request-004 timeout failure. It does not edit or reauthorize request 004 and does not launch a real-weight stage.

## Changes
- `experiments/qwen480/ci_run.py` now rejects every `full` stage without `--checkpoint`.
- When `--deadline-minutes` is set, the outer subprocess timeout must exceed the inner deadline by at least three minutes. This allows the inner stage to finish at a layer boundary, emit a receipt and leave time for checkpoint artifact upload.
- `experiments/qwen480/tests/test_ci_run_contract.py` covers missing checkpoint, equal deadlines, insufficient margin, valid 30m/25m settings, and confirms historical request 004 is rejected without executing it.
- `.github/workflows/qwen480-benchmark-guard.yml` is an offline-only GitHub Actions contract workflow. It does not install PyTorch/Transformers, download model weights, or run inference.

## Safety
- Request 004 remains unchanged and its one-time authorization is considered consumed.
- No new full-model transfer is authorized or scheduled.
- A future request requires a fresh explicit owner authorization, immutable request, separate wall-clock and byte limits, checkpoint identity binding, and a job timeout with finalization margin.
- Existing BF16 weights and all model arithmetic remain unchanged.
- This branch is isolated; no main merge or production change.

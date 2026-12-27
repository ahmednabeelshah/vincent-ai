# Fastest-method plan: bridge folding into the GitHub 15m cycle

Owner priority (2026-12-27): maximum result in minimum time; compress
50-100 hours of work into single-digit hours; saved time reinvested into
more experiments. GitHub 96 runs/day (15m cron) remains the background
training lane; Databricks runs in parallel; DeepSeek teacher lane feeds
candidates/distillation data.

## Measured evidence (not promises)

- Bridge folding, clean GitHub runner, random full-size weights:
  3.15-3.21x at 768 tokens/update, 6.06-6.14x at 3,072 tokens/update,
  forward 11.7-12.8x, gradient relative L2 3.9e-7, peak RSS ~5.2 -> ~3.0 GiB.
- Actual parent parity PASSED on Databricks free CPU (run 624421911137904):
  exact gradients/loss, parent and frozen buffers unchanged.
- Not yet proven: sustained learning speedup on the actual 1.02B V9 cycle;
  an earlier 2.88x sustained candidate failed trajectory tolerance.
  Folding assumes frozen peer weights; V7 promotes peers to trainable FP32,
  so exactness must be re-proven for the trainable case before integration.

## Integration gates (in order)

1. Parity: folded vs dense on actual checkpoint, forward + every gradient +
   4-step optimizer trajectory, relative L2 <= 1e-4.
2. Speed: same cycle, same tokens, GitHub runner; require >= 2x step time.
3. Quality: matched arms, forgetting = 0 gate, dev CE non-inferior.
4. Only then enable in the 15m cycle behind a flag, receipt fields:
   folding_enabled, step_seconds, tok/s, experiments_executed.

## Reinvestment math (simple numbers)

- Today: 1 cycle ~5.5 min of a 15m slot; adaptive utilization now repeats
  cycles to fill ~13 min, roughly 2-3 experiments per slot, 96 slots/day.
- If folding gives a verified 3x step speedup, the same slot holds roughly
  6-9 experiments; at 6x, roughly 12-18. That is how 50-100 hours of
  sequential experiment time compresses toward single-digit hours: parallel
  lanes (GitHub + Databricks + DeepSeek) times verified per-step speedup,
  not by claiming unmeasured gains.
- Hardware path: GitHub CPU is the measured lane (V9 6.41 tok/s receipt;
  V8 12.35 tok/s on a faster runner). Databricks CPU tok/s for the same
  cycle is unmeasured; benchmark identical cycle on both before choosing.
  No GPU availability is claimed.

# Partial gradient residency • 18 December 2026

Supplementary Codex engineering from bab6139dfe0d347875712c50a7cd6af371dcb041. Public synthetic testing only on standard GitHub CPU. No local numerical run, private execution, release or checkpoint change.

## Hypothesis and qualification

The current all-or-nothing path spills every byte when active FP32 gradients exceed the explicit memory allowance. A flat resident prefix should save exactly the requested number of logical gradient scratch bytes even if a single tensor exceeds that budget. The remaining bytes use the existing unbuffered, synchronized disposable spool. Preserve per-tensor raw and clipped SHA-256, global clipping, clocks, moments and weight order. The optimizer still makes a bounded working copy per chunk. Never reuse a partially updated engine.

Require exact loss, gradient and optimizer evidence through all six mixed-mode updates including restore after step three with a different optimizer chunk size. Use the native-shaped 3% random fixture with 27 banks and 56 blocks. Require failure on a corrupted prefix, corrupted suffix and truncated file, and rejection of missing, duplicate and nonfinite gradients. Test zero and whole-resident fallback as well as splits inside a tensor and inside a chunk. Keep the switch off by default.

Measure partial budgets 12 MiB + 4 and 36 MiB + 4 against zero with identical random weights (seed 181221), four updates in each of six fresh processes, forward and reverse order. Both boundaries fall inside the largest parameter. Require identical step proofs across all arms, including independent reads of moments and weights. Measure file length, not physical disk I/O. Only flag a provisional step speed signal if both order-specific medians beat their paired zero control by at least 10% in wall time. Timing includes capture, backward, optimizer, integrity checks and spool cleanup. Process wall includes startup and proof reads. Two orders on one runner are descriptive only. Report peak RSS separately. The gradient allowance excludes model, working, allocator and activation memory. No native speed, learning, or private admission inference.

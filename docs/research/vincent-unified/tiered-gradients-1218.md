# Partial gradient residency • 18 December 2026

Supplementary Codex engineering from bab6139dfe0d347875712c50a7cd6af371dcb041. Public synthetic testing only on standard GitHub CPU. No local numerical run, private execution, release or checkpoint change.

## Hypothesis and qualification

The current all-or-nothing path spills every byte when active FP32 gradients exceed the explicit memory allowance. A flat resident prefix should save exactly the requested number of logical gradient scratch bytes even if a single tensor exceeds that budget. The remaining bytes use the existing unbuffered, synchronized disposable spool. Preserve per-tensor raw and clipped SHA-256, global clipping, clocks, moments and weight order. The optimizer still makes a bounded working copy per chunk. Never reuse a partially updated engine.

Require exact loss, gradient and optimizer evidence through all six mixed-mode updates including restore after step three with a different optimizer chunk size. Use the native-shaped 3% random fixture with 27 banks and 56 blocks. Require failure on a corrupted prefix, corrupted suffix and truncated file, and rejection of missing, duplicate and nonfinite gradients. Test zero and whole-resident fallback as well as splits inside a tensor and inside a chunk. Keep the switch off by default.

Measure partial budgets 12 MiB + 4 and 36 MiB + 4 against zero with identical random weights (seed 181221), four updates in each of six fresh processes, forward and reverse order. Both boundaries fall inside the largest parameter. Require identical step proofs across all arms, including independent reads of moments and weights. Measure file length, not physical disk I/O. Only flag a provisional step speed signal if both order-specific medians beat their paired zero control by at least 10% in wall time. Timing includes capture, backward, optimizer, integrity checks and spool cleanup. Process wall includes startup and proof reads. Two orders on one runner are descriptive only. Report peak RSS separately. The gradient allowance excludes model, working, allocator and activation memory. No native speed, learning, or private admission inference.

## First results and follow-up design

[50210233704](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50210233704) and review 50210233713 passed at 991110e888fea98bee385bf4d9194170d1b2ee75. [Receipt](tiered-public-50210233704.json). All three contracts passed. Proof streams agreed for all 24 arm-steps. The gradient file starts as an empty sparse extent at full length and is truncated before capture. Sizes below are logical lengths during execution, excluding 101,188,720 bytes of moment scratch.

| Retained bytes | Gradient file bytes | Forward order median s | Reverse order median s | Max peak RSS bytes |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 50,594,360 | 1.1781 | 1.1893 | 654,086,144 |
| 12,582,916 | 38,011,444 | 1.0092 | 1.1111 | 685,096,960 |
| 37,748,740 | 12,845,620 | 0.8153 | 0.7342 | 691,023,872 |

The larger prefix cleared the provisional timing threshold with 74.6% less gradient scratch and 35.2 MiB higher peak RSS. The smaller prefix missed it in reverse order (6.6% reduction). Capture times fell, but most optimizer work remains unchanged. The 512 MiB ceiling can hold only 21.74% of a 2,469,705,772-byte gradient, well below the favorable 74.6% case. No extrapolation.

Test a fresh 10%-scale Vincent graph (27 banks, 56 blocks, seed 181243) with the actual ceiling fraction scaled to each active gradient size and rounded down to whole FP32 values. Compare full disk against that fraction in opposite orders in separate processes. Four full updates per process. Use fresh length-32 synthetic inputs, measure complete update and capture, check all proofs, and retain the 10% in both orders threshold. Process time includes setup and evidence reads. This isolates whether the speed signal survives a distributed gradient layout and a feasible fraction. Calculate expected gradient scratch during capture independently of moment storage. The budget remains explicit and bounded. Do not enable by default on any outcome.

## Native-shaped check and decision

[50210624567](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50210624567) and review 50210624379 passed at 858d044d765d3e4576c3e8634fd9736d49b064e4. [Receipt](fraction-public-50210624567.json). All four processes returned the same four step proofs over 524 tensors. The two-core fixture used 11,778,592 bytes for the prefix out of 54,183,724 gradient bytes. Expected gradient file length fell to 42,405,132 bytes. The moment file remained 108,367,448 bytes. Maximum process peak RSS rose from 501,399,552 to 512,417,792 bytes.

| Order | Disk median s | Partial median s | Reduction |
| --- | ---: | ---: | ---: |
| Disk first | 0.7360 | 0.6893 | 6.34% |
| Partial first | 0.7066 | 0.6513 | 7.83% |

**Timing gate failed.** The prefix changes capture and gradient reads while leaving paged moments, integrity hashing and parameter work intact. The full-disk arm also had a 1.122 s optimizer outlier. The two screens vary in CPU count, graph, chunking and fraction. They cannot identify an independent causal effect for any one difference between screens. No general speedup or actual-model qualification.

Retain only as an optional scratch tradeoff on this branch. The caller must provide independently measured headroom, including allowance for activations and transient copies. Use partial=True with an aligned gradient_ram_bytes only after admission. Zero uses disk and a sufficient whole-gradient budget still uses Resident. After any failed update discard the engine. No changes to snapshot format. For review, port the engine opt-in and tiered module together with tests, excluding branch-specific workflows. Next isolate moment I/O versus hashing at matched bytes and fixed thread counts, preserve exact checks, and test any change across restart before considering integration. Private validation remains exclusively with the primary coordinator under existing admission.

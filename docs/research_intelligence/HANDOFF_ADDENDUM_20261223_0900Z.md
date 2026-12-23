# HANDOFF addendum, 2026-12-23 09:00Z (bridge folding branch)

Continues HANDOFF.md (kept as a separate file because HANDOFF.md is 169 KB).

- Actual parent parity rerun (run 986995079637521): exact; batch 4 22.9 s to 7.6 s per step (3.03x), batch 16 131.8 s to 18.0 s (7.31x);
  gradient relative L2 1.2e-6 to 3.0e-6; loss difference 0; peak RSS 5.49 GB; parent and frozen buffers unchanged.
- Folded native candidate (run 980896789588517, control seed 0, 0 to 250): 2.88x per step, peak RSS 4.81 GB against 4.70, p0 identical.
  Content, template and tf_ce within tolerance; copy -0.021, derive +0.025, ret_ce +0.060 outside. Verdict FAIL by its pre-registration.
  Folded native runs are stopped; segment 2 (1b221099) will not be submitted. Not promoted.
- BF3 (stand-in, experiments/cpu_folding_noise): deterministic, all five arms identical to 4 decimals; consistent by rule but degenerate,
  it cannot explain native gaps. Next step pre-registered: native noise floor null
  (docs/research_intelligence/FOLDED_NOISE_FLOOR_PREREG_20261223.md, commit 743a5afd, notebook sha256 16ec0db9..., source digest ac4b215d...).
  It is submitted only after chain job 6 finishes.
- Data selection on the stand-in: R1 (score 4x pool) FAIL, R2 (stale losses) FAIL, R1b (score 2x pool) FAIL. Selection is closed;
  larger folded batches (F3) remain the only measured equal-time gain on the stand-in.
- Chain job 6 (control seed 1, 0 to 250, commit 7e52f2c6) running as run 808991048458593.
- OpenSet full run 51229885016 recorded in docs/openset/STUDY.md on the OpenSet branch: 27B ternary 135/160 at 8.8 tok/s stays default;
  80B Q4_K_M 138/154 at 0.93 tok/s; 80B TQ1 129/160; gpt-oss-120b infeasible on 16 GB. Oracle union 147/160, but the pre-registered
  selector replay (docs/openset/SELECTOR_PREREG.md) FAILS: visible examples catch only 2 of 25 27B failures, gain 0.

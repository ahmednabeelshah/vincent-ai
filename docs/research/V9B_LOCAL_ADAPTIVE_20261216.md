# V9B native adaptive research — actual ChatGPT local CPU execution, 2026-12-16

## Admission and custody
Recovered the owner's three ZIP uploads. Independently fetched the immutable private release metadata; all six release assets (one receipt and five parts) matched, and all 16 reconstructed private files (872,243,098 bytes) matched the receipt. No private bytes, model weights, raw prompts, generated replies, or learned adapter tensors are committed. Original checkpoint manifest and pinned source tree verified. Source commit 392092c69206d98e55fa701b90a9ef6f50af0316, tree 2d3d6aa47e55e784c583f1b2640f3f79bbcbae17, 930 source files. Reused existing source and three verified offline wheel artifacts; 52/52 package pins matched, CPU-only torch 2.10.0+cpu. No new Actions runs or other remote compute requested. Restored actual 27 source banks and 56 expansion blocks, 30,509 corpus rows, 2,069 validation rows. All 16 input files reverified and 645/645 loaded state tensors equal to the original shards after research. The historical 29-dataset inventory was not separately audited; no input was altered. No external LLM at inference.

## Actual native greedy results
Original 64-token cap, EOS/end stop, deterministic length-sorted batches of eight, original numeric answer parser. Canonical single-prompt greedy output matched exactly on one checked historical example; full historical aggregate matched independently. Historical panel identity and exact prompt exclusion were verified. The previously used 36-question development panel is separate from training but is not a new blinded 1024-question acceptance panel. Semantic leakage exclusion was not established.

| Panel | Correct | Parsed | Seconds |
|---|---:|---:|---:|
| Historical, all | 12/176 | 172 | 754.17 |
| Legacy | 0/32 | 28 | — |
| Structured | 7/72 | 72 | — |
| Paraphrase | 5/72 | 72 | — |
| Development parent | 1/36 | 35 | 149.68 |
| Development adaptive router | 1/36 | 35 | 148.19 |
| Development static router | 1/36 | 35 | 149.67 |

Historical per-family correct/tested: add 0/16, subtract 1/16, multiply 0/16, divide 1/16, margin 0/20, PnL 1/20, risk 1/20, funding 0/20, scanner 8/20, microstructure 0/4, research 0/4, sizing 0/4. Development scanner 1/4, all other eight families 0/4. Adaptive and static arms each had zero paired wins and zero paired losses on the development panel; adaptive identical token sequences 34/36, static 36/36. Full candidate historical regression not executed because neither candidate gained development accuracy. No claim of global zero forgetting.

## Intervention and controls
Freeze all parent parameters. Cache actual last-layer attention residual, normalized input, individual peer outputs and supervised positions; reconstruction matched native logits exactly. Train on six deterministically selected registered corpus records (601 supervised tokens), evaluate six disjoint registered validation records (469 tokens) and 36 development items (324 teacher-forced tokens). Exact registered train/validation prompt intersection zero. Optimize four arms for 40 AdamW updates each, lr .001, CE plus 2x KL to original train logits, weight decay .01, seed 61216. No benchmark labels used in optimization. Static correction (9 parameters), adaptive input-dependent linear correction (1152), single-pass rank-8 residual (2048), tied two-pass residual (2048). Development answers used only for conditional evaluation, not free generation. No original tensor updates. Adaptive hook integration matched cached candidate logits exactly after correcting a harness double-add error; no optimizer or generation run relied on the erroneous comparison.

| Arm | Train CE | Validation CE | Development CE | Development token hits |
|---|---:|---:|---:|---:|
| Parent | 1.977446 | 1.898630 | 2.472765 | 185/324 |
| Static | 1.976110 | 1.896967 | 2.470307 | 185/324 |
| Adaptive | 1.929222 | 1.877695 | 2.457436 | 185/324 |
| One-pass refinement | 1.952459 | 1.885293 | 2.484026 | 185/324 |
| Tied two-pass refinement | 1.952469 | 1.885295 | 2.484014 | 185/324 |

Adaptive reduced validation CE by 1.10%, but held-out greedy answers did not improve. Static had a single additional validation token hit (271 vs 270) without generation gain. Both refinement arms worsened development CE and did not proceed to free generation. Conditional final-layer peer omissions (without renormalization) gave CE deltas by peer index 1..9: +.00332, +.00165, +.00032, -.06466, +.00042, +.01295, -.00336, +.00209, -.02431. This supports a limited interference hypothesis, not removal or causal proof of broad intelligence. Equal-sized tied refinement did not outperform one pass. All candidates rejected for promotion; preserve all peers. Small training and validation samples and one seed limit generalization; no 1024-question run or full-model training.

## Runtime and verification
4 CPU quota, 4 GiB memory limit. Restoration 1.65 s, peak process RSS 2,059.25 MiB; cgroup peak reached 4 GiB including page cache and runtime, zero OOM/kill recorded. One/two/four threads identical real forward logits; probe times 3.595/2.186/1.654 s; four threads selected. Bounded exact dequant cache rejected (0.88x speedup). Native historical 1,036 generated tokens, 1.37 tokens/s aggregate. Four greedy runs combined 1201.71 s (20.03 min); additional actual activation extraction, parity, omissions, optimizer and custody checks executed. Optimizer-only timings static .364s, adaptive .240s, one .350s, two .402s (160 genuine updates total); not end-to-end training speed. Session elapsed exceeded 30 min, active measured generation about 20 min, not 30 min of continuous optimization. No Databricks, GPU, paid services, Vercel deployment or Actions execution initiated. Local runtime startup emitted unrelated spreadsheet warmup warnings; pinned imports succeeded. Source bridge scripts were inspected; source reconstruction implemented equivalent exact Git tree and hash verification in local Python rather than executing the bridge script directly.

## Reproduction and scope
Driver: bridge/local_adaptive_research.py, exact locally packaged blob 392c70b1222355ce0899608befdf44ffb886fa6d, SHA-256 be2c7242418caa02f735b52b1dac3718963b3f295b4e6726175d2c287aa20e6d. The experiment was run in the stateful local Python kernel; the packaged driver was compiled and seven checks on actual retained features/outputs passed (baseline metric, routing logits, selected train records, historical scorer, adaptive pairs, refinement and native capture). The standalone wrapper was not rerun end-to-end; it is a reproduction driver, not a second scientific execution. Use the existing bridge offline admission with exact source checkout and private volume, then run the driver with --source, --volume, --lock. The original source and model remain unchanged. The bridge branch workflows are restricted to that exact bridge branch; Vercel git deployment disabled; no remote CI requested. No production modification, checkpoint publication, or promotion. Next scientific direction: improve representation/compositional learning on a larger disjoint training pool with a fresh blinded acceptance panel, retain original checkpoint and reject any measured regression.

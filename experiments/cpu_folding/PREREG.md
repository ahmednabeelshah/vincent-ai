# Bridge folding: pre-registration (2026-12-23)

Written before any full size timing and any quality result. A 10 percent scale timing smoke run and a 6 step quality smoke run (both only to check the code runs) came first. The 2x target comes from the owner task.

Code: vincent/neural_fusion/bridge_fold.py, vincent/learning_control/folded.py. Free public CPU only. Random weights (speed, memory, numerics) and the stand-in testbed (quality). No private weights in this file's experiments.

## Speed and exactness (experiments/cpu_folding/bench.py, full size fixture)

Pass rule for folding: gradient relative L2 error against the unmodified dense step at most 1e-4 in fp32, and median training step at least 2x faster than the unmodified step at 768 tokens. The same is reported at 3,072 tokens per update. bf16 variants are reported separately; they are not exact.

## Quality (experiments/cpu_folding/quality.py, stand-in testbed, native160 budget, seeds 0 to 2)

Reference: dense fp32. Arms: fold fp32, fold bf16. Non-inferior iff mean paired content_acc difference is at least -0.01 and no seed is below -0.02. All arms are evaluated on the same dense fp32 forward. No result is a claim about the 617M native model.

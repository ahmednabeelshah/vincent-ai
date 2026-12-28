# Frontier ledger deployment (controlled, NOT merged)
Flag: VINCENT_FRONTIER_DATASET_ENABLED=false (default; dataset generation disabled)
Baseline observed 2026-12-28 09:13 IST: dashboard 0.1M/10M used today (rounded), recent requests sum approx 80669 tokens, conservative external upper bound 150000 day and 5h. Exact usage unknown, baseline NOT reliable for generation.
Merge decision: NOT merged to main. Compare: 7 commits, 20 files, +3515/-332, including native workflow frontier job (workflow_dispatch bypasses flag), deepseek_teacher +266/-26, native training script changes. Not ledger-only; risky for production cycle.
Rollback: pre-deployment main unchanged; feature head 26dcc8e. If merged later: git revert -m 1 <merge_sha>; set VINCENT_FRONTIER_DATASET_ENABLED=false; verify native runs; checkpoints/data untouched.
Teacher/training safe behavior: ledger reservation failure returns skipped/error result, training continues without teacher texts (fail-open for training, fail-closed for dataset generation). Coding allocation 5M/day+2M/5h preserved.

# Native learning candidate primitives

Status: engineering candidates only. This package does not import the actual Vincent parent checkpoint, update its weights, admit training data or claim an intelligence gain.

Implementation:
- \`experiments/vincent_unified/native_learning_candidates.py\`
- \`tests/test_native_learning_candidates.py\`
- \`.github/workflows/vincent-native-learning-candidates.yml\`

## Candidate mechanisms

| Candidate | Hypothesis | Logged diagnostics |
|---|---|---|
| Gradient conflict / PCGrad | Project pairwise conflicting task gradients to reduce destructive multi-task interference. | Pairwise cosine matrix, fixed task order, projected gradient tensors. |
| Representation alignment | Align a student representation with a frozen teacher target using cosine and MSE terms. | Alignment loss, shape and finite-value validation. |
| Knowledge distillation | Transfer teacher output distributions while retaining optional supervised task loss. | KL at fixed temperature, supervised CE blend. |
| Top-k expert routing | Restrict each token/batch item to top-k experts and observe utilization skew. | Top-k indices/weights, mean importance, top-1 load, balance loss. |
| EWC retention | Penalize movement on parameters with high diagonal Fisher importance. | Inventory validation, Fisher non-negativity, penalty. |
| LM-head diagnostics | Separate output-head loss/coverage from latent reasoning and representation behavior. | Token CE, perplexity, valid/ignored targets. |
| Retention summary | Expose per-task gains and regressions instead of hiding losses in an average. | Task deltas, worst delta, regression list. |
| Resource efficiency | Compare measured valid tokens, CPU time and peak memory. | Tokens/CPU-second and measured peak RAM. |

## Reproducibility requirements

Use a frozen parent and compare each candidate against that parent. A1 must change exactly one mechanism. A2/A3 use paired task inventories, at least three seeds, matched training/token/CPU budgets and fixed runner/tokenizer. A3 includes a separate held-out retention inventory. A4 requires a distinct evaluator and independent replication. Report all task-wise deltas and resource counts.

For PCGrad, record task ordering, missing-gradient policy, projection epsilon and conflict matrix. For routing, record top-k, router temperature, load distribution, overflow/capacity policy and balance loss. For EWC, record Fisher estimation data/split, parameter inventory hash and coefficient. For distillation/alignment, record teacher checkpoint hash and prevent teacher gradient updates. For LM-head diagnostics, log token masking and objective weights.

## Limits and non-claims

The first version supplies generic PyTorch research functions and shape/finite guards. It does not decide when to apply a mechanism, estimate actual 617M capacity constraints, tune hyperparameters, orchestrate training or choose promotion. These are hypotheses; a benchmark and held-out improvement under matched compute are required before claiming benefit. Synthetic CPU test fixtures validate deterministic contracts only.

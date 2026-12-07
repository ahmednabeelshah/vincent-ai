# ws_routing: intent routers on a held-out, cluster-split routing set

Code: `vincent/routing/` (`dataset.py`, `metrics.py`, `routers.py`). Tests: `tests/test_ws_routing.py` (31 pass, 1 skipped).
Experiment: `experiments/ws_routing.py`, results `docs/results/ws_routing.json`. Data: `data/routing/routing_eval_v1/part_*.jsonl`.

## Status: PARTIAL

Done: dataset loader with an integrity hash, leakage audit, metrics with bootstrap CIs, six routers, temperature calibration,
multi-stage cascade, and a 3-seed experiment.

NOT done, and not claimed:

* The regex baseline (`orchestrator.classify_intent`) is implemented as `RegexRouter` but was NOT evaluated: `orchestrator.py` was
  not in the working tree used for the run, so `docs/results/ws_routing.json` records `"skipped": ModuleNotFoundError`, and the one
  test that needs it is skipped. Every claim of the form "learned router beats the production router" is therefore untested.
* No bandit or cost-aware router exists in the code. Only the confidence cascade is implemented.
* `build()` cannot be re-run: the hand-written sources `data/routing/src/batch_*.txt` are not on any branch. Only the compiled dataset
  exists.

## Data

405 prompts, 8 classes (coding, pro_code, reasoning, summarization, fast_chat, general, creative, multilingual), 3 difficulty
levels, 12 languages, 4 test items flagged ambiguous with an alternative acceptable label. Written by a previous Claude session, one
annotator, no inter-annotator agreement measured. Labels reflect that writer's judgement and the sources are not available for review.

Split policy: whole topic clusters are assigned to train, dev or test (stratified by writing batch), so no test prompt shares a topic
cluster with a train prompt. Sizes: train 226, dev 60, test 119. Overlap audit on test against train: mean fraction of word 3-grams
seen in train 0.029; mean max char-5-gram Jaccard 0.060; max 0.321; near-duplicate fraction (Jaccard > 0.5) 0.0. A majority-class
router scores 0.168 on test.

Integrity: the data is stored as four ordered part files and `dataset.load()` refuses to return it unless the concatenation hashes to
`DATA_SHA256` (cae2f0b9...). Nine rows originally contained an em dash; they were normalised to a plain hyphen, which changed those
rows' bytes relative to the earlier copy, so the old hash (f8d186e8...) is obsolete.

## Routers

| router | what it is |
|---|---|
| `logreg_char_tfidf` | multinomial logistic regression on char 2-4 gram plus word TF-IDF, L-BFGS, convex so deterministic |
| `knn_char_tfidf` | cosine k-NN (k=7) on the same features with softmax-weighted votes |
| `neural_router_hash_mlp` | the repo's existing `vincent.engine.router.NeuralRouter` (hash embedding plus MLP), wrapped unchanged |
| `byte_transformer` | 2-layer bidirectional transformer over UTF-8 bytes (handles Urdu, Arabic, CJK) |
| `EnsembleRouter` | weighted mean of member probabilities |
| `CascadeRouter` | answer at the cheap stage if confidence >= tau, else escalate |
| `RegexRouter` | wrapper for the production `classify_intent` (not evaluated, see above) |

Calibration: one temperature T per router, fitted on dev by minimising NLL of softmax(log p / T). Hyper-parameter C of logreg chosen on
dev from {1, 10, 100}; 10 won. Test was used only for reporting.

## Results (test, n = 119)

Stochastic routers: 3 seeds, mean +- sample std. Logreg and k-NN are deterministic, one run. ECE and NLL are after temperature scaling.

| router | accuracy | macro-F1 | ECE | NLL | ECE before scaling |
|---|---|---|---|---|---|
| logreg | 0.866 (95% CI 0.807 to 0.920) | 0.875 | 0.086 | 0.468 | 0.351 |
| k-NN | 0.748 (CI 0.668 to 0.824) | 0.751 | 0.168 | 1.073 | 0.112 |
| hash-MLP | 0.768 +- 0.005 | 0.782 | 0.107 | 0.692 | 0.131 (last seed) |
| byte transformer | 0.683 +- 0.059 | 0.691 | 0.097 | 0.991 | 0.276 (last seed) |
| ensemble (logreg, MLP, byte; seed 0) | 0.840 (CI 0.773 to 0.899) | 0.851 | 0.126 | 0.503 | |
| majority class | 0.168 | | | | |

Paired bootstrap of per-item correctness against logreg (95% CI of the difference):

| comparison | diff | CI | significant |
|---|---|---|---|
| k-NN | -0.118 | -0.185 to -0.050 | yes |
| hash-MLP (seed 0) | -0.101 | -0.160 to -0.042 | yes |
| byte transformer (seed 0) | -0.126 | -0.210 to -0.050 | yes |
| ensemble | -0.025 | -0.059 to +0.008 | no |

Reading:

* Logreg on char n-grams is the best single router here, ahead of the repo's existing hash-MLP by about 10 points. All three
  single-model gaps are outside the paired CI. Caveat: one dataset, one split, 119 test items; the CI on logreg alone spans 11 points.
* The ensemble does not beat logreg (difference not significant, point estimate lower). Averaging in two weaker members did not help.
* Calibration helps logreg a lot (ECE 0.351 to 0.086; its T of 0.32 means the L2-regularised model was under-confident) and the byte
  transformer (0.276 to 0.097). It made k-NN's ECE worse (0.112 to 0.168). The temperature minimises dev NLL, not ECE, and dev has only
  60 items, so this is not a reliable recipe for ECE.
* Difficulty: easy 0.941 (n=34), medium 0.813 (n=64), hard 0.905 (n=21). Hard beats medium, so difficulty labels are not a clean
  monotone scale here.
* Language: English 0.917 (n=96). Every non-English cell has n <= 5 (Spanish 0 of 3, Urdu 0 of 1, French 4 of 5), so no per-language
  claim is supported. The weakness on non-English text is a hypothesis, not a finding.
* Ambiguous prompts (n=4): 2 correct on the gold label, 4 correct on gold-or-alternative.

### Cascade (logreg first, byte transformer when confidence < tau)

| tau | share answered by logreg | accuracy |
|---|---|---|
| 0.0 | 1.00 | 0.866 |
| 0.3 | 0.99 | 0.857 |
| 0.5 | 0.93 | 0.874 |
| 0.7 | 0.80 | 0.882 |
| 0.9 | 0.61 | 0.866 |
| 1.01 (always byte) | 0.00 | 0.739 |

The best row (+0.017 over logreg alone, 2 items out of 119) was chosen by looking at test, so it is optimistic, and it is well inside
the noise. What the table does support: logreg's confidence is informative enough that 20% of queries can be sent to a second stage
with no measurable accuracy loss. Whether that saves anything depends on the second stage being more expensive than logreg, which it is
here only in parameter count; latency was not measured.

## Limitations

* Single annotator, hand-written prompts, 119 test items, one split. Treat differences under about 5 points as noise.
* The regex baseline is missing, so the practical question (does a learned router beat the production regex router) is open.
* Cascade thresholds were swept on test; no held-out choice of tau.
* No cost model, no bandit, no latency numbers.

## Next steps

1. Fetch `orchestrator.py` into the working tree and re-run `experiments/ws_routing.py` so `regex_classify_intent` is populated.
2. Recover or rewrite the source batches so the dataset can be audited and extended.
3. Choose cascade tau on dev, and measure latency with `routers.time_per_decision`.

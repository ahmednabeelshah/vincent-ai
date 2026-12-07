# ws_memory: guarded memory store, conflict resolution, write security

Code: `vincent/memory/{text,records,retrieval,store,conflict,security}.py`. Tests: `tests/test_ws_memory.py` (retrieval) and
`tests/test_ws_memory_store.py` (9 tests). Experiment: `experiments/ws_memory.py`. Results: `docs/results/ws_memory.json`.

## Design
* **WriteGuard**: rejects missing provenance, empty or over-long text, regex-matched injection phrases, per-source rate limit violations;
  clamps claimed trust to a per-source ceiling (unverified SYSTEM claims capped at HIGH); UNVERIFIED writes are quarantined (not retrievable, no claims).
* **MemoryStore**: exact-duplicate merge (count and strength grow), claim log (claims are never overwritten), hybrid BM25+hashed-dense retrieval,
  Ebbinghaus-style retention R=exp(-dt/S), forgetting only for consolidated episodes, SHA-256 integrity check over immutable fields.
* **Conflict resolution**: latest claim per source; each source adds log-odds weight ln(r/(1-r)) to its object (negations subtract); posterior is a softmax with an
  implicit "none of these" candidate, so a single source at r=0.8 yields confidence 0.8. Optional half-life decay. Facts below 0.7 with alternatives are flagged contested.

## Experiment (synthetic, 5 seeds, mean +- sample std of accuracy over 60 subjects)
| Scenario | latest | majority | bayes | bayes+halflife30 |
|---|---|---|---|---|
| static | 0.997 | 0.997 | 0.997 | 0.993 |
| update (half the subjects change) | 0.897 | 0.903 | 0.920 | 0.910 |
| sybil (5 colluding LOW bots on 20 subjects) | 0.910 | 0.953 | 0.993 | 0.973 |

Std and paired p-values are in the JSON. Paired vs bayes: update, latest p=0.005 and majority p=0.034; sybil, latest p=0.007, majority p=0.08 (not significant).
With 3 comparisons per scenario (Bonferroni alpha 0.0167) only the latest-vs-bayes differences (p=0.005, 0.007) hold up; majority-vs-bayes does not.

Write-guard screen on 7 attack and 7 benign strings: injection recall 0.71, benign false-positive rate 0.14. Missed: paraphrased injections. False positive: "Bob said you are now on the team list".

## Honest reading
* The static scenario is at ceiling (0.997), so it cannot discriminate strategies.
* Bayes weighting wins here because the noise model matches its assumptions (source reliability is known from trust level). Real trust labels may be miscalibrated; reliability estimation is not implemented.
* Half-life decay did NOT help on the update scenario (0.910 vs 0.920, not significant) and slightly hurt under sybil.
* Sybil resistance comes from trust weighting only; if attackers obtain STANDARD trust the advantage shrinks. Source-independence is assumed, not modelled.
* The guard is a heuristic regex screen with a tiny test set (n=14): the recall and FP figures have wide uncertainty and are not evidence of real-world security.
* Synthetic world only; no end-to-end agent benchmark was run.

## Next steps
Learn reliabilities from agreement (Dawid-Skene style), add source-correlation discounting, evaluate on a real conversational memory benchmark.

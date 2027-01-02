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

## Addendum: capabilities ported from the backup branch (`wip-a2b4a74811bd44aad`)

Compared the 68-commit backup against the integrated `vincent/memory/`. Integrated files were not modified.

**Ported (new files, tests in `tests/test_ws_memory_extra.py`, results in `docs/results/ws_memory_extra.json`, 3 seeds):**
`graph.py` (KnowledgeGraph: multi-hop `follow` with path confidence and explanation, `paths`, adapter `graph_from_store`),
`extract.py` (regex triple extractor producing the `claims=` argument of `MemoryStore.write`),
`compression.py` (budgeted extractive context compression + head/random baselines),
`procedural.py` (verified procedures ranked by relevance x Wilson-lower-bound reliability; adapted to the integrated
`WriteGuard.check(text, prov)` and raising `PermissionError` on rejection).

**Discarded:** backup `knowledge.py` ConflictResolver/SemanticMemory (redundant with integrated `conflict.py`/`store.py`, which already
carry the 5-seed policy comparison); backup `store.py`/`system.py`/`consolidation.py` Consolidator (different, larger
store design that would change integrated behaviour; the persistence/MemorySystem facade was not re-validated here); `bench.py`
(synthetic world duplicating the integrated experiment); backup `retrieval.py` differences (adaptive retrieval already integrated).

**Measured (3 seeds, mean; synthetic, mechanics evidence only).**
Multi-hop QA over a consolidated store (36 people/seed, noisy+stale sources; accuracy limited at ~0.69 by the integrated
resolver's fact accuracy under this noise, identical at every hop): graph.follow 0.694 at 1, 2 and 3 hops, vs 0.056 / 0.171 / 0.222
for iterative raw retrieval (newest of top-8 episodes, no conflict resolution). **Chaining `store.fact` by hand gives exactly the same
accuracy as the graph (0.694)**: the graph adds path confidence, explanations and path search, not accuracy over the integrated store.
The retrieval baseline is weak by design (no resolution), so the gap mainly reflects conflict resolution, not graph traversal.
Compression (gold-sentence retention, 60 contexts x 40 sentences, same-person distractors): at 20% token budget compress 1.00 vs head 0.19 /
random 0.23; at 40%: 1.00 vs 0.39 / 0.42 (std <= 0.07). Caveat: the query names the entity verbatim, which BM25 + entity bonus exploit;
paraphrased queries were not tested. Procedural memory and the extractor are covered by unit tests only (no measured claim).

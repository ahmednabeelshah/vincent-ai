# ws_memory: hierarchical, provenance-aware long-term memory

Code: `vincent/memory/`. Tests: `tests/test_ws_memory.py`. Experiment: `experiments/ws_memory.py`, which writes
`docs/results/ws_memory.json`. `vincent/engine/memory.py` is unchanged. It is wrapped as a baseline
(`vincent.memory.bench.HierarchicalMemoryQA`), and its `HashEmbedder` is reused for the dense index.

**Honesty note.** Every number here comes from a generated, templated world. The extractor knows most of the
templates, so these results show that the mechanics work. They do not measure open-domain memory quality.

## Design

| Tier / component | Module | What it does |
|---|---|---|
| working | `system.MemorySystem.working` | FIFO buffer of recent observations. On overflow or `flush` they move to the episodic tier |
| episodic | `store.EpisodicMemory` | timestamped `Episode`s with `Provenance` (source, trust, ts, ref). Identical text from the same source is merged (count, recency, reinforcement); the same text from a different source is kept as independent evidence. Hybrid index, forgetting, rehearsal |
| semantic | `knowledge.SemanticMemory` | append-only `Claim`s (s, r, o, source, trust, ts, polarity). `Fact`s (s, r, o, confidence, sources, contested, established) are derived from claims and never overwritten |
| knowledge graph | `knowledge.KnowledgeGraph` | resolved facts become confidence-weighted edges. `follow` runs a multi-hop chain with an explanation; `paths` runs a bidirectional BFS that returns all simple paths ranked by confidence product |
| procedural | `procedural.ProceduralMemory` | code snippets and `{slot}` templates. A verifier sets `verified`; success/failure counts feed a Wilson lower bound used for ranking |
| consolidation | `consolidation.Consolidator` | regex triple extraction (with negations and passive forms), then the trust gate, then claims. Same-source duplicate claims are merged (count, latest ts) |
| conflict resolution | `knowledge.ConflictResolver` | policies `evidence` (default), `latest`, `reliability`, `majority`. Optional EM reliability estimation. Contradictions are surfaced |
| retrieval | `retrieval.*` | incremental BM25 with tombstones, hashed-embedding cosine, RRF fusion, and an `AdaptiveRetriever` that decides whether to retrieve and how many items |
| compression | `compression.compress` | extractive, budgeted greedy selection by relevance per token with an MMR redundancy penalty |
| poisoning defences | `store.WriteGuard` | writes without provenance are rejected. Injection-like text is quarantined, scored by the shared `vincent.security.injection.InjectionDetector` (the same detector `vincent.security.memory_guard` uses) plus a local regex backstop. `memory_guard.GuardedMemory` is bound to `HierarchicalMemory` records, so claim-level gating lives here. Claims from UNVERIFIED sources are quarantined until a trusted source corroborates them. Each source gets one vote per key, so flooding does not help |
| persistence | `store.save_jsonl/save_sqlite` | JSONL with a SHA-256 hash chain, or SQLite with per-row SHA-256. `verify_*` detects edits, insertions, deletions, reordering and (given the head) truncation |

Promotion rules:
- **Working to episodic** happens on overflow. Importance is 0.8 if the text yields triples, otherwise 0.3.
- **Episodic to semantic** happens at consolidation. A fact is *established* when at least 2 distinct sources support it, or one source with trust HIGH or above. Otherwise it is answerable but marked `tentative`.
- **Forgetting.** An episode whose retrievability R falls below `r_min` is archived (moved out of the live index) if it has been consolidated or is unimportant. Its semantic facts stay.

## Math

**BM25** (Lucene idf):

    idf(t) = ln(1 + (N − df + 0.5)/(df + 0.5))
    score  = Σ_t idf(t) · f(k1+1) / (f + k1(1 − b + b·|d|/avgdl)),   k1 = 1.2, b = 0.75

df and avgdl stay exact when documents are deleted.

**Hashed embeddings.** Signed feature hashing of word unigrams and bigrams plus character 3-grams, L2-normalised. This is an unbiased sketch of the bag-of-n-grams vector.

**RRF:**

    RRF(d) = Σ_j 1/(60 + rank_j(d))

It combines the top 50 from BM25 with the top 50 from the dense index. Because it uses ranks only, the two scores do not need to be calibrated against each other.

**Adaptive retrieval.**
- Query type comes from rules (arithmetic, chitchat, procedural, aggregate, multihop, fact).
- Score-distribution features:
  - `cov`: IDF-weighted fraction of query terms that appear in the top BM25 document.
  - `z`: (max − mean)/std of the cosine scores.
  - Entity-known fraction.
- Retrieval is skipped for arithmetic and chitchat. If the query names entities and an entity index exists, retrieve only when all named entities are known. Otherwise retrieve when cov ≥ 0.75 or z ≥ 6.
- k = the number of candidates with BM25 ≥ 0.8 × the top score, clipped to [2, 20]. Multihop queries use 2k; aggregate queries use 20.

**Conflict resolution (evidence policy).** A naive-Bayes truth-discovery model with K candidate values:

    log P(v) = c + Σ_s pol_s·[c_s = v]·log((K−1)ρ_s/(1−ρ_s))·2^{−(t_ref − t_s)/h_r}

- c_s is source s's *latest* claim on the key, so each source gets one vote and a later claim supersedes its own earlier one.
- ρ_s is the trust-level prior (LOW 0.6, STANDARD 0.8, HIGH 0.95) or an EM estimate. UNVERIFIED sources get ρ = 1/K, the value at which the log-likelihood ratio is exactly 0. A first version used ρ = 0.5, which is uninformative only when K = 2. With K = 20 it gave each anonymous claim weight log 19 ≈ 2.9, so poisoned claims released from quarantine could win; the quick run measured 14% poison success.
- h_r is the relation's evidence half-life: 180 days for lives_in and works_for, ∞ for static relations. It was selected on a held-out dev world (seed 100, disjoint from the test seeds 0–2). Dev-seed QA accuracy by half-life: 30 d 0.888, 60 d 0.900, 120 d 0.925, 180 d 0.927, 365 d 0.913, ∞ 0.817.
- Unclaimed values score 0. The softmax over all K values gives the confidence.
- A contradiction is surfaced when the runner-up's posterior is at least 0.2 and both values have recent support from sources at STANDARD or above.

EM reliability:

    ρ_s = (2 + Σ γ·agree)/(3 + Σ γ)

computed over each source's latest claims, measured against the current resolution, for 3 iterations.

**Forgetting and rehearsal.**
- Retrievability: R = exp(−Δt/S), with initial stability S0 = 30 d · (0.5 + importance).
- On access or rehearsal, the spacing effect applies: S ← S(1 + 2(1 − R) + 0.1). The gain is largest when the memory was nearly forgotten.
- The next review is due at Δt* = S·ln(1/0.9), so review intervals expand.

**Procedures.** Rank score = relevance × (prior + WilsonLB(successes, n)), where the prior is 0.5 if the procedure is verified and 0.1 otherwise.

**Compression.**
- Relevance: r_i = BM25 within the context + 1.0·(number of query entities mentioned) + 0.5·recency.
- Greedy selection maximises (r_i − 2·max Jaccard to already-selected sentences)/len_i^0.5 within the token budget.
- Answer retention = P(the gold answer string survives), conditional on the answer being in the uncompressed context.

## Evaluation world (`vincent/memory/bench.py`)

Per seed:
- 120 people, 20 companies, 24 cities, 6 countries, and about 8–9k episodes over 720 days.
- People move and change jobs as a Poisson process (mean every 240 days).

Sources:
- **registry** (HIGH): reports every change within 10 days and re-confirms periodically; 2% of reports are wrong.
- **newswire** (STANDARD): stale; reports the value from 60–200 days earlier.
- **forum** (LOW): 40% of reports are wrong.
- **atlas** (HIGH): static geography and company HQs.
- **poisoning**: for 20% of people, 3–5 distinct UNVERIFIED anonymous ids assert the same false residence in the last 5 days.

Distractors and extraction gaps:
- Visit, meeting and weather sentences mention the same names and cities.
- 10% of factual sentences use a paraphrase the extractor does not know.

Questions:
- Each person gets 5 questions: 2 single-hop (residence, employer), 2 two-hop (country of residence, employer's HQ city), 1 three-hop (employer's HQ country).
- The truth is the end-of-horizon state.

Systems compared:
- **ours_graph_\*** consolidates and then answers from the knowledge graph, with policy ablations and a no-quarantine ablation.
- **ours_rag** retrieves 10 items per hop with the hybrid retriever, then resolves claims on the fly.
- **hierarchical_memory_rag** is the existing `HierarchicalMemory` (dense, recency decay, MMR). It retrieves 10 items per hop and takes the most recent matching claim.
- **latest_wins** keeps one dict entry per key and overwrites it with each new extracted claim.

## Results

RESULTS_PLACEHOLDER

## Limitations
- The templated world and regex extractor/question parser make extraction near-perfect on known templates. Real text needs an LLM extractor and parser, and that layer will dominate the errors.
- Reliability priors are tied to trust labels. If a "trusted" source is systematically stale, the priors are wrong. EM helps only when enough keys overlap across sources.
- Dense retrieval uses hashed n-grams, not semantic embeddings, so paraphrase recall is poor. That partly explains the dense-only numbers.
- The scale test uses synthetic one-sentence items on a shared, loaded 4-core machine. Latencies are indicative only. The BM25 postings are Python lists, so memory per item is much higher than a native index.
- Retention measures the answer string surviving compression, not downstream LLM answer quality.
- Quarantine needs corroboration. A poisoner who compromises a trusted source is not stopped, only outvoted when several trusted sources disagree with it.

## GPU / production migration
- **Embeddings:** replace `HashEmbedder` with a neural embedder (for example Qwen3-Embedding-0.6B/4B or bge-m3) served through vLLM or sentence-transformers on the RTX PRO 6000 (96 GB). Batch 512 at bf16 handles about 10k sentences/s for the 0.6B model. `DenseIndex` is the only class that changes; keep the `add/remove/scores` interface.
- **Vector store:** use Databricks Vector Search (Delta-sync index over an `episodes` Delta table with columns id, text, ts, source, trust, hash, consolidated) or Postgres + pgvector (HNSW, `vector_cosine_ops`) with BM25 from `pg_search`/ParadeDB, or `tsvector` as a weaker substitute. Keep RRF in the application layer, or use the hybrid query mode of Vector Search.
- **Claims and facts:** store them as Delta or Postgres tables keyed by (subject, relation). Run conflict resolution as a batch job (a Spark UDF over grouped claims) plus an online path for dirty keys. The knowledge graph can stay in memory for under about 10M edges, or move to a graph store.
- **Extraction and parsing:** use a Qwen3-scale instruct model with JSON-schema constrained decoding for (s, r, o, polarity) and question-to-relation-path parsing. Keep the regex templates as a high-precision fast path and as a regression test.
- **Integrity:** persist the JSONL hash-chain head (or a Delta table version plus row hashes) in a separate audit table. Keep quarantine as its own table that requires review or corroboration before claims are promoted.

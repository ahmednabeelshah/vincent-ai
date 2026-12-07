"""Memory subsystem foundations: text utilities, record types with integrity hashes, and hybrid retrieval.

Implemented here: tokenisation/stemming, Provenance/Episode/Claim/Fact/Procedure records, BM25 + hashed dense
retrieval with RRF fusion, and an adaptive retrieval controller. Also: WriteGuard (security), Bayesian conflict resolution
(conflict) and MemoryStore (store: guarded writes, dedupe, consolidation, forgetting, integrity).
"""
from .records import Claim, Episode, Fact, Procedure, Provenance, Trust, canonical_json, content_hash
from .retrieval import (AdaptiveRetriever, BM25Index, DenseIndex, Hit, HybridRetriever, classify_query, recall_at_k,
                        reciprocal_rank, rrf)
from .conflict import resolve
from .security import WriteGuard
from .store import MemoryStore
from .text import count_tokens, entity_mentions, norm_entity, split_sentences, stem, tokenize

__all__ = ["Claim", "Episode", "Fact", "Procedure", "Provenance", "Trust", "canonical_json", "content_hash",
           "AdaptiveRetriever", "BM25Index", "DenseIndex", "Hit", "HybridRetriever", "classify_query", "recall_at_k",
           "reciprocal_rank", "rrf", "count_tokens", "entity_mentions", "norm_entity", "split_sentences", "stem", "tokenize"]

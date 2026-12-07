"""vincent.memory: hierarchical, provenance-aware long-term memory (ws_memory). See docs/research/ws_memory.md.

Tiers: working -> episodic (store.EpisodicMemory) -> semantic (knowledge.SemanticMemory + KnowledgeGraph), plus
procedural memory, consolidation, conflict resolution, compression, write guarding and integrity-checked persistence.
"""
from .compression import Compressed, answer_retained, compress, random_select, truncate_head
from .consolidation import Consolidator, TripleExtractor
from .knowledge import ConflictResolver, Contradiction, KnowledgeGraph, RelationSchema, SemanticMemory
from .procedural import ProceduralMemory, wilson_lower
from .records import Claim, Episode, Fact, Procedure, Provenance, Trust, canonical_json, content_hash
from .retrieval import (AdaptiveRetriever, BM25Index, DenseIndex, Hit, HybridRetriever, classify_query, recall_at_k,
                        reciprocal_rank, rrf)
from .store import EpisodicMemory, ProvenanceError, WriteGuard, verify_jsonl, verify_sqlite
from .system import Answer, MemoryConfig, MemorySystem, parse_question
from .text import count_tokens, entity_mentions, norm_entity, split_sentences, stem, tokenize

__all__ = ["Compressed", "answer_retained", "compress", "random_select", "truncate_head", "Consolidator", "TripleExtractor",
           "ConflictResolver", "Contradiction", "KnowledgeGraph", "RelationSchema", "SemanticMemory", "ProceduralMemory",
           "wilson_lower", "Claim", "Episode", "Fact", "Procedure", "Provenance", "Trust", "canonical_json", "content_hash",
           "AdaptiveRetriever", "BM25Index", "DenseIndex", "Hit", "HybridRetriever", "classify_query", "recall_at_k",
           "reciprocal_rank", "rrf", "EpisodicMemory", "ProvenanceError", "WriteGuard", "verify_jsonl", "verify_sqlite",
           "Answer", "MemoryConfig", "MemorySystem", "parse_question", "count_tokens", "entity_mentions", "norm_entity",
           "split_sentences", "stem", "tokenize"]

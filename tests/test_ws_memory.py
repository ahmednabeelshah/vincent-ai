"""Tests for the memory foundations: text utils, records and hashing, BM25/dense/hybrid retrieval, adaptive controller."""
import math

import numpy as np

from vincent.memory import (AdaptiveRetriever, BM25Index, Claim, DenseIndex, Episode, HybridRetriever, Procedure,
                            Provenance, Trust, classify_query, content_hash, count_tokens, entity_mentions, norm_entity,
                            recall_at_k, reciprocal_rank, rrf, split_sentences, stem, tokenize)

DOCS = ["Alice lives in Paris and works at Acme.", "Bob moved to Berlin last year.", "Carol works at Globex in Madrid.",
        "The weather in Oslo is cold in winter.", "Dave lives in Rome.", "Erin was born in Lisbon."]


def test_stemmer_conflates_inflections():
    assert stem("lives") == stem("lived") == stem("living") == stem("live") == "liv"
    assert stem("moves") == stem("moved") == "mov"
    assert stem("cities") == "city"


def test_tokenize_drops_stopwords_and_possessive():
    t = tokenize("Where does Alice's sister live?")
    assert "where" not in t and "alic" in t and "liv" in t
    assert "the" in tokenize("the", keep_stopwords=True)


def test_text_helpers():
    assert count_tokens("Hi, there!") == 4
    assert split_sentences("A b. C d! E f?") == ["A b.", "C d!", "E f?"]
    assert norm_entity("  Alice   Smith's ") == "alice smith"
    assert entity_mentions("Where does Alice Smith live?") == ["Alice Smith"]


def test_content_hash_is_canonical_and_detects_tampering():
    assert content_hash({"a": 1, "b": 2}) == content_hash({"b": 2, "a": 1})
    assert content_hash({"a": 1}) != content_hash({"a": 2})
    assert len(content_hash("x")) == 64


def test_record_roundtrip():
    p = Provenance("alice", Trust.HIGH, 5.0, "doc1", True)
    assert Provenance.from_dict(p.to_dict()) == p
    e = Episode("e1", "hello", 1.0, p, meta={"k": 1})
    assert Episode.from_dict(e.to_dict()) == e
    c = Claim("Alice", "lives_in", "Paris", "bob", Trust.STANDARD, 2.0, polarity=-1)
    assert Claim.from_dict(c.to_dict()) == c and c.key == ("alice", "lives_in")
    pr = Procedure("p1", "sum", "adds", "{a}+{b}", provenance=p)
    assert Procedure.from_dict(pr.to_dict()) == pr


def test_bm25_formula_matches_manual():
    ix = BM25Index(k1=1.2, b=0.75)
    for d in DOCS:
        ix.add(d)
    q = "Paris"
    s = ix.scores(q)
    n, df = len(DOCS), 1
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    tf, dl = 1, len(tokenize(DOCS[0]))
    avg = sum(len(tokenize(d)) for d in DOCS) / n
    want = idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * dl / avg))
    assert abs(s[0] - want) < 1e-5 and s.argmax() == 0 and (s[1:] == 0).all()


def test_tombstone_removal_updates_stats():
    ix = BM25Index()
    ids = [ix.add(d) for d in DOCS]
    ix.remove(ids[0])
    assert ix.n_alive == len(DOCS) - 1 and ix.scores("Paris").max() == 0.0
    ix.remove(ids[0])   # idempotent
    assert ix.n_alive == len(DOCS) - 1


def test_dense_finds_lexically_similar_and_masks_removed():
    d = DenseIndex(dim=256)
    for t in DOCS:
        d.add(t)
    assert d.search("Alice lives in Paris", 1)[0][0] == 0
    d.remove(0)
    assert all(i != 0 for i, _ in d.search("Alice lives in Paris", 3))


def test_rrf_prefers_documents_ranked_by_both():
    out = dict(rrf([[1, 2, 3], [3, 2, 9]]))
    assert out[2] > out[1] and out[2] > out[9]
    assert abs(out[2] - (1 / 62 + 1 / 62)) < 1e-12


def test_hybrid_retrieval_and_modes():
    r = HybridRetriever(dim=256)
    for d in DOCS:
        r.add(d)
    assert r.search("Where does Alice live?", 3)[0].idx == 0
    assert r.search("Carol Madrid", 1, mode="bm25")[0].idx == 2
    assert r.search("Dave Rome", 1, mode="dense")[0].idx == 4
    r.remove(0)
    assert all(h.idx != 0 for h in r.search("Alice Paris", 6))


def test_metrics():
    assert recall_at_k([5, 2, 9], {2}, 1) == 0.0 and recall_at_k([5, 2, 9], {2}, 2) == 1.0
    assert reciprocal_rank([5, 2, 9], {9}) == 1 / 3 and reciprocal_rank([1], {2}) == 0.0


def test_query_classifier():
    assert classify_query("what is 12 * 7?") == "arithmetic"
    assert classify_query("hello there") == "chitchat"
    assert classify_query("How do I write a sorting function?") == "procedural"
    assert classify_query("How many people live in Paris?") == "aggregate"
    assert classify_query("Which country does Alice's employer's city belong to?") == "multihop"
    assert classify_query("Where does Dave live?") == "fact"


def test_adaptive_retriever_skips_unneeded_and_unknown():
    r = HybridRetriever(dim=256)
    for d in DOCS:
        r.add(d)
    known = {"alice", "bob", "carol", "dave", "erin"}
    a = AdaptiveRetriever(r, entity_known=lambda e: e in known)
    d, hits = a.retrieve("what is 3 + 4?")
    assert not d.retrieve and hits == []
    d, hits = a.retrieve("Where does Zed live?")
    assert not d.retrieve and "entities known" in d.reason
    d, hits = a.retrieve("Where does Alice live?")
    assert d.retrieve and hits and hits[0].idx == 0 and d.k >= 2


def test_adaptive_without_entity_index_uses_similarity():
    r = HybridRetriever(dim=256)
    for d in DOCS:
        r.add(d)
    a = AdaptiveRetriever(r)
    d, hits = a.retrieve("lives in Paris works at Acme")
    assert d.retrieve and hits[0].idx == 0
    d, _ = a.retrieve("quantum chromodynamics lattice gauge theory")
    assert not d.retrieve


def test_empty_index_is_safe():
    r = HybridRetriever(dim=64)
    assert r.search("anything") == []
    assert np.asarray(r.bm25.scores("x")).size == 0


def test_removed_documents_never_returned_even_when_k_exceeds_live_count():
    r = HybridRetriever(dim=64)
    ids = [r.add(d) for d in DOCS[:3]]
    r.remove(ids[0])
    for mode in ("hybrid", "dense", "bm25"):
        assert all(h.idx != ids[0] for h in r.search("Alice Paris Acme", 10, mode=mode))

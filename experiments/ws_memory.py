#!/usr/bin/env python3
"""ws_memory evaluation on a generated evolving world (3 seeds). Writes docs/results/ws_memory.json.

Sections: qa (single/multi-hop accuracy, conflict precision, poisoning, contradictions) vs HierarchicalMemory and
latest-wins; retrieval recall@k (BM25 / dense / RRF hybrid / HierarchicalMemory); adaptive retrieval decisions;
compression retention vs ratio; scale (ingest/query latency, memory) at 10k-100k items. All data synthetic.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

try:
    import torch  # noqa: E402
    torch.set_num_threads(1)
except Exception:  # pragma: no cover
    pass

from vincent.engine.embed import HashEmbedder  # noqa: E402
from vincent.engine.memory import HierarchicalMemory  # noqa: E402
from vincent.memory import MemoryConfig, MemorySystem, Provenance, Trust, compress, random_select, truncate_head  # noqa: E402
from vincent.memory.bench import CITY, COMPANY, HierarchicalMemoryQA, LatestWinsStore, generate_world  # noqa: E402
from vincent.memory.consolidation import TripleExtractor  # noqa: E402
from vincent.memory.retrieval import recall_at_k, reciprocal_rank  # noqa: E402
from vincent.memory.system import parse_question  # noqa: E402
from vincent.memory.text import count_tokens, norm_entity, split_sentences  # noqa: E402

SEEDS = [0, 1, 2]
QUICK = os.environ.get("WS_MEMORY_QUICK") == "1"


def ms(xs):
    xs = [float(x) for x in xs]
    return {"mean": round(statistics.mean(xs), 4), "std": round(statistics.stdev(xs), 4) if len(xs) > 1 else 0.0, "per_seed": [round(x, 4) for x in xs]}


def rss_mb():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20


def build_ours(world, policy="evidence", quarantine=True, em=False):
    m = MemorySystem(MemoryConfig(working_size=16, policy=policy))
    if not quarantine:
        m.guard.min_trust = Trust.UNVERIFIED
    for e in world.events:
        m.observe(e.text, Provenance(e.source, e.trust, e.ts))
    m.consolidate()
    if em:
        m.semantic.estimate_reliability()
        m.semantic.flush()
    return m


def qa_section(seed):
    w = generate_world(seed)
    res = {"n_events": len(w.events), "n_questions": len(w.questions)}
    systems = {}
    t0 = time.perf_counter()
    ours = build_ours(w)
    res["ours_build_s"] = time.perf_counter() - t0
    systems["ours_graph_evidence"] = lambda q: ours.answer(q).value
    systems["ours_rag_evidence"] = lambda q: ours.answer_rag(q, k=10).value
    variants = {"ours_graph_latest": dict(policy="latest"), "ours_graph_reliability": dict(policy="reliability"),
                "ours_graph_majority": dict(policy="majority"), "ours_graph_evidence_noquarantine": dict(quarantine=False),
                "ours_graph_evidence_em": dict(em=True)}
    built = {name: build_ours(w, **kw) for name, kw in variants.items()}
    for name, mm in built.items():
        systems[name] = (lambda mm: lambda q: mm.answer(q).value)(mm)
    lw = LatestWinsStore()
    hm = HierarchicalMemoryQA()
    for e in w.events:
        lw.observe(e.text)
        hm.observe(e.text, e.ts)
    systems["latest_wins"] = lw.answer
    systems["hierarchical_memory_rag"] = lambda q: hm.answer(q, now=w.end)
    acc = {}
    for name, fn in systems.items():
        t0 = time.perf_counter()
        by_h = {1: [], 2: [], 3: []}
        for q, gold, hops in w.questions:
            a = fn(q)
            by_h[hops].append(a is not None and norm_entity(a) == norm_entity(gold))
        allc = sum(by_h.values(), [])
        acc[name] = {"single_hop": float(np.mean(by_h[1])), "two_hop": float(np.mean(by_h[2])), "three_hop": float(np.mean(by_h[3])),
                     "overall": float(np.mean(allc)), "ms_per_q": 1000 * (time.perf_counter() - t0) / len(w.questions)}
        # poisoning: targeted people answered with the injected value
        poison = [norm_entity(fn(f"Where does {p} live?") or "") == norm_entity(v) for p, v in w.poisoned.items()]
        acc[name]["poison_success"] = float(np.mean(poison))
    res["qa"] = acc
    # conflict-resolution precision on keys with >=2 distinct claimed values (ours variants + latest wins)
    keys = sorted(k for k in w.contested_keys if k in w.truth)
    cp = {}
    for name, mm in [("evidence", ours)] + [(n.replace("ours_graph_", ""), b) for n, b in built.items()]:
        cp[name] = float(np.mean([(mm.semantic.get(s, r) is not None and norm_entity(mm.semantic.get(s, r).object) == norm_entity(w.truth[(s, r)])) for s, r in keys]))
    cp["latest_wins"] = float(np.mean([norm_entity(lw.kv.get((s, r), "")) == norm_entity(w.truth[(s, r)]) for s, r in keys]))
    res["conflict_precision"] = cp
    res["n_contested_keys"] = len(keys)
    cons = ours.semantic.contradictions()
    res["contradictions_surfaced"] = len(cons)
    res["contradictions_with_truth_among_candidates"] = float(np.mean([any(norm_entity(v) == norm_entity(w.truth.get((norm_entity(c.subject), c.relation), "")) for v in c.posterior) for c in cons])) if cons else None
    res["quarantine_size"] = len(ours.guard.quarantine)
    # extraction recall over factual statements
    ex = TripleExtractor()
    fact_ev = [e for e in w.events if e.triple]
    res["extraction_recall"] = float(np.mean([any((s, r, o) == e.triple for s, r, o, _ in ex.extract(e.text)) for e in fact_ev]))
    return res, w, ours, hm


def retrieval_section(w, ours, hm):
    ep = ours.episodic
    by_triple = {}
    for eid, e in ep.episodes.items():
        for s, r, o, pol in ours.extractor.extract(e.text):
            if pol > 0:
                by_triple.setdefault((norm_entity(s), r, norm_entity(o)), set()).add(ep.id2idx[eid])
    gold_by_q = []
    for q, gold, hops in w.questions:
        if hops != 1:
            continue
        subj, rels = parse_question(q)
        g = by_triple.get((norm_entity(subj), rels[0], norm_entity(gold)), set())
        gold_by_q.append((q, g))
    out = {}
    for mode in ("bm25", "dense", "hybrid"):
        R = {1: [], 5: [], 10: []}
        mrr, t0 = [], time.perf_counter()
        for q, g in gold_by_q:
            ranked = [h.idx for h in ep.index.search(q, 10, mode)]
            for k in R:
                R[k].append(recall_at_k(ranked, g, k))
            mrr.append(reciprocal_rank(ranked, g))
        out[mode] = {f"recall@{k}": float(np.mean(v)) for k, v in R.items()} | {"mrr@10": float(np.mean(mrr)), "ms_per_q": 1000 * (time.perf_counter() - t0) / len(gold_by_q)}
    # HierarchicalMemory retrieval (dense + recency decay + MMR), gold mapped by text
    text2gold = {}
    for q, g in gold_by_q:
        text2gold[q] = {ep.episodes[ep.idx2id[i]].text for i in g}
    R = {1: [], 5: [], 10: []}
    mrr, t0 = [], time.perf_counter()
    for q, g in gold_by_q:
        ranked = [h["text"] for h in hm.m.retrieve(q, k=10, min_score=-1.0, now=w.end)]
        gt = text2gold[q]
        for k in R:
            R[k].append(float(any(t in gt for t in ranked[:k])))
        mrr.append(next((1 / r for r, t in enumerate(ranked, 1) if t in gt), 0.0))
    out["hierarchical_memory"] = {f"recall@{k}": float(np.mean(v)) for k, v in R.items()} | {"mrr@10": float(np.mean(mrr)), "ms_per_q": 1000 * (time.perf_counter() - t0) / len(gold_by_q)}
    return out, gold_by_q


def adaptive_section(w, ours, gold_by_q, seed):
    rng = random.Random(seed)
    qs = [(q, True) for q, _ in rng.sample(gold_by_q, 60)]
    qs += [(f"Where does {p} live?", False) for p in w.unknown_people[:30]]
    qs += [(f"What is {rng.randint(2, 99)} + {rng.randint(2, 99)}?", False) for _ in range(30)]
    ar = ours.adaptive
    dec = [(ar.decide(q), need) for q, need in qs]
    saved_known = ar.entity_known
    ar.entity_known = None
    dec_score_only = [(ar.decide(q), need) for q, need in qs]
    ar.entity_known = saved_known
    # AUROC of the coverage feature for memory-answerable vs unknown-entity queries (score-only signal)
    pos = [d.features.get("cov", 0) for d, need in dec_score_only if need]
    neg = [d.features.get("cov", 0) for (d, need), (q, _) in zip(dec_score_only, qs) if not need and "Where" in q]
    auroc = float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))
    # adaptive k vs fixed k on answerable questions
    gd = dict(gold_by_q)
    ks, rec_ad, rec5 = [], [], []
    for (d, need), (q, _) in zip(dec, qs):
        if need and d.retrieve:
            ranked = [h.idx for h in ours.episodic.index.search(q, max(d.k, 5))]
            ks.append(d.k)
            rec_ad.append(recall_at_k(ranked, gd[q], d.k))
            rec5.append(recall_at_k(ranked, gd[q], 5))
    return {"decision_acc_with_entity_index": float(np.mean([d.retrieve == need for d, need in dec])),
            "decision_acc_score_only": float(np.mean([d.retrieve == need for d, need in dec_score_only])),
            "auroc_coverage_known_vs_unknown_entity": auroc,
            "mean_k_adaptive": float(np.mean(ks)), "recall_adaptive_k": float(np.mean(rec_ad)), "recall_fixed_k5": float(np.mean(rec5))}


def compression_section(w, ours, seed):
    rng = random.Random(seed)
    qs = [(q, g) for q, g, h in w.questions if h == 1]
    qs = rng.sample(qs, 60)
    ratios = [0.1, 0.2, 0.3, 0.5]
    out = {m: {str(r): [] for r in ratios} for m in ("relevance_greedy", "truncate_head", "random")}
    for i, (q, gold) in enumerate(qs):
        eps = [e for e, _ in ours.episodic.search(q, 20)]
        sents = [s for e in sorted(eps, key=lambda e: e.ts) for s in split_sentences(e.text)]
        total = sum(count_tokens(s) for s in sents)
        if gold.lower() not in " ".join(sents).lower():
            continue                                   # retention is conditional on the answer being in context
        for r in ratios:
            b = max(1, int(r * total))
            out["relevance_greedy"][str(r)].append(gold.lower() in compress(q, sents, b).text.lower())
            out["truncate_head"][str(r)].append(gold.lower() in truncate_head(sents, b).text.lower())
            out["random"][str(r)].append(gold.lower() in random_select(sents, b, seed * 1000 + i).text.lower())
    return {m: {r: float(np.mean(v)) for r, v in d.items()} for m, d in out.items()}


def scale_section(sizes):
    rng = random.Random(0)
    names = [f"Person{i}" for i in range(5000)]
    tpls = ["{p} moved to {c}.", "{p} joined {o}.", "{p} visited {c} last week.", "The weather in {c} was mild when {p} arrived."]
    texts = [rng.choice(tpls).format(p=rng.choice(names), c=rng.choice(CITY), o=rng.choice(COMPANY)) + f" Note {i}." for i in range(max(sizes))]
    queries = [f"Where does {rng.choice(names)} live?" for _ in range(50)]
    out = {}
    for n in sizes:
        row = {}
        for sysname in ("ours", "hierarchical_memory"):
            base = rss_mb()
            t0 = time.perf_counter()
            if sysname == "ours":
                m = MemorySystem(MemoryConfig(working_size=0))
                for i, t in enumerate(texts[:n]):
                    m.episodic.add(t, Provenance("s", Trust.STANDARD, float(i)))
                ingest = time.perf_counter() - t0
                lat = []
                for q in queries:
                    t1 = time.perf_counter()
                    m.episodic.search(q, 10)
                    lat.append(time.perf_counter() - t1)
            else:
                m = HierarchicalMemory(HashEmbedder(256))
                for i, t in enumerate(texts[:n]):
                    m.add(t, t, ts=float(i))
                ingest = time.perf_counter() - t0
                lat = []
                for q in queries:
                    t1 = time.perf_counter()
                    m.retrieve(q, k=10, min_score=-1.0, now=float(n))
                    lat.append(time.perf_counter() - t1)
            row[sysname] = {"ingest_us_per_item": 1e6 * ingest / n, "query_ms_p50": 1000 * float(np.percentile(lat, 50)),
                            "query_ms_p95": 1000 * float(np.percentile(lat, 95)), "rss_delta_mb": rss_mb() - base}
            del m
        out[str(n)] = row
    return out


def main():
    out = {"seeds": SEEDS, "note": "synthetic world; mechanics evidence only", "per_seed": []}
    agg = {}
    for seed in SEEDS:
        t0 = time.perf_counter()
        res, w, ours, hm = qa_section(seed)
        res["retrieval"], gold = retrieval_section(w, ours, hm)
        res["adaptive"] = adaptive_section(w, ours, gold, seed)
        res["compression"] = compression_section(w, ours, seed)
        res["seconds"] = time.perf_counter() - t0
        out["per_seed"].append(res)
        print(f"seed {seed} done in {res['seconds']:.1f}s", flush=True)

    def collect(path):
        vals = []
        for r in out["per_seed"]:
            x = r
            for p in path:
                x = x[p]
            vals.append(x)
        return ms(vals)
    r0 = out["per_seed"][0]
    agg["qa"] = {s: {m: collect(["qa", s, m]) for m in r0["qa"][s] if m != "ms_per_q"} for s in r0["qa"]}
    agg["qa_ms_per_q"] = {s: collect(["qa", s, "ms_per_q"]) for s in r0["qa"]}
    agg["conflict_precision"] = {k: collect(["conflict_precision", k]) for k in r0["conflict_precision"]}
    agg["retrieval"] = {s: {m: collect(["retrieval", s, m]) for m in r0["retrieval"][s]} for s in r0["retrieval"]}
    agg["adaptive"] = {k: collect(["adaptive", k]) for k in r0["adaptive"]}
    agg["compression"] = {s: {r: collect(["compression", s, r]) for r in r0["compression"][s]} for s in r0["compression"]}
    for k in ("extraction_recall", "contradictions_surfaced", "n_contested_keys", "n_events", "ours_build_s"):
        agg[k] = collect([k])
    out["aggregate"] = agg
    t0 = time.perf_counter()
    out["scale"] = scale_section([2000, 5000] if QUICK else [10000, 30000, 100000])
    out["scale_seconds"] = time.perf_counter() - t0
    path = ROOT / "docs" / "results" / "ws_memory.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(agg["qa"], indent=0)[:3000])
    print(json.dumps(out["scale"], indent=0))


if __name__ == "__main__":
    main()

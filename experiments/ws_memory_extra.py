"""ws_memory_extra: (1) multi-hop QA via KnowledgeGraph vs iterative raw retrieval; (2) compression gold-sentence
retention vs head truncation / random selection. 3 seeds. Writes docs/results/ws_memory_extra.json."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vincent.memory import HybridRetriever, MemoryStore, Provenance, Trust
from vincent.memory.compression import compress, random_select, truncate_head
from vincent.memory.extract import extract_claims
from vincent.memory.graph import graph_from_store
from vincent.memory.text import count_tokens, norm_entity

DAY = 86400.0
CITY = [f"Cit{chr(97 + i)}ville" for i in range(20)]
COUNTRY = ["Norvia", "Estrada", "Calvaria", "Montreux", "Belisar"]
COMPANY = [f"Corp{chr(65 + i)}" for i in range(15)]
PEOPLE = [f"Pers{chr(65 + i)}{chr(97 + j)}" for i in range(6) for j in range(6)]


def world(seed):
    rng = random.Random(seed)
    ev, truth = [], {}
    cc = {c: rng.choice(COUNTRY) for c in CITY}
    hq = {c: rng.choice(CITY) for c in COMPANY}
    for rel, tab in (("located_in", cc), ("headquartered_in", hq)):
        for s, o in tab.items():
            truth[(s, rel)] = o
            for _ in range(2):
                ev.append((rng.uniform(0, 100) * DAY, f"{s} is {'a city in' if rel == 'located_in' else 'headquartered in'} {o}.", "atlas"))
    for p in PEOPLE:
        for rel, pool, tpl in (("lives_in", CITY, "{s} moved to {o}."), ("works_for", COMPANY, "{s} joined {o}.")):
            old, new = rng.sample(pool, 2)
            truth[(p, rel)] = new
            ev.append((10 * DAY, tpl.format(s=p, o=old), "registry"))
            ev.append((300 * DAY, tpl.format(s=p, o=new), "registry"))
            ev.append((310 * DAY, tpl.format(s=p, o=new), "registry2"))
            ev.append((200 * DAY, tpl.format(s=p, o=old), "newswire"))
            ev.append((320 * DAY, tpl.format(s=p, o=rng.choice([x for x in pool if x != new])), "forum"))
    ev.sort()
    qs = []
    for p in PEOPLE:
        c, e = truth[(p, "lives_in")], truth[(p, "works_for")]
        qs += [(p, ["lives_in"], c), (p, ["lives_in", "located_in"], cc[c]),
               (p, ["works_for", "headquartered_in"], hq[e]), (p, ["works_for", "headquartered_in", "located_in"], cc[hq[e]])]
    return ev, qs


def run_qa(seed):
    ev, qs = world(seed)
    store = MemoryStore(half_life=180 * DAY)
    trust = {"atlas": Trust.STANDARD, "registry": Trust.STANDARD, "registry2": Trust.STANDARD,
             "newswire": Trust.LOW, "forum": Trust.LOW}
    ret, texts = HybridRetriever(), []
    for ts, t, src in ev:
        store.write(t, Provenance(src, trust[src], ts), claims=extract_claims(t))
        ret.add(t)
        texts.append(t)
    store.consolidate(400 * DAY)
    g = graph_from_store(store)
    acc = {h: {"graph": [], "chained_store_fact": [], "iter_retrieval": []} for h in (1, 2, 3)}
    for s, rels, gold in qs:
        a = g.follow(s, rels)
        acc[len(rels)]["graph"].append(a is not None and norm_entity(a[0]) == norm_entity(gold))
        cur2, ok2 = s, True
        for r in rels:
            f = store.fact(cur2, r)
            if f is None:
                ok2 = False
                break
            cur2 = f.object
        acc[len(rels)]["chained_store_fact"].append(ok2 and norm_entity(cur2) == norm_entity(gold))
        cur, ok = s, True
        for r in rels:  # baseline: newest of top-8 retrieved episodes about (entity, relation); no conflict resolution
            cands = []
            for h in ret.search(f"{cur} {r.replace('_', ' ')}", k=8):
                cl = [c for c in extract_claims(texts[h.idx]) if norm_entity(c[0]) == norm_entity(cur) and c[1] == r]
                if cl:
                    cands.append((ev[h.idx][0], cl[0][2]))
            if not cands:
                ok = False
                break
            cur = max(cands)[1]
        acc[len(rels)]["iter_retrieval"].append(ok and norm_entity(cur) == norm_entity(gold))
    return {str(h): {k: float(np.mean(v)) for k, v in d.items()} for h, d in acc.items()}


def run_comp(seed, ratios=(0.2, 0.4)):
    rng = random.Random(seed)
    out = {r: {"compress": [], "head": [], "random": []} for r in ratios}
    for _ in range(60):
        n = 40
        p, ans = rng.choice(PEOPLE), rng.choice(CITY)
        filler = " and talked about the weather and lunch and the long train ride home".split(" and ")
        sents = [f"{p if rng.random() < 0.3 else rng.choice(PEOPLE)} visited {rng.choice(CITY)} last week"
                 + " and".join([""] + filler[:rng.randint(0, 3)]) + "." for _ in range(n)]
        sents[rng.randrange(n)] = f"{p} lives in {ans}" + rng.choice(["", " according to the registry", " as filed last spring by the clerk"]) + "."
        q = f"Where does {p} live?"
        gold = f"{p} lives in {ans}"
        total = sum(count_tokens(s) for s in sents)
        for r in ratios:
            b = int(r * total)
            out[r]["compress"].append(gold in compress(q, sents, b).text)
            out[r]["head"].append(gold in truncate_head(sents, b).text)
            out[r]["random"].append(gold in random_select(sents, b, rng.randrange(10 ** 6)).text)
    return {str(r): {k: float(np.mean(v)) for k, v in d.items()} for r, d in out.items()}


def agg(runs):
    if isinstance(runs[0], dict):
        return {k: agg([x[k] for x in runs]) for k in runs[0]}
    return {"mean": float(np.mean(runs)), "std": float(np.std(runs))}


if __name__ == "__main__":
    t0 = time.time()
    seeds = [0, 1, 2]
    res = {"experiment": "ws_memory_extra", "seeds": seeds,
           "multihop_qa_accuracy_by_hops": agg([run_qa(s) for s in seeds]),
           "compression_gold_sentence_retention_by_ratio": agg([run_comp(s) for s in seeds])}
    res["seconds"] = time.time() - t0
    json.dump(res, open("docs/results/ws_memory_extra.json", "w"), indent=1)
    print(json.dumps(res, indent=1))

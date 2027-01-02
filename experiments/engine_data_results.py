#!/usr/bin/env python3
"""Measured results for router / adaptive compute / data factory / memory. All inputs are synthetic or simulated (see docs/RESULTS.md)."""
import json, random, statistics, sys, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
import orchestrator, memory_store
from vincent.datafactory import Decontaminator, process, synth
from vincent.engine import IntelligenceEngine
from vincent.engine.embed import HashEmbedder
from vincent.engine.memory import HierarchicalMemory
from vincent.engine.mocks import SimSolver
from vincent.engine.reasoning import Calibrator
from vincent.engine.router import NeuralRouter, ece
from vincent.evalab import build_suite

out = {}
# 1. router: regex vs trained, held-out seed, 3 coarse classes (synthetic prompts; templates shared across seeds => in-distribution)
MAP = {"math": "reasoning", "logic": "reasoning", "code": "coding"}
def lab(seed, n):
    ts = build_suite(n, seed=seed); return [t.prompt for t in ts], [MAP.get(t.domain, "general") for t in ts]
Xtr, ytr = lab(11, 100); Xva, yva = lab(12, 40); Xte, yte = lab(13, 60)
rx_map = {"pro_code": "coding", "coding": "coding", "reasoning": "reasoning", "summarization": "general", "fast_chat": "general", "general": "general"}
rx = [rx_map[orchestrator.classify_intent(x)] for x in Xte]
r = NeuralRouter(["reasoning", "coding", "general"], hidden=32); r.fit(Xtr, ytr, epochs=40, val=(Xva, yva))
pred = [r.classes[i] for i in r.proba(Xte).argmax(1)]
conf = r.proba(Xte).max(1)
out["router"] = {"n_test": len(yte), "regex_acc": float(np.mean([a == b for a, b in zip(rx, yte)])), "neural_acc": float(np.mean([a == b for a, b in zip(pred, yte)])),
                 "temperature": r.T, "ece": ece(conf, [a == b for a, b in zip(pred, yte)])}
# 2. adaptive compute (simulated solver with known error structure)
rng = random.Random(0)
tasks = []
for _ in range(400):
    hard = rng.random() < .5
    a, b, c = (rng.randint(41, 99), rng.randint(41, 99), rng.randint(1, 50)) if hard else (rng.randint(2, 30), rng.randint(2, 30), rng.randint(1, 50))
    tasks.append((f"Compute {a} * {b} + {c}. Show steps then 'Final answer'.", str(a * b + c), hard))
def run(effort, subset=None):
    eng = IntelligenceEngine(SimSolver(seed=1), verifier=SimSolver(seed=9)); ok = calls = n = 0; confs = []; cor = []
    for q, g, h in tasks:
        if subset is not None and h != subset: continue
        res = eng.solve(q, effort=effort); ok += res.answer == g; calls += res.calls; n += 1; confs.append(res.confidence); cor.append(res.answer == g)
    return {"acc": ok / n, "calls_per_task": calls / n, "n": n}, confs, cor
tiers = {}
for e in ("none", "low", "medium", "high"):
    tiers[e] = {"all": run(e)[0], "easy": run(e, False)[0], "hard": run(e, True)[0]}
out["adaptive_compute_simulated"] = tiers
_, cf, co = run("medium"); half = len(cf) // 2
cal = Calibrator().fit(cf[:half], co[:half])
out["calibration_simulated"] = {"ece_raw": ece(cf[half:], co[half:]), "ece_platt": ece([cal(c) for c in cf[half:]], co[half:])}
# 3. data factory
with tempfile.TemporaryDirectory() as d:
    dc = Decontaminator(8); dc.add_tasks(build_suite(200, seed=1_000_003))
    t0 = time.time(); stats = process(synth.generate(3000, langs=["en", "es", "ur", "zh"]), Path(d), decon=dc); dt = time.time() - t0
    rows = [json.loads(l) for l in (Path(d) / "accepted.jsonl").read_text().splitlines()]
    from collections import Counter
    out["data_factory"] = {**stats, "seconds": round(dt, 1), "accepted_by_domain": dict(Counter(r["domain"] for r in rows)), "accepted_by_lang": dict(Counter(r["lang"] for r in rows)),
                           "contaminated_kept": dc.overlap_report([r["prompt"] for r in rows])["contaminated"]}
# 4. memory: new vs old store
random.seed(0); np.random.seed(0)
texts = [f"task {i} " + " ".join(random.choices("alpha beta gamma delta eps zeta eta theta iota kappa".split(), k=8)) for i in range(2000)]
hm = HierarchicalMemory(HashEmbedder(512)); t0 = time.perf_counter()
for t in texts: hm.add(t, "answer")
add_new = (time.perf_counter() - t0) / len(texts) * 1000
t0 = time.perf_counter()
for _ in range(50): hm.retrieve("alpha beta gamma task")
search_new = (time.perf_counter() - t0) / 50 * 1000
st = memory_store.LocalStore(Path("/tmp/vincent_mem_bench.jsonl")); st._records = []
vecs = [np.random.rand(512).tolist() for _ in range(2000)]
t0 = time.perf_counter()
for t, v in zip(texts, vecs): st.add(memory_store.make_record(t, "answer" * 20, "c", [], v))
add_old = (time.perf_counter() - t0) / len(texts) * 1000
q = np.random.rand(512).tolist(); t0 = time.perf_counter()
for _ in range(10): st.search(q, "alpha", 2)
search_old = (time.perf_counter() - t0) / 10 * 1000
Path("/tmp/vincent_mem_bench.jsonl").unlink(missing_ok=True)
out["memory_2000_items"] = {"add_ms_new": round(add_new, 3), "add_ms_old": round(add_old, 3), "search_ms_new": round(search_new, 3), "search_ms_old_300x512": round(search_old, 3)}
Path(ROOT / "docs/results/engine_data.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

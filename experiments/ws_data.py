"""ws_data experiment: throughput / acceptance / diversity of the sharded verified data factory, plus contamination and
LSH calibration studies. Writes docs/results/ws_data.json and data/samples/ws_data_sample.jsonl.

Run: nice -n 10 python experiments/ws_data.py [--n 40000]
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vincent.datafactory.generators import GENERATORS  # noqa: E402
from vincent.datafactory.scale import (BenchmarkIndex, FactoryConfig, MinHashLSH, build, candidate_prob,  # noqa: E402
                                       error_masses, optimal_params)
from vincent.evalab import build_suite  # noqa: E402


def export_benchmarks(d: Path) -> list:
    """Stand-in benchmark files: the repo's own synthetic eval suites (no real benchmark files exist locally)."""
    suite = build_suite(200)
    by = defaultdict(list)
    for t in suite:
        by[t.domain].append({"id": t.id, "question": t.prompt})
    out = []
    for dom, rows in by.items():
        p = d / f"evalab_{dom}.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        out.append({"path": str(p), "name": f"evalab_{dom}", "text_keys": ["question"]})
    return out


def diversity(rows: list) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[r["domain"]].append(r)
    out = {}
    for dom, rs in sorted(by.items()):
        rs = rs[:2000]
        toks = [w for r in rs for w in (r["prompt"] + " " + r["response"]).lower().split()]
        tri = [tuple(toks[i:i + 3]) for i in range(len(toks) - 2)]
        skel = {re.sub(r"\d+(?:\.\d+)?", "#", r["prompt"]) for r in rs}
        out[dom] = {"n": len(rs), "distinct_3gram_ratio": round(len(set(tri)) / max(1, len(tri)), 4),
                    "unique_templates": len({r["meta"]["template"] for r in rs}),
                    "unique_number_masked_prompts_ratio": round(len(skel) / len(rs), 4)}
    return out


def contamination_study(bench_files: list, seed: int = 0) -> dict:
    idx = BenchmarkIndex()
    items = []
    for b in bench_files:
        idx.add_jsonl(Path(b["path"]), b["name"], ["question"])
        items += [json.loads(l)["question"] for l in Path(b["path"]).read_text().splitlines()]
    rng = random.Random(seed)
    items = [t for t in items if len(t.split()) >= 20]
    rng.shuffle(items)
    items = items[:300]
    variants = {
        "verbatim_embedded": lambda w: "Here is a problem. " + " ".join(w) + " Solve it carefully.",
        "one_insertion": lambda w: " ".join(w[:len(w) // 2] + ["indeed"] + w[len(w) // 2:]),
        "insert_every_9": lambda w: " ".join(x + (" indeed" if i % 9 == 8 else "") for i, x in enumerate(w)),
        "substitute_every_7": lambda w: " ".join("thing" if i % 7 == 6 else x for i, x in enumerate(w)),
        "substitute_every_4": lambda w: " ".join("thing" if i % 4 == 3 else x for i, x in enumerate(w)),
    }
    res = {}
    for name, f in variants.items():
        methods = Counter()
        for t in items:
            h = idx.check(f(t.split()))
            methods[h.method if h else "missed"] += 1
        res[name] = {"recall": round(1 - methods["missed"] / len(items), 4), "by_method": dict(methods)}
    clean = []
    for i in range(3000):
        name = sorted(GENERATORS)[i % len(GENERATORS)]
        d = GENERATORS[name](random.Random(f"clean:{seed}:{i}"), 1 + i % 3)
        clean.append((name, d["prompt"] + "\n" + d["response"]))
    flagged = Counter(n for n, t in clean if idx.check(t))
    res["clean_generated_flag_rate"] = round(sum(flagged.values()) / len(clean), 4)
    res["clean_flagged_by_generator"] = dict(flagged)
    res["n_items"] = len(items)
    return res


def lsh_calibration(seed: int = 0) -> dict:
    """Empirical candidate probability vs theory 1-(1-J^r)^b for pairs of controlled Jaccard similarity."""
    lsh = MinHashLSH(128, 32, seed=seed)
    rng = random.Random(seed)
    vocab = [f"w{i}" for i in range(50000)]
    out = []
    for target in (0.3, 0.5, 0.6, 0.7, 0.8, 0.9):
        hits, est = 0, []
        for _ in range(150):
            # shingles = sets of 3-grams; build two docs of distinct tokens so each 3-gram is unique
            n = 200
            base = rng.sample(vocab, n + 2)
            k = int(round(n * 2 * target / (1 + target)))     # |A∩B| = k grams of n each -> J = k/(2n-k)
            a = base
            b = base[:k + 2] + rng.sample(vocab, n - k)
            sa, sb = lsh.signature(" ".join(a)), lsh.signature(" ".join(b))
            ga = {" ".join(a[i:i + 3]) for i in range(len(a) - 2)}
            gb = {" ".join(b[i:i + 3]) for i in range(len(b) - 2)}
            j = len(ga & gb) / len(ga | gb)
            kb = lsh.band_keys(np.stack([sa, sb]))
            hits += bool((kb[0] == kb[1]).any())
            est.append((float(np.mean(sa == sb)), j))
        jt = float(np.mean([e[1] for e in est]))
        out.append({"jaccard_true_mean": round(jt, 3), "minhash_estimate_mean": round(float(np.mean([e[0] for e in est])), 3),
                    "candidate_rate": round(hits / 150, 3), "theory": round(float(candidate_prob(jt, 32, 4)), 3)})
    fp, fn = error_masses(0.8, 32, 4)
    return {"b": 32, "r": 4, "points": out, "fp_mass_t0.8": round(fp, 4), "fn_mass_t0.8": round(fn, 4),
            "optimal_b_r_t0.8_equal_weights": optimal_params(0.8, 128)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40000)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="ws_data_"))
    results: dict = {"note": "Synthetic programmatic data on a shared 4-core CPU box (~17 concurrent agents); timings are noisy "
                             "lower bounds on per-core throughput. Benchmarks for contamination are the repo's own synthetic "
                             "eval suites (no public benchmark files available offline)."}
    try:
        bench = export_benchmarks(tmp)
        # ---- main run
        cfg = FactoryConfig(name="ws_data", out_dir=str(tmp / "main"), n_records=a.n, n_shards=16, workers=a.workers, seed=0,
                            benchmarks=bench, checkpoint_every=500)
        t = time.perf_counter()
        m, info = build(cfg)
        wall = time.perf_counter() - t
        st, cpu = info["stats"], info["stage_cpu_s"]
        map_cpu = sum(cpu.values())
        per_stage = {k: {"cpu_s": round(v, 2), "records_per_cpu_s": round(st["generated"] / v, 1) if v else None} for k, v in cpu.items()}
        per_rec_cpu = map_cpu / st["generated"]
        merge_s = sum(v for k, v in info["merge"].items() if k.endswith("_s"))
        eff = map_cpu / (info["map_wall_s"] * a.workers)
        extrap = {}
        for n in (1_000_000, 10_000_000):
            map_h = n * per_rec_cpu / (16 * min(1.0, eff)) / 3600
            merge_h = merge_s * (n / a.n) * np.log2(n) / np.log2(a.n) / 3600
            extrap[f"{n}"] = {"map_hours_16_cores": round(map_h, 3), "merge_hours_single_process": round(merge_h, 3),
                              "signature_bytes": n * 128 * 8, "band_key_bytes": n * 32 * 8}
        rows = [json.loads(l) for s in m.shards for l in (Path(cfg.out_dir) / s["file"]).read_text().splitlines()]
        dom_gen, dom_kept = Counter(), Counter()
        for g in cfg.gen_names():
            dom_gen[GENERATORS[g].domain] += sum(1 for i in range(a.n) if cfg.gen_names()[i % len(cfg.gen_names())] == g)
        acc = {d: {"generated": dom_gen[d], "verified_kept_map": st.get(f"kept:{d}", 0),
                   "rej_unverified": st.get(f"rej_unverified:{d}", 0), "final_after_near_dedupe": m.stats["per_domain"].get(d, 0)}
               for d in sorted(dom_gen)}
        results["main"] = {"n_records": a.n, "workers": a.workers, "n_shards": 16, "wall_s": round(wall, 2),
                           "map_wall_s": round(info["map_wall_s"], 2), "map_cpu_s": round(map_cpu, 2),
                           "parallel_efficiency": round(eff, 3), "end_to_end_records_per_wall_s": round(a.n / wall, 1),
                           "per_stage": per_stage, "merge": {k: round(v, 3) if isinstance(v, float) else v for k, v in info["merge"].items()},
                           "stats": st, "manifest": {"version": m.version, "dataset_hash": m.dataset_hash, "shards": len(m.shards),
                                                     **m.stats}, "per_domain": acc, "extrapolation": extrap,
                           "diversity": diversity(rows)}
        # ---- sample (<= 5 MB): 25 per generator, round-robin
        per = defaultdict(list)
        for r in rows:
            if len(per[r["provenance"]["generator"]]) < 25:
                per[r["provenance"]["generator"]].append(r)
        samp = ROOT / "data" / "samples" / "ws_data_sample.jsonl"
        samp.parent.mkdir(parents=True, exist_ok=True)
        samp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for g in sorted(per) for r in per[g]), encoding="utf-8")
        results["sample"] = {"path": "data/samples/ws_data_sample.jsonl", "records": sum(map(len, per.values())),
                             "bytes": samp.stat().st_size}
        # ---- acceptance across 3 seeds (smaller runs)
        seeds = {}
        for s in (1, 2, 3):
            c = FactoryConfig(name=f"s{s}", out_dir=str(tmp / f"seed{s}"), n_records=3400, n_shards=4, workers=a.workers, seed=s,
                              benchmarks=bench)
            ms, inf = build(c)
            seeds[s] = {"verified_rate": inf["stats"].get("kept", 0) / inf["stats"]["generated"],
                        "final_rate": ms.stats["final_records"] / inf["stats"]["generated"],
                        "per_domain_final": ms.stats["per_domain"]}
        doms = sorted({d for v in seeds.values() for d in v["per_domain_final"]})
        results["seeds"] = {
            "verified_rate_mean_std": [round(float(np.mean([v["verified_rate"] for v in seeds.values()])), 4),
                                       round(float(np.std([v["verified_rate"] for v in seeds.values()])), 4)],
            "final_rate_mean_std": [round(float(np.mean([v["final_rate"] for v in seeds.values()])), 4),
                                    round(float(np.std([v["final_rate"] for v in seeds.values()])), 4)],
            "per_domain_final_mean_std": {d: [round(float(np.mean([v["per_domain_final"].get(d, 0) for v in seeds.values()])), 1),
                                              round(float(np.std([v["per_domain_final"].get(d, 0) for v in seeds.values()])), 1)] for d in doms}}
        results["contamination"] = contamination_study(bench)
        results["lsh_calibration"] = lsh_calibration()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out = ROOT / "docs" / "results" / "ws_data.json"
    out.write_text(json.dumps(results, indent=1, default=str))
    print(json.dumps({k: results[k] for k in ("sample", "seeds")}, indent=1))
    print(json.dumps(results["main"]["per_domain"], indent=1))


if __name__ == "__main__":
    main()

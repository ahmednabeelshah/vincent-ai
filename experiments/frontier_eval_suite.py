"""Workstream 5: validate the frontier held-out suite (CPU, no model).

Measures:
* checker validity: oracle replies must pass 100% of items, on every seed;
* gameability: shortcut heuristics and random well-formed replies (should stay near chance);
* contamination resistance: 8-gram containment of every item against the training corpora
  (data/corpus/v1/train.jsonl, data/corpus/v2/train.jsonl), exact-prompt overlap across seeds, canary present;
* invariance tooling: original vs renamed-surface variants (baselines only: harness check);
* objective difficulty proxies per level (search-space / solver work), not model accuracy.

Run: OMP_NUM_THREADS=1 python experiments/frontier_eval_suite.py -> docs/results/frontier_eval_suite.json
"""
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vincent.evalsuite import contamination as CT, frontier as F  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = [0, 1, 2]
N = 24


def difficulty_proxies(insts):
    out = {}
    for inst in insts:
        f, lv = inst.family, inst.meta["level"]
        d = out.setdefault(f, {}).setdefault(str(lv), [])
        if f == "plan.keys":
            d.append(inst.payload["gold_len"])
        elif f == "math.recurrence":
            d.append(inst.meta["nums"][-1])                       # n (number of recurrence steps)
        elif f == "math.lattice":
            a, b, c, n, x = inst.meta["nums"]
            d.append(n)
        elif f == "reason.deduction":
            d.append(len(inst.meta["names"]))
        elif f == "selfcorrect.locate":
            d.append(inst.messages[0]["content"].count("Step "))
        elif f == "code.spec":
            d.append(len(inst.payload["cases"]))
        else:
            d.append(len(inst.messages[0]["content"]))
    return {f: {lv: sum(v) / len(v) for lv, v in levels.items()} for f, levels in out.items()}


def main():
    t0 = time.perf_counter()
    res = {"what": "Suite validation with non-model baselines; no model was evaluated (see handoff for the blocker).",
           "version": F.FRONTIER_VERSION, "seeds": SEEDS, "n_per_family": N, "families": list(F.FAMILIES)}
    all_insts = []
    per_seed = {}
    for seed in SEEDS:
        insts = F.build(seed, N)
        all_insts += insts
        per_seed[seed] = {}
        for b in (F.OracleBackend(), F.ShortcutBackend(), F.RandomBackend()):
            per_seed[seed][b.id] = F.summarize(F.evaluate(b, insts, seed))
    res["baselines"] = {}
    for bid in ("oracle", "shortcut", "random"):
        rows = []
        for seed in SEEDS:
            rows += F.evaluate({"oracle": F.OracleBackend(), "shortcut": F.ShortcutBackend(),
                                "random": F.RandomBackend()}[bid], F.build(seed, N), seed)
        res["baselines"][bid] = F.summarize(rows)
    res["oracle_all_seeds_perfect"] = all(per_seed[s]["oracle"]["overall"]["acc"] == 1.0 for s in SEEDS)
    hashes = [hashlib.sha256(i.text.encode()).hexdigest() for i in all_insts]
    res["exact_prompt_duplicates_across_seeds"] = len(hashes) - len(set(hashes))
    res["canary_in_every_item_meta"] = all(i.meta.get("canary") == CT.CANARY for i in all_insts)
    res["invariance_oracle"] = F.invariance(F.OracleBackend(), 0, 8)
    res["invariance_shortcut"] = F.invariance(F.ShortcutBackend(), 0, 8)
    res["difficulty_proxies_mean_by_level"] = difficulty_proxies(all_insts)
    cont = {}
    for name in ("v1", "v2"):
        path = os.path.join(ROOT, "data", "corpus", name, "train.jsonl")
        if not os.path.exists(path):
            cont[name] = "missing"
            continue
        t = time.perf_counter()
        idx = CT.NgramIndex.from_jsonl(path)
        rep = CT.ngram_report(all_insts, idx)
        cont[name] = {"corpus_rows": rep["corpus_rows"], "suites": rep["suites"],
                      "flagged": len(rep["flagged_items"]), "seconds": time.perf_counter() - t}
        del idx
    res["contamination_8gram"] = cont
    res["wall_seconds"] = time.perf_counter() - t0
    out = os.path.join(ROOT, "docs", "results", "frontier_eval_suite.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=1, default=str)
    print(json.dumps({k: res[k] for k in ("oracle_all_seeds_perfect", "exact_prompt_duplicates_across_seeds",
                                          "canary_in_every_item_meta", "invariance_oracle", "invariance_shortcut")},
                     indent=1))
    for bid, s in res["baselines"].items():
        print(bid, round(s["overall"]["acc"], 3), {k: round(v["acc"], 3) for k, v in s["by_family"].items()},
              s.get("calibration"))
    print(json.dumps(cont, indent=1)[:2000])
    print("difficulty", json.dumps(res["difficulty_proxies_mean_by_level"]))


if __name__ == "__main__":
    main()

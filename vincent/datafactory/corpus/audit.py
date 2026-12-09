"""Audit a built corpus: re-verify EVERY item, measure structural diversity, near-duplicates and difficulty.

    python -m vincent.datafactory.corpus.audit --corpus data/corpus/v1 --out docs/results/corpus_v1_audit.json

* correctness: every item's reference is re-checked by its reply verifier (code: the real per-case sandbox) and every
  non-code item is re-probed with the reward-hack replies (``verify.hack_probes``), which must all fail;
* diversity: :mod:`.diversity` signatures per family, template-inflation ratio, MinHash near-dup clusters;
* difficulty: raw solver-cost distribution per bucket (is bucket 1 trivial / are buckets degenerate).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

from .diversity import difficulty_profile, family_diversity
from .verify import check_reply, hack_probes


def _rows(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def reverify(items: List[Dict[str, Any]], workers: int = 4, check=check_reply, probes=hack_probes) -> Dict[str, Any]:
    def one(it):
        for attempt in range(4):                       # the sandbox may be busy: "skipped" is not a verdict
            ok, why = check(it["reference"], it)
            if not str(why).startswith("skipped"):
                break
            time.sleep(1 + attempt)
        leaks = []
        if it["verifier"]["kind"] != "code_cases":
            leaks = [n for n, r in probes(it).items() if check(r, it)[0]]
        return it["id"], it["family"], ok, why, leaks
    code = [it for it in items if it["verifier"]["kind"] == "code_cases"]
    other = [it for it in items if it["verifier"]["kind"] != "code_cases"]
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, other))
    res += [one(it) for it in code]                    # sandbox runs serially (capacity-limited)
    fails = [{"id": i, "why": w} for i, _, ok, w, _ in res if not ok]
    leaks = [{"id": i, "probes": lk} for i, _, _, _, lk in res if lk]
    return {"items": len(items), "reference_pass": sum(r[2] for r in res), "reference_failures": fails[:20],
            "n_reference_failures": len(fails), "hack_leaks": leaks[:20], "n_hack_leaks": len(leaks),
            "by_family_fail": dict(Counter(f for _, f, ok, _, _ in res if not ok))}


def audit(corpus: Path, *, workers: int = 4, verify_all: bool = True) -> Dict[str, Any]:
    tr, ev = _rows(Path(corpus) / "train.jsonl"), _rows(Path(corpus) / "eval.jsonl")
    out: Dict[str, Any] = {"corpus": str(corpus), "train": len(tr), "eval": len(ev)}
    if verify_all:
        out["correctness"] = {"train": reverify(tr, workers), "eval": reverify(ev, workers)}
    out["diversity_train"] = family_diversity(tr)
    out["diversity_eval"] = family_diversity(ev, minhash=False)
    out["difficulty_train"] = difficulty_profile(tr)
    deg = {f: d["buckets"] for f, d in out["difficulty_train"].items() if len(d["buckets"]) < 3}
    trivial = {f: d["buckets"]["1"]["median_cost"] for f, d in out["difficulty_train"].items()
               if "1" in d["buckets"] and d["distinct_costs"] <= 3}
    out["difficulty_findings"] = {"families_with_<3_buckets": sorted(deg), "families_with_<=3_distinct_costs": trivial}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default="data/corpus/v1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args(argv)
    rep = audit(Path(a.corpus), workers=a.workers, verify_all=not a.no_verify)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(rep["diversity_train"]["_total"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

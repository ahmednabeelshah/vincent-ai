"""Paired BEFORE/AFTER comparison of two realeval runs on the SAME frozen plan items.

Both journals must come from `python -m vincent.benchmarks.realeval` over identical suites/items (same suite hashes).
Items are paired by (suite, item, sample); unpaired or skipped items are reported, never imputed. Per suite and overall:
accuracy before/after, paired bootstrap CI of the difference, and an exact McNemar test on discordant pairs. A claim of
improvement requires the overall CI lower bound > 0 AND no suite whose CI upper bound < 0 (regression gate).

    python scripts/compare_before_after.py runs/realeval/before/journal.jsonl runs/realeval/after/journal.jsonl \
        --before-model qwen3-32b-base-vllm --after-model vincent-32b-sft --out docs/results/before_after.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vincent.improve.stats import paired_bootstrap  # noqa: E402


def load(path: str, model: str) -> dict:
    rows = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        r = json.loads(line) if line.strip() else {}
        if r.get("type") == "result" and r.get("model") == model and r.get("status") != "skipped":
            rows[(r["suite"], r["item"], r["sample"])] = 1.0 if r.get("ok") else 0.0
    return rows


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def compare(before: dict, after: dict, seed: int = 0) -> dict:
    keys = sorted(set(before) & set(after))
    out = {"paired": len(keys), "only_before": len(set(before) - set(after)), "only_after": len(set(after) - set(before)),
           "suites": {}}
    groups = {"overall": keys}
    for s in sorted({k[0] for k in keys}):
        groups[s] = [k for k in keys if k[0] == s]
    for name, ks in groups.items():
        a, b = [after[k] for k in ks], [before[k] for k in ks]
        gained = sum(1 for x, y in zip(a, b) if x > y)
        lost = sum(1 for x, y in zip(a, b) if x < y)
        ci = paired_bootstrap(a, b, seed=seed) if ks else {}
        block = {"n": len(ks), "before": round(sum(b) / len(ks), 4) if ks else None,
                 "after": round(sum(a) / len(ks), 4) if ks else None, "diff_ci": ci,
                 "gained": gained, "lost": lost, "mcnemar_p": round(mcnemar_exact(gained, lost), 5)}
        (out if name == "overall" else out["suites"]).__setitem__(name, block)
    lo = out.get("overall", {}).get("diff_ci", {}).get("lo")
    regressed = [s for s, v in out["suites"].items() if v["diff_ci"] and v["diff_ci"].get("hi", 0) < 0]
    out["verdict"] = ("improved" if lo is not None and lo > 0 and not regressed
                      else "regressed" if regressed else "no significant change")
    out["regressed_suites"] = regressed
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("before_journal")
    ap.add_argument("after_journal")
    ap.add_argument("--before-model", required=True)
    ap.add_argument("--after-model", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    res = compare(load(a.before_journal, a.before_model), load(a.after_journal, a.after_model))
    res["inputs"] = {"before": [a.before_journal, a.before_model], "after": [a.after_journal, a.after_model]}
    text = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

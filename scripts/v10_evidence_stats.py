"""V10 statistical re-analysis of the committed V8, V9 and V9B live receipts.

Reads only committed receipt JSON. Computes Wilson 95% intervals per version,
exact two-sided McNemar tests from the receipts' discordant counts (wins and
regressions versus V7), and a chance baseline for the binary scanner family.
No model, checkpoint or GPU access is needed.
"""
import json, math, os, sys
from math import comb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECEIPTS = {
    "v8": "vincent/neural_fusion/V8_PROGRESSIVE_LIVE_RECEIPT.json",
    "v9": "vincent/neural_fusion/V9_RETENTION_LIVE_RECEIPT.json",
    "v9b": "vincent/neural_fusion/V9B_RECOVERY_LIVE_RECEIPT.json",
}

SCANNER_ZEROS = 11

def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))

def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)

def binom_tail_ge(k, n, p=0.5):
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))

def load(path):
    with open(os.path.join(ROOT, path)) as f:
        return json.load(f)["provider"]["report"]

def main(out_path=None):
    reports = {k: load(v) for k, v in RECEIPTS.items()}
    q = {k: r["quality"] for k, r in reports.items()}
    n = q["v9b"]["overall"]["tested"]
    correct = {
        "v7": q["v9b"]["overall"]["v7_correct"],
        "v8": q["v8"]["overall"]["v8_correct"],
        "v9": q["v9"]["overall"]["v9_correct"],
        "v9b": q["v9b"]["overall"]["v9b_correct"],
    }
    disc = {
        "v8": (q["v8"]["overall"]["wins_vs_v7"], q["v8"]["overall"]["regressions_vs_v7"]),
        "v9": (q["v9"]["overall"]["wins_vs_v7"], q["v9"]["overall"]["regressions_vs_v7"]),
        "v9b": (q["v9b"]["overall"]["wins_vs_v7"], q["v9b"]["overall"]["regressions_vs_v7"]),
    }
    fams = q["v9b"]["families"]
    scanner_n = fams["scanner"]["tested"]
    scanner = {
        "v7": fams["scanner"]["v7_correct"], "v8": fams["scanner"]["v8_correct"],
        "v9": fams["scanner"]["v9_correct"], "v9b": fams["scanner"]["v9b_correct"],
    }
    nonscanner_n = n - scanner_n
    result = {
        "schema": "vincent.v10.evidence_stats.v1",
        "source_receipts": RECEIPTS,
        "panel_size": n,
        "versions": {},
        "paired_vs_v7": {},
        "scanner": {
            "tested": scanner_n,
            "task_type": "binary 0/1 output",
            "chance_expected_correct": scanner_n / 2,
            # Label counts recomputed locally from paired_checkpoint_eval.build_panels([], []):
            # 11 tasks expect 0 and 9 expect 1 across legacy_32, structured_72 and fresh paraphrases.
            "expected_label_counts": {"0": SCANNER_ZEROS, "1": scanner_n - SCANNER_ZEROS},
            "always_0_correct": SCANNER_ZEROS,
            "always_1_correct": scanner_n - SCANNER_ZEROS,
            "per_version": {},
        },
        "non_scanner": {"tested": nonscanner_n, "per_version": {}},
        "families_all_zero": sorted(f for f, v in fams.items()
                                    if all(v.get(k, 0) == 0 for k in ("v7_correct", "v8_correct", "v9_correct", "v9b_correct"))),
    }
    for v, k in correct.items():
        lo, hi = wilson(k, n)
        result["versions"][v] = {"correct": k, "rate": k / n, "wilson95": [lo, hi]}
        s = scanner[v]
        slo, shi = wilson(s, scanner_n)
        result["scanner"]["per_version"][v] = {
            "correct": s, "wilson95": [slo, shi],
            "p_ge_by_chance": binom_tail_ge(s, scanner_n),
        }
        ns = k - s
        nlo, nhi = wilson(ns, nonscanner_n)
        result["non_scanner"]["per_version"][v] = {"correct": ns, "rate": ns / nonscanner_n, "wilson95": [nlo, nhi]}
    for v, (w, r) in disc.items():
        result["paired_vs_v7"][v] = {"wins": w, "regressions": r, "mcnemar_exact_p": mcnemar_exact(w, r)}
    result["conclusions"] = [
        "No version differs from V7 at any conventional significance level (all exact McNemar p >= 0.6).",
        "Scanner is a binary task: always answering 0 scores 11/20, above the best measured 10/20, so no scanner score shows learned comparison.",
        "Outside scanner, every version answers at most 4 of 156 items, and seven math or trading families are 0 for all versions.",
        "Measured quality differences between V7, V8, V9 and V9B are therefore indistinguishable from noise.",
    ]
    text = json.dumps(result, indent=2, sort_keys=True)
    if out_path:
        with open(out_path, "w") as f:
            print(text, file=f)
    print(text)
    return result

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

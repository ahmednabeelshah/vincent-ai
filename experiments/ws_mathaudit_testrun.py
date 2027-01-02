"""ws_mathaudit experiment: run the independent math-correctness suite 3 times and record per-test outcomes.

The audit is deterministic by design (seeded), so repeated runs check for flakiness rather than estimate variance.
Usage: python experiments/ws_mathaudit.py [--out docs/results/ws_mathaudit.json]
"""
import argparse, json, subprocess, sys, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GROUPS = {"losses": ("sft", "kd", "dml", "dpo", "grpo", "group_adv"), "model": ("causal", "moe", "generate", "lora", "nf4"),
          "merge": ("slerp", "ties"), "optim": ("lr_", "grad_", "clipping", "gradscaler", "early", "hpo"),
          "calibration_stats": ("router", "temperature", "beta", "platt", "wilson", "bootstrap", "expert_util"),
          "data": ("minhash", "scoring", "estimator")}


def group(name):
    for g, keys in GROUPS.items():
        if any(k in name for k in keys):
            return g
    return "other"


def run_once():
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rA", "tests/test_ws_mathaudit.py", "-p", "no:cacheprovider"],
                       cwd=ROOT, capture_output=True, text=True)
    res = {}
    for m in re.finditer(r"^(PASSED|FAILED|ERROR) tests/test_ws_mathaudit.py::(\S+)", p.stdout, re.M):
        res[m.group(2)] = m.group(1)
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="docs/results/ws_mathaudit.json")
    a = ap.parse_args()
    runs = [run_once() for _ in range(3)]
    names = sorted(runs[0])
    flaky = [n for n in names if len({r.get(n) for r in runs}) > 1]
    by_group = {}
    for n in names:
        g = by_group.setdefault(group(n), {"tests": 0, "passed": 0}); g["tests"] += 1; g["passed"] += runs[0][n] == "PASSED"
    out = {"experiment": "ws_mathaudit", "runs": 3, "n_tests": len(names), "passed_all_runs": sum(all(r.get(n) == "PASSED" for r in runs) for n in names),
           "flaky": flaky, "failed": [n for n in names if runs[0][n] != "PASSED"], "by_group": by_group, "tests": {n: runs[0][n] for n in names}}
    Path(ROOT / a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "tests"}, indent=1))


if __name__ == "__main__":
    main()

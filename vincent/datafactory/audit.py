"""Training-data audit over every shipped generator and benchmark dataset (CPU only, no network).

    python -m vincent.datafactory.audit --per-generator 300 --out docs/results/data_audit.json

Checks:
* generators: independent-checker pass rate, exact duplicate prompts, 8-gram overlap with the reasoning
  benchmark / adversarial coding suite / public fixtures, and the majority-answer rate (accuracy of a
  constant-answer reward hack);
* reasoning benchmark: every math gold recomputed independently (``bench_recompute``), every code reference /
  cheat executed in the sandbox (``reasoning_bench.validate_suite``);
* generic ``verifiers.verify_math`` reward exploits (hedging, tolerance, unmarked answers), which is why corpus
  items use the strict checker instead.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from . import train_guard
from .bench_recompute import audit_reasoning_bench
from .decontam import Decontaminator
from .dedupe import exact_key
from .generators import GENERATORS
from .generators.checks import verify_batch


def audit_generators(per_generator: int = 300) -> dict:
    index = Decontaminator(n=8)
    index.add_eval_texts(train_guard.reference_texts(reasoning=True))
    out = {}
    for name in sorted(GENERATORS):
        g = GENERATORS[name]
        recs = []
        for i in range(per_generator):
            d = g(random.Random(f"audit:{name}:{i}"), 1 + i % 3)
            recs.append({"prompt": d["prompt"], "response": d["response"], "spec": d["spec"], "verifier": g.check})
        outs = verify_batch(recs)
        fails = Counter(o.detail[:60] for o in outs if not o.ok)
        golds = Counter(json.dumps(r["spec"].get("gold"), sort_keys=True) for r in recs if "gold" in r["spec"])
        contam = Counter(index.contaminated(r["prompt"] + "\n" + r["response"]) for r in recs)
        contam.pop("", None)
        out[name] = {"n": per_generator, "checker_pass_rate": round(sum(o.ok for o in outs) / per_generator, 4),
                     "checker_failures": dict(fails.most_common(3)),
                     "exact_duplicate_prompts": per_generator - len({exact_key(r["prompt"]) for r in recs}),
                     "benchmark_8gram_overlap": dict(contam),
                     "majority_answer_rate": round(golds.most_common(1)[0][1] / sum(golds.values()), 4) if golds else None}
    return out


def verify_math_exploits() -> dict:
    from ..benchmarks.reasoning_bench import check_math_answer
    from ..verifiers import verify_math
    probes = {"hedge_two_boxed": "\\boxed{1} or \\boxed{2}", "tolerance": "\\boxed{2.0000001}", "unmarked": "answer 2"}
    task = {"answer": "2", "answer_kind": "number"}
    return {k: {"verifiers.verify_math": verify_math(v, "2").ok, "strict_corpus_checker": check_math_answer(v, task).ok}
            for k, v in probes.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-generator", type=int, default=300)
    ap.add_argument("--skip-sandbox", action="store_true", help="skip running reasoning-bench code references")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    report = {"generators": audit_generators(a.per_generator), "reasoning_bench_math": audit_reasoning_bench(),
              "verify_math_exploits": verify_math_exploits()}
    if not a.skip_sandbox:
        from ..benchmarks.reasoning_bench import load_suite, validate_suite
        v = validate_suite(load_suite())
        report["reasoning_bench_sandbox"] = {"discriminates": v["discriminates"], "skipped": v["skipped"]}
    text = json.dumps(report, indent=1, sort_keys=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

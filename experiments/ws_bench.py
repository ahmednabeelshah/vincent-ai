"""ws_bench experiment: FIXTURE SMOKE TEST of every benchmark adapter (NOT benchmark results).

Runs each registered adapter on its hand-written FAKE fixture items with three mock models:
  oracle      - returns the reference (gold-derived) response / assigns gold continuations the highest likelihood,
  wrong       - constant "No idea." (and an uninformed shortest-choice log-likelihood),
  noisy@0.5   - oracle with probability 0.5 per sample, else wrong (seeds 0,1,2; 4 samples/item -> exercises pass@k),
and records whether load -> prompt -> extract -> score works. Writes docs/results/ws_bench.json.
Usage: nice -n 10 /opt/vvenv/bin/python experiments/ws_bench.py
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json  # noqa: E402
import platform  # noqa: E402
import random  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import torch
    torch.set_num_threads(1)
except ImportError:  # pragma: no cover
    pass

from vincent.benchmarks import (FIXTURE_DIR, REGISTRY, ConstantModel, OracleModel, get_adapter,  # noqa: E402
                                load_registry_yaml, run_benchmark)
from vincent.evalab.runner import Generation  # noqa: E402

LABEL = "fixture smoke test, not benchmark results"
EXTRA = {"bbh": {"cot_prompts_dir": str(FIXTURE_DIR / "bbh_cot_prompts")},
         "mmlu_pro": {"fewshot_path": FIXTURE_DIR / "mmlu_pro_val.fixture.jsonl"},
         "gsm8k": {"fewshot_path": FIXTURE_DIR / "gsm8k_train.fixture.jsonl"},
         "mbpp": {"fewshot_path": FIXTURE_DIR / "mbpp.fixture.jsonl", "n_shot": 1}}
SEEDS = (0, 1, 2)


class Noisy:
    """Per-sample mixture of the oracle and the constant-wrong model."""

    def __init__(self, oracle: OracleModel, p: float, seed: int):
        self.o, self.p, self.rng, self.name = oracle, p, random.Random(seed), f"noisy@{p}/seed{seed}"

    def generate_request(self, req):
        return self.o.generate_request(req) if self.rng.random() < self.p else Generation("No idea.")


def primary_value(res, p):
    v = res["metrics"].get(p)
    return v["mean"] if isinstance(v, dict) else v


def main() -> None:
    t0 = time.time()
    yml = load_registry_yaml()
    out = {"label": LABEL,
           "WARNING": "All items are HAND-WRITTEN FAKE fixtures (2-7 per benchmark). Numbers below only show that each "
                      "pipeline is wired correctly (oracle -> 1.0, wrong -> lower). They say nothing about any model.",
           "env": {"python": platform.python_version(), "seeds": list(SEEDS)}, "benchmarks": {}}
    for name in REGISTRY:
        ad = get_adapter(name, **EXTRA.get(name, {}))
        items = ad.load(FIXTURE_DIR / yml[name]["fixture"])
        entry = {"meta": {k: ad.meta.to_json()[k] for k in ("full_name", "license", "access", "execution", "primary_metric")},
                 "n_fixture_items": len(items), "data_label": LABEL}
        cap = ad.capability()
        entry["capability"] = {"ok": cap.ok, "missing": cap.missing}
        p = ad.primary_for("generate")
        oracle = OracleModel(ad, items)
        res_o = run_benchmark(ad, oracle, items, data_label=LABEL)
        if res_o["status"] == "skipped":
            entry["status"] = "skipped"
            entry["reason"] = res_o["reason"]
            entry["note"] = ("scoring requires the official docker harness; loading, prompting, patch extraction/validation, "
                             "predictions writing and report parsing are covered by tests/test_ws_bench.py")
            out["benchmarks"][name] = entry
            continue
        res_w = run_benchmark(ad, ConstantModel("No idea."), items, data_label=LABEL)
        noisy = [primary_value(run_benchmark(ad, Noisy(oracle, 0.5, s), items, n_samples=4, data_label=LABEL), p)
                 for s in SEEDS]
        entry.update({"status": "ok", "mode": "generate", "primary_metric": p,
                      "oracle": primary_value(res_o, p), "wrong": primary_value(res_w, p),
                      "noisy@0.5_mean": statistics.fmean(noisy), "noisy@0.5_std": statistics.pstdev(noisy),
                      "oracle_pass@k": res_o["metrics"].get("pass@k"),
                      "oracle_all_metrics": {k: (v["mean"] if isinstance(v, dict) and "mean" in v else v)
                                             for k, v in res_o["metrics"].items() if k not in ("by_subset", "metric_by_dataset")},
                      "pipeline_ok": primary_value(res_o, p) == 1.0 and primary_value(res_w, p) < 1.0})
        if "loglikelihood" in ad.meta.modes:
            lp = ad.primary_for("loglikelihood")
            lo = run_benchmark(ad, oracle, items, mode="loglikelihood", data_label=LABEL)
            lw = run_benchmark(ad, ConstantModel(), items, mode="loglikelihood", data_label=LABEL)
            entry["loglikelihood"] = {"primary_metric": lp, "oracle": primary_value(lo, lp), "wrong": primary_value(lw, lp),
                                      "oracle_all": {k: v["mean"] for k, v in lo["metrics"].items()
                                                     if isinstance(v, dict) and "mean" in v}}
            entry["pipeline_ok"] = entry["pipeline_ok"] and primary_value(lo, lp) == 1.0
        out["benchmarks"][name] = entry
        print(f"{name:18s} oracle={entry['oracle']:.3f} wrong={entry['wrong']:.3f} "
              f"noisy={entry['noisy@0.5_mean']:.3f}±{entry['noisy@0.5_std']:.3f} ok={entry['pipeline_ok']}")
    bs = out["benchmarks"].values()
    out["summary"] = {"n_registry_entries": len(REGISTRY), "n_pipeline_ok": sum(b.get("pipeline_ok", False) for b in bs),
                      "n_skipped": sum(b["status"] == "skipped" for b in bs),
                      "skipped": [n for n, b in out["benchmarks"].items() if b["status"] == "skipped"],
                      "wall_s": round(time.time() - t0, 1)}
    path = ROOT / "docs/results/ws_bench.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out["summary"]))


if __name__ == "__main__":
    main()

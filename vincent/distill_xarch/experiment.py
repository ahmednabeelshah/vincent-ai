"""End-to-end CPU experiment on the toy world: real tiny teachers -> provenance-checked records -> verification,
disagreement, calibration and routing on the validation split -> progressive joint distillation of a tiny mixture-of-experts
student with a different tokenizer, against a gold-only control trained on identical gold batches for the same
number of steps.

Re-run: ``python -m vincent.distill_xarch.experiment`` (writes ``docs/gptoss/results/distill_cpu_experiment.json``).
"""
from __future__ import annotations

import json
import platform
import random
import sys
import time
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

from . import toy
from .analysis import (CapabilityRouter, calibrated_weights, disagreement_report, evaluate_calibration, fit_calibrators,
                       grade)
from .data import build_kd_example, build_sft_example
from .provenance import GenerationSpec, TeacherRecord
from .train import (RepresentationAligner, control_schedule, default_schedule, evaluate, greedy_accuracy, probe_cosine,
                    restrict, train_student)
from .verify import exact_answer_verifier, select_verified

REPO = Path(__file__).resolve().parents[2]
ARMS = ("control", "sft_matched", "distill")
METRICS = ("gold_nll_per_token", "span_kl", "uld", "teacher_response_nll_per_token")
RESULT_PATH = REPO / "docs" / "gptoss" / "results" / "distill_cpu_experiment.json"


def prepare(world: toy.World, spec: GenerationSpec, rescore_sample: int = 40, seed: int = 0) -> Dict[str, Any]:
    """Teacher generation, provenance validation, validation-split analysis and verified selection."""
    items = world.by_id
    t0 = time.time()
    recs: List[TeacherRecord] = []
    for tid in sorted(world.teachers):
        recs += world.teachers[tid].generate(world.items["train"] + world.items["validation"] + world.items["test"], spec)
    gen_s = time.time() - t0
    rng = random.Random(seed)
    sample = rng.sample(recs, min(rescore_sample, len(recs)))
    rescored, bad = world.registry.filter_valid(sample, rescore=True)
    split = lambda s: [r for r in recs if items[r.item_id].split == s]
    g_val = grade(split("validation"), items, exact_answer_verifier)
    router = CapabilityRouter().fit(g_val)
    cals = fit_calibrators(g_val, feature="combined")
    g_train = grade(split("train"), items, exact_answer_verifier)
    g_test = grade(split("test"), items, exact_answer_verifier)
    weights = calibrated_weights(g_train + g_test, cals)
    vs_train = select_verified(split("train"), items, exact_answer_verifier, world.registry, router=router,
                               route_mode="fallback", weight_fn=lambda r: weights[id(r)])
    vs_test = select_verified(split("test"), items, exact_answer_verifier, world.registry, router=router, route_mode="only")
    dis = disagreement_report(g_val)
    return {"records": recs, "generation_seconds": gen_s, "rescore_check": {"n": len(sample), "passed": len(rescored), "failures": dict(bad)},
            "router": router, "calibrators": cals, "calibration_heldout": evaluate_calibration(g_train + g_test, cals),
            "disagreement": dis, "verified_train": vs_train, "verified_test": vs_test}


def build_examples(world: toy.World, prep: Dict[str, Any]) -> Dict[str, list]:
    stok = world.student_tok
    gold_train = [build_sft_example(stok, it.prompt, it.reference, item_id=it.id) for it in world.items["train"]]
    gold_test = [build_sft_example(stok, it.prompt, it.reference, item_id=it.id) for it in world.items["test"]]
    mk = lambda acc: [build_kd_example(stok, a.record, weight=a.weight, teacher=world.teachers[a.record.provenance.teacher_id])
                      for a in acc]
    return {"gold_train": gold_train, "gold_test": gold_test,
            "teacher_train": mk(prep["verified_train"].accepted), "teacher_test": mk(prep["verified_test"].accepted)}


def run_pair(world: toy.World, ex: Dict[str, list], *, steps: int, seed: int, lr: float = 3e-3, batch_size: int = 16,
             eval_every: int = 0) -> Dict[str, Any]:
    """Three arms from the same initialisation, identical gold batches and step count:
    ``control`` (gold CE only), ``sft_matched`` (the distill schedule's gold CE + verified-response SFT, no KD and
    no representation loss: isolates the KD terms from the extra verified-data signal) and ``distill`` (full)."""
    stok = world.student_tok
    pad = stok.pad_token_id
    teacher_dims = {t: world.teachers[t].model.config.hidden_size for t in world.teachers}
    out: Dict[str, Any] = {}
    init = toy.make_student(stok, seed=seed)
    init_eval = evaluate(init, pad, ex["gold_test"], ex["teacher_test"])
    init_probe = probe_cosine(init, pad, ex["teacher_train"], ex["teacher_test"])
    for arm in ARMS:
        student = toy.make_student(stok, seed=seed)
        torch.manual_seed(seed + 7)
        aligner = RepresentationAligner(student.config.hidden_size, teacher_dims) if arm == "distill" else None
        sched = {"control": control_schedule(steps), "distill": default_schedule(steps),
                 "sft_matched": restrict(default_schedule(steps), ("ce_gold", "sft_verified"))}[arm]
        al0 = evaluate(student, pad, [], ex["teacher_test"], aligner=aligner).get("repr_cosine") if aligner else None
        t0 = time.time()
        ev = (lambda s, st=student, al=aligner: evaluate(st, pad, ex["gold_test"], ex["teacher_test"], aligner=al))
        res = train_student(student, pad, ex["gold_train"], ex["teacher_train"] if arm != "control" else [], sched, steps,
                            lr=lr, batch_size=batch_size, seed=seed, aligner=aligner, eval_fn=ev, eval_every=eval_every)
        secs = time.time() - t0
        final = evaluate(student, pad, ex["gold_test"], ex["teacher_test"], aligner=aligner)
        hist = res.history
        first = hist[: max(1, len(hist) // 10)]
        last = hist[-max(1, len(hist) // 10):]
        mean = lambda h, k: (sum(x[k] for x in h if k in x) / max(1, sum(k in x for x in h))) if any(k in x for x in h) else None
        out[arm] = {
            "schedule": sched.describe(), "train_seconds": round(secs, 2),
            "train_loss_first10pct": {k: mean(first, k) for k in ("total", "ce_gold", "sft_verified", "kd_span", "kd_uld", "repr")},
            "train_loss_last10pct": {k: mean(last, k) for k in ("total", "ce_gold", "sft_verified", "kd_span", "kd_uld", "repr")},
            "eval_curve": res.evals, "final_eval": final,
            # mean of the held-out metric over all post-initial checkpoints: less sensitive to where training stops
            "curve_mean": {k: (sum(e[k] for e in res.evals[1:]) / len(res.evals[1:])) if len(res.evals) > 1 else None
                           for k in METRICS},
            "probe_cosine_heldout": probe_cosine(student, pad, ex["teacher_train"], ex["teacher_test"]),
            "greedy_test_accuracy": greedy_accuracy(student, stok, world.items["test"], exact_answer_verifier, max_new_tokens=12),
        }
        if aligner is not None:
            out[arm]["aligner_cosine_before"] = al0
            out[arm]["aligner_cosine_after"] = final.get("repr_cosine")
    out["init"] = {"final_eval": init_eval, "probe_cosine_heldout": init_probe}
    c, m, d = (out[a]["final_eval"] for a in ARMS)
    out["comparison"] = {k: {"control": c.get(k), "sft_matched": m.get(k), "distill": d.get(k),
                             "distill_minus_control": d[k] - c[k], "distill_minus_sft_matched": d[k] - m[k]}
                         for k in METRICS}
    for k in ("probe_cosine_heldout", "greedy_test_accuracy"):
        out["comparison"][k] = {a: out[a][k] for a in ARMS}
    return out


def _summ(prep: Dict[str, Any], world: toy.World) -> Dict[str, Any]:
    dis = prep["disagreement"]
    return {
        "teachers": {t: {"fingerprint": world.registry.get(t).fingerprint, "finetune_final_loss": world.finetune_loss.get(t)}
                     for t in sorted(world.teachers)},
        "tokenizers": {"teacher_vocab": len(world.teacher_tok), "student_vocab": len(world.student_tok)},
        "n_records": len(prep["records"]), "generation_seconds": round(prep["generation_seconds"], 2),
        "rescore_check": prep["rescore_check"],
        "routing_validation": prep["router"].report(),
        "calibration": {"fit_on_validation": {t: c.report for t, c in prep["calibrators"].items()},
                        "heldout_train_test": prep["calibration_heldout"]},
        "disagreement_validation": {k: dis[k] for k in ("teachers", "agreement_matrix", "n_items", "n_contested", "n_insufficient",
                                                        "consensus_accuracy_contested", "consensus_accuracy_uncontested",
                                                        "teacher_majority_accuracy")},
        "verification_train": prep["verified_train"].stats,
        "verification_test": prep["verified_test"].stats,
    }


DEFAULT_SPEC = GenerationSpec(max_new_tokens=14, do_sample=True, temperature=0.7, num_samples=3, seed=0, topk_logprobs=8)


@lru_cache(maxsize=1)
def cached_pipeline(world_seed: int = 0):
    """(world, prep, examples) shared by test modules in one process (treat as read-only)."""
    world = toy.cached_world(world_seed)
    prep = prepare(world, replace(DEFAULT_SPEC, seed=world_seed), seed=world_seed)
    return world, prep, build_examples(world, prep)


def run_cpu_experiment(seeds: Sequence[int] = (0, 1, 2), steps: int = 300, world_seed: int = 0, eval_every: int = 50,
                       out_path: Optional[Path] = RESULT_PATH) -> Dict[str, Any]:
    t0 = time.time()
    torch.set_num_threads(1)
    world = toy.build_world(world_seed)
    spec = replace(DEFAULT_SPEC, seed=world_seed)
    prep = prepare(world, spec, seed=world_seed)
    ex = build_examples(world, prep)
    runs = {str(s): run_pair(world, ex, steps=steps, seed=s, eval_every=eval_every) for s in seeds}
    agg: Dict[str, Any] = {}
    for k in METRICS:
        agg[k] = {}
        for ref in ("control", "sft_matched"):
            v = [runs[s]["comparison"][k][f"distill_minus_{ref}"] for s in runs]
            agg[k][f"distill_minus_{ref}"] = {"per_seed": v, "mean": sum(v) / len(v), "distill_lower_in_all_seeds": all(x < 0 for x in v)}
        if eval_every:
            for ref in ("control", "sft_matched"):
                v = [runs[s]["distill"]["curve_mean"][k] - runs[s][ref]["curve_mean"][k] for s in runs]
                agg[k][f"curve_mean_distill_minus_{ref}"] = {"per_seed": v, "mean": sum(v) / len(v),
                                                             "distill_lower_in_all_seeds": all(x < 0 for x in v)}
    agg["probe_cosine_heldout"] = {s: runs[s]["comparison"]["probe_cosine_heldout"] for s in runs}
    agg["greedy_test_accuracy"] = {s: runs[s]["comparison"]["greedy_test_accuracy"] for s in runs}
    result = {
        "what": "CPU validation of cross-tokenizer distillation with tiny random-init models (not a quality result)",
        "config": {"world_seed": world_seed, "student_seeds": list(seeds), "steps": steps, "generation": spec.to_dict(),
                   "examples": {k: len(v) for k, v in ex.items()}},
        "pipeline": _summ(prep, world), "runs": runs, "aggregate": agg,
        "environment": {"python": sys.version.split()[0], "torch": torch.__version__, "platform": platform.platform(),
                        "threads": torch.get_num_threads()},
        "wall_seconds": round(time.time() - t0, 1),
    }
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(result, indent=1, sort_keys=False, default=str) + "\n")
    return result


if __name__ == "__main__":
    r = run_cpu_experiment()
    print(json.dumps(r["aggregate"], indent=1))

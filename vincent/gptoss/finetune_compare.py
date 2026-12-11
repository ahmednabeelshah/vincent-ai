"""Controlled CPU comparison of GPT-OSS fine-tuning scopes on a tiny GPT-OSS model (G06).

Protocol (all numbers measured, small scale; this is NOT a statement about 20B quality):
  1. Pretrain a tiny GPT-OSS (full parameters) on task A (sequence copy), giving the
     router and experts a learned, non-random state.
  2. From that same base, fine-tune each scope on task B (permutation lookup) with the
     same step budget; LR picked per scope from a small grid on task-B validation loss.
  3. Measure task-B validation loss (learning), task-A loss increase (forgetting),
     trainable parameters, routing drift vs base on task-B tokens, routing collapse,
     wall time. Each scope is run without and with 25% task-A replay in every batch.
     Repeat over seeds and report mean and spread.
"""
from __future__ import annotations

import copy
import json
import statistics
import time
from pathlib import Path
from typing import Dict, List

import torch

from vincent.gptoss import adapters as A
from vincent.gptoss import routing as R
from vincent.gptoss.spec import tiny_config
from vincent.gptoss.trainer import TrainConfig, evaluate, train

BOS_A, BOS_B, SEP = 3, 4, 5
OFF = 10


def task_a(g: torch.Generator, n: int, L: int = 6):
    x = torch.randint(OFF, OFF + 100, (n, L), generator=g)
    ids = torch.cat([torch.full((n, 1), BOS_A), x, torch.full((n, 1), SEP), x], 1)
    lab = ids.clone(); lab[:, :L + 2] = -100
    return {"input_ids": ids, "labels": lab}


_PERM = torch.randperm(100, generator=torch.Generator().manual_seed(7))


def task_b(g: torch.Generator, n: int, L: int = 6):
    """Token lookup through a fixed permutation, laid out like task A (so attention can be
    reused and the new knowledge is mostly a per-token mapping)."""
    x = torch.randint(0, 100, (n, L), generator=g)
    ids = torch.cat([torch.full((n, 1), BOS_B), x + OFF, torch.full((n, 1), SEP), _PERM[x] + OFF], 1)
    lab = ids.clone(); lab[:, :L + 2] = -100
    return {"input_ids": ids, "labels": lab}


def mixed(g: torch.Generator, n: int, replay: float):
    k = int(round(n * replay))
    if k == 0:
        return task_b(g, n)
    a, b = task_a(g, k), task_b(g, n - k)
    return {key: torch.cat([a[key], b[key]], 0) for key in a}


def _batches(fn, seed, n_batches, bs):
    g = torch.Generator().manual_seed(seed)
    return [fn(g, bs) for _ in range(n_batches)]


def pretrain_base(seed: int, steps: int = 300) -> torch.nn.Module:
    from transformers import GptOssForCausalLM
    torch.manual_seed(seed)
    m = GptOssForCausalLM(tiny_config(layers=2, hidden=64, experts=8, top_k=2, vocab=300))
    data = _batches(task_a, 1000 + seed, steps, 32)
    for p in m.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    from vincent.gptoss.trainer import batch_loss
    m.train()
    for s in range(steps):
        out = batch_loss(m, data[s], aux_coef=0.01)
        opt.zero_grad(); out["loss"].backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return m.eval()


SCOPES = {
    "attention": dict(scope="attention", rank=8),
    "router": dict(scope="router"),
    "shared_expert": dict(scope="shared", expert_rank=8),
    "per_expert": dict(scope="experts", expert_rank=4),
    "combined_frozen_router": dict(scope="combined", rank=8, expert_rank=4, train_router=False),
    "combined": dict(scope="combined", rank=8, expert_rank=4, train_router=True),
}


def run(seeds=(0, 1, 2), steps: int = 400, lrs=(3e-3, 1e-2, 3e-2), replays=(0.0, 0.25), out_path: str = None) -> Dict:
    res: Dict[str, List[Dict]] = {f"{k}|replay={r}": [] for k in SCOPES for r in replays}
    for seed in seeds:
        base = pretrain_base(seed)
        val_a = _batches(task_a, 2000 + seed, 4, 64)
        val_b = _batches(task_b, 3000 + seed, 4, 64)
        test_b = _batches(task_b, 4000 + seed, 4, 64)
        base_a, base_b = evaluate(base, val_a), evaluate(base, test_b)
        base_routes = R.diagnose(base, test_b)["logits"]
        for (name, kw), replay in ((x, r) for x in SCOPES.items() for r in replays):
            g = torch.Generator().manual_seed(5000 + seed)
            train_b = [mixed(g, 32, replay) for _ in range(steps)]
            best = None
            for lr in lrs:
                m = copy.deepcopy(base)
                info = A.apply_adapters(m, A.AdapterConfig(seed=seed, **kw))
                t0 = time.perf_counter()
                out = train(m, lambda s: train_b[s], TrainConfig(steps=steps, lr=lr, warmup=10, eval_every=25,
                                                                  patience=100, aux_coef=0.01 if kw.get("train_router") or kw["scope"] == "router" else 0.0),
                            val_batches=val_b)
                sec = time.perf_counter() - t0
                if best is None or out["best_val"] < best["val_b"]:
                    routes = R.diagnose(m, test_b)
                    best = {"seed": seed, "lr": lr, "val_b": out["best_val"], "test_b": evaluate(m, test_b),
                            "task_a_after": evaluate(m, val_a), "task_a_before": base_a, "test_b_before": base_b,
                            "trainable": info["trainable"], "seconds": sec,
                            "drift_topk_overlap": R.routing_drift(base_routes, routes["logits"], 2)["mean_topk_overlap"],
                            "collapse": routes["summary"]["any_collapse"]}
            best["forgetting"] = best["task_a_after"] - best["task_a_before"]
            best["replay"] = replay
            res[f"{name}|replay={replay}"].append(best)
    summary = {}
    for name, rows in res.items():
        def ms(k):
            v = [r[k] for r in rows]
            return {"mean": statistics.fmean(v), "sd": statistics.pstdev(v) if len(v) > 1 else 0.0}
        summary[name] = {"test_b_loss": ms("test_b"), "forgetting_task_a": ms("forgetting"),
                         "routing_topk_overlap_vs_base": ms("drift_topk_overlap"),
                         "trainable": rows[0]["trainable"], "lr_chosen": [r["lr"] for r in rows],
                         "any_collapse": any(r["collapse"] for r in rows), "seconds": ms("seconds")}
    report = {"protocol": __doc__.strip(), "seeds": list(seeds), "steps": steps, "lr_grid": list(lrs),
              "base_test_b_loss": statistics.fmean(r["test_b_before"] for r in next(iter(res.values()))),
              "base_task_a_loss": statistics.fmean(r["task_a_before"] for r in next(iter(res.values()))),
              "summary": summary, "runs": res,
              "caveat": "Tiny model (2 layers, hidden 64, 8 experts, top-2) on synthetic tasks; CPU. "
                        "Rankings indicate mechanism behaviour only and must be re-measured at 20B scale on GPU."}
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(report, indent=1, default=float))
    return report


if __name__ == "__main__":  # pragma: no cover
    import sys
    r = run(out_path=sys.argv[1] if len(sys.argv) > 1 else "docs/gptoss/results/finetune_scope_comparison.json")
    for k, v in r["summary"].items():
        print(k, round(v["test_b_loss"]["mean"], 4), round(v["forgetting_task_a"]["mean"], 4), v["trainable"], v["lr_chosen"])

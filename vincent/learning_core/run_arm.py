"""Run one matched experimental arm from a JSON config; write a JSON result. CPU, one thread."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

from . import tasks as T
from .arch import build_testbed, trainable_report
from .encoding import Encoder, digit_token_ids
from .train import Trainer, evaluate, teacher_forced

CACHE = Path(__file__).resolve().parent / "_tok.json"


def get_tokenizer():
    from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
    if CACHE.exists():
        return VincentNeutralTokenizer.load(CACHE)
    from experiments.v9b_r3.cpu_inference_bench import bench_tokenizer
    tok = bench_tokenizer()
    tok.save(CACHE)
    return tok


def make_sampler(train_tasks, cfg, total):
    by_level = {l: [t for t in train_tasks if t.level == l] for l in (1, 2, 3, 4)}
    if cfg.get("curriculum", "mixed") == "mixed":
        return lambda step, rng: [train_tasks[rng.randrange(len(train_tasks))] for _ in range(cfg["bs"])]
    # staged: the highest unlocked level grows linearly over the first 60 percent of steps; 30 percent replay of lower levels
    def sampler(step, rng):
        top = min(4, 1 + int(4 * step / max(1, 0.6 * total)))
        out = []
        for _ in range(cfg["bs"]):
            lvl = top if rng.random() < 0.7 else rng.randint(1, top)
            pool = by_level[lvl]
            out.append(pool[rng.randrange(len(pool))])
        return out
    return sampler


def run(cfg: dict) -> dict:
    torch.set_num_threads(1)
    tok = get_tokenizer()
    digits = digit_token_ids(tok)
    enc = Encoder(tok, cfg.get("enc", "digit"), cfg.get("resp", "direct"), max_len=cfg.get("max_len", 112))
    model = build_testbed(tok, digits, seed=cfg["seed"], place_value=cfg.get("pv", False), loops=cfg.get("loops", 1),
                          max_seq_len=cfg.get("max_seq_len", 128))
    fams = cfg.get("families", T.FAMILIES)
    train = T.generate(cfg.get("n_train", 6000), split="train", families=fams, seed=cfg["seed"] + 100, strict=False)
    dev = T.generate(400, split="dev", families=fams, seed=cfg["seed"] + 200, strict=False)
    test = T.generate(600, split="test", families=fams, seed=cfg["seed"] + 300, strict=False)
    ood = [T.make_task(f, 5, __import__("random").Random(cfg["seed"] * 1000 + i)) for i, f in enumerate(
        [f for f in fams if f in ("add", "sub", "max2", "digit_sum", "pnl", "mod")] * 20)]
    T.audit_dataset(train[:500] + dev + test + ood)
    trainer = Trainer(model, enc, lr=cfg.get("lr", 2e-3), bs=cfg["bs"], seed=cfg["seed"])
    steps = cfg["steps"]
    sampler = make_sampler(train, cfg, steps)
    probe_set = dev[:120]
    t0 = time.time()
    trainer.run(steps, sampler, log_every=100, probe=lambda: {"dev_em": evaluate(model, enc, probe_set)["em"],
                                                            **teacher_forced(model, enc, probe_set)}, probe_every=cfg.get("probe_every", 500))
    res = {"cfg": cfg, "params": trainable_report(model), "train_seconds": time.time() - t0, "history": trainer.history,
           "dev": evaluate(model, enc, dev), "test": evaluate(model, enc, test), "ood_len5": evaluate(model, enc, ood),
           "dev_tf": teacher_forced(model, enc, dev)}
    return res


if __name__ == "__main__":  # noqa
    cfg = json.loads(Path(sys.argv[1]).read_text())
    if "phases" in cfg:
        from .phases import run_phased
        res = run_phased(cfg)
        Path(sys.argv[2]).write_text(json.dumps(res, sort_keys=True) + "\n")
        print(cfg["name"], [{k: round(v["em"], 3) for k, v in pr["tests"].items()} for pr in res["phase_results"]])
    else:
        res = run(cfg)
        Path(sys.argv[2]).write_text(json.dumps(res, sort_keys=True) + "\n")
        print(cfg["name"], "dev_em", res["dev"]["em"], "test_em", res["test"]["em"], "ood", res["ood_len5"]["em"])

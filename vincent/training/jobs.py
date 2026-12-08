"""Job entry points shared by CLI (scripts/train.py) and Databricks notebooks. Every job:
  * runs the license gate (strict by default) and the GPU-memory preflight BEFORE touching weights,
  * supports dry_run=True (plan + estimates only, zero downloads, zero GPU),
  * resumes automatically from the newest valid checkpoint in `out_dir/ckpt`.
Configs are plain dicts (YAML).  See configs/*.yaml.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

from .. import licensing
from . import algos, merge as merge_mod
from .estimator import SPECS, TrainPlan, estimate_memory, estimate_time
from .hf import HFCodec, HFTrainConfig, load_model, preflight
from .trainer import Trainer, TrainerConfig


def _read_jsonl(path: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def _gate(cfg: Dict[str, Any], enforce: bool = True) -> Dict[str, Any]:
    """Fail-closed license gate. enforce=False (dry runs) reports the decision instead of raising."""
    strict = cfg.get("strict_license", True)
    ds = [licensing.check_student(cfg["model"]["base_model"], strict=strict)] + [licensing.check_teacher(t, strict=strict) for t in cfg.get("teachers", [])]
    blocked = [f"{d.model}: {d.reason}" for d in ds if not d.allowed]
    if blocked and enforce:
        raise licensing.LicenseError("; ".join(blocked))
    return {"checked": [d.model for d in ds], "blocked": blocked, "strict": strict}


def _guard(cfg: Dict[str, Any], rows: List[Dict[str, Any]], response_keys=("response",)) -> Dict[str, Any]:
    """Contamination guard on the training rows (fail closed, BEFORE weights load): every row's prompt + response
    text is checked against cfg['holdout'] (jsonl of eval prompts, optional) and the evaluation reference texts."""
    from ..datafactory import train_guard
    holdout = _read_jsonl(cfg["holdout"]) if cfg.get("holdout") else None
    flat = [{"prompt": r["prompt"], "response": "\n".join(str(r[k]) for k in response_keys if r.get(k) is not None)} for r in rows]
    rep = train_guard.guard_training_rows(flat, holdout=holdout)
    return {"clean": rep["clean"], "counts": rep["counts"], "references_sha256": rep["method"]["references_sha256"]}


def _plan(cfg: Dict[str, Any]) -> Dict[str, Any]:
    hf = HFTrainConfig(**cfg["model"])
    return preflight(hf, tokens=float(cfg.get("train_tokens", 0)))


def run_sft(cfg: Dict[str, Any], dry_run: bool = True) -> Dict[str, Any]:
    lic, plan = _gate(cfg, enforce=not dry_run), _plan(cfg)
    if dry_run:
        return {"dry_run": True, "license": lic, **plan}
    hf = HFTrainConfig(**cfg["model"])
    rows = _read_jsonl(cfg["data"], cfg.get("max_examples"))
    decon = _guard(cfg, rows)
    model, tok = load_model(hf)
    codec = HFCodec(tok, hf.max_len, chat=cfg.get("chat", True), system=cfg.get("system"))
    pairs, dropped = codec.filter_pairs([(r["prompt"], r["response"]) for r in rows])
    if not pairs:
        raise ValueError(f"every row exceeds max_len {hf.max_len}")
    bs, seed = cfg.get("batch_size", 8), cfg.get("seed", 0)
    tcfg = TrainerConfig(**{**{"steps": 1000, "lr": 2e-4, "precision": hf.precision, "accum": cfg.get("accum", 8)}, **cfg.get("trainer", {})})
    out = Path(cfg["out_dir"])
    lineage = {"job": "sft", "model": cfg["model"], "data": cfg["data"], "data_rows": len(pairs), "seed": seed, "batch_size": bs}
    tr = Trainer(model, lambda m, b: algos.sft_loss(m, *b), lambda s: codec.collate(random.Random(seed * 7 + s).sample(pairs, min(bs, len(pairs)))),
                 tcfg, out / "ckpt", weight_fn=lambda b: float(b[1][:, 1:].sum()), lineage=lineage)
    res = tr.train(log_path=out / "train_log.jsonl")
    model.hf.save_pretrained(out / "adapter")
    return {"license": lic, **plan, **res, "decontamination": decon, "dropped_too_long": dropped, "config_hash": tr.config_hash}


def run_dpo(cfg: Dict[str, Any], dry_run: bool = True) -> Dict[str, Any]:
    lic, plan = _gate(cfg, enforce=not dry_run), _plan(cfg)
    if dry_run:
        return {"dry_run": True, "license": lic, **plan}
    import copy
    hf = HFTrainConfig(**cfg["model"])
    rows = _read_jsonl(cfg["data"], cfg.get("max_examples"))
    decon = _guard(cfg, rows, ("chosen", "rejected"))
    model, tok = load_model(hf)
    codec = HFCodec(tok, hf.max_len, chat=cfg.get("chat", True))
    ref = copy.deepcopy(model).eval() if hf.method == "full" else None        # LoRA: reference == adapter-disabled policy
    triples = [(r["prompt"], r["chosen"], r["rejected"]) for r in rows
               if codec.fits(r["prompt"], r["chosen"]) and codec.fits(r["prompt"], r["rejected"])]
    beta, bs = cfg.get("beta", 0.1), cfg.get("batch_size", 4)

    def loss_fn(m, batch):
        return algos.dpo_step_loss(m, ref if hf.method == "full" else _AdapterOffRef(m), batch, beta, cfg.get("sft_coef", 0.0), codec)
    tcfg = TrainerConfig(**{**{"steps": 500, "lr": 5e-6 if hf.method == "full" else 5e-5, "accum": 8}, **cfg.get("trainer", {})})
    out = Path(cfg["out_dir"])
    tr = Trainer(model, loss_fn, lambda s: random.Random(s).sample(triples, min(bs, len(triples))), tcfg, out / "ckpt",
                 lineage={"job": "dpo", "model": cfg["model"], "data": cfg["data"], "data_rows": len(triples), "beta": beta})
    res = tr.train(log_path=out / "train_log.jsonl")
    model.hf.save_pretrained(out / "adapter")
    return {"license": lic, **plan, **res, "decontamination": decon, "config_hash": tr.config_hash}


class _AdapterOffRef:
    """Reference policy = same network with LoRA adapters disabled (no second copy of a 32B model in memory)."""

    def __init__(self, m):
        self.m = m

    def __call__(self, ids):
        with self.m.hf.disable_adapter():
            return self.m(ids)


def run_grpo(cfg: Dict[str, Any], dry_run: bool = True) -> Dict[str, Any]:
    """RLVR: GRPO with programmatic verifiers as reward. Rollouts use HF generate (swap in vLLM for speed on the GPU node)."""
    lic, plan = _gate(cfg, enforce=not dry_run), _plan(cfg)
    if dry_run:
        return {"dry_run": True, "license": lic, **plan}
    import torch
    from ..verifiers import verify
    hf = HFTrainConfig(**cfg["model"])
    rows = _read_jsonl(cfg["data"], cfg.get("max_examples"))
    _guard(cfg, rows, ("gold",))
    model, tok = load_model(hf)
    codec = HFCodec(tok, hf.max_len, chat=cfg.get("chat", True))
    max_new = cfg.get("max_new", 512)
    rows = [r for r in rows if len(codec._prompt_ids(r["prompt"])) + max_new + 1 <= hf.max_len]   # a full rollout must fit
    if not rows:
        raise ValueError(f"no prompt leaves room for max_new={max_new} within max_len={hf.max_len}")
    G, P, iters = cfg.get("group_size", 8), cfg.get("prompts_per_iter", 16), cfg.get("iterations", 200)
    reward = lambda row, text: float(verify(row["verifier"], text, {k: row[k] for k in ("gold", "tests", "constraints") if k in row}).ok)  # noqa: E731
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.get("lr", 1e-5))
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    log = []
    for it in range(iters):
        batch = random.Random(it).sample(rows, min(P, len(rows)))
        comps = codec.generate(model, [r["prompt"] for r in batch], cfg.get("max_new", 512), 1.0, G)
        Rw = torch.tensor([[reward(r, c) for c in cs] for r, cs in zip(batch, comps)])
        loss, m = algos.grpo_loss(model, _AdapterOffRef(model), [r["prompt"] for r in batch], comps, Rw, beta=cfg.get("beta", 0.02), codec=codec,
                                  max_new=cfg.get("max_new", 512))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        log.append({"it": it, **m})
        with open(out / "grpo_log.jsonl", "a") as f:
            f.write(json.dumps(log[-1]) + "\n")
        if (it + 1) % cfg.get("save_every", 25) == 0:
            model.hf.save_pretrained(out / "adapter")
    model.hf.save_pretrained(out / "adapter")
    return {"license": lic, **plan, "iterations": iters, "final_reward": log[-1]["reward"] if log else None}


def run_merge(cfg: Dict[str, Any], dry_run: bool = True) -> Dict[str, Any]:
    """cfg: {method: slerp|ties|dare|dare_ties|task_arithmetic, base: path, models: [paths], out: path, t/density/drop/lam}. State dicts are
    loaded on CPU one tensor-key at a time is NOT done here (kept simple); 32B bf16 needs ~65 GB host RAM per model."""
    import torch
    from transformers import AutoModelForCausalLM
    if dry_run:
        return {"dry_run": True, "method": cfg["method"], "models": cfg["models"]}
    sds = [AutoModelForCausalLM.from_pretrained(p, torch_dtype=torch.bfloat16).state_dict() for p in cfg["models"]]
    base = AutoModelForCausalLM.from_pretrained(cfg["base"], torch_dtype=torch.bfloat16).state_dict() if cfg.get("base") else None
    m = cfg["method"]
    if m == "slerp":
        merged = merge_mod.slerp(sds[0], sds[1], cfg.get("t", 0.5))
    elif m == "ties":
        merged = merge_mod.ties(base, sds, cfg.get("density", 0.5), cfg.get("lam", 1.0))
    elif m in ("dare", "dare_ties"):
        merged = merge_mod.dare(base, sds, cfg.get("drop", 0.3), cfg.get("lam", 1.0), ties_sign=(m == "dare_ties"))
    else:
        merged = merge_mod.task_arithmetic(base, sds, cfg.get("lam", 0.5))
    tgt = AutoModelForCausalLM.from_pretrained(cfg["models"][0], torch_dtype=torch.bfloat16)
    tgt.load_state_dict(merged)
    tgt.save_pretrained(cfg["out"])
    return {"saved": cfg["out"], "method": m}

"""Staged SFT -> RFT -> GRPO QLoRA pipeline (Qwen3-32B on NVIDIA RTX PRO 6000 Blackwell, 96 GB) — one code path for the
GPU run and the CPU smoke run.

  memory_grid     estimator table (vincent.training.gpu): NF4 base, LoRA rank, seq len, checkpointing, micro-batch, 1..8 GPUs,
                  plus the GRPO rollout KV cache that the training estimator does not include. ESTIMATES, not measurements.
  check_gates     licence (strict, human verified_on), decontamination (train_guard.contamination), regression evidence
                  (pass: true), human approval token. Fail closed: any missing input = gate fails.
  Checkpointer    adapter-only (trainable params) + optimizer + step + RNG, atomic write, SHA-256 verified on resume,
                  per-stage `DONE` marker so a restarted job skips finished stages and resumes the current one mid-stage.
  run_staged      runs the stages through vincent.training.algos (sft_loss / rejection_sample / grpo_loss) with any
                  codec (TinyCodec or HFCodec), eval hook after every stage, stage-level regression stop, GRPO KL stop.
                  dry_run=True (the default) returns the plan and never touches weights; real execution additionally
                  requires every gate to pass. The CPU smoke path passes a randomly initialised tiny Qwen3 + peft LoRA.
Nothing in this module downloads weights, launches GPU work or submits Databricks jobs.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from .. import licensing
from . import algos
from .gpu.hw import GPUS
from .gpu.model import ALL_SPECS, Plan, train_memory, train_time

GiB = 2.0 ** 30
Pair = Tuple[str, str]


# ------------------------------------------------------------------ memory estimates
def kv_cache_gib(spec_name: str, sequences: int, tokens_per_seq: int, kv_bytes: float = 2.0) -> float:
    s = ALL_SPECS[spec_name]
    return 2 * s.layers * s.kv_heads * s.head_dim * kv_bytes * sequences * tokens_per_seq / GiB


def memory_grid(spec: str = "Qwen3-32B", gpu: str = "rtx_pro_6000_blackwell", n_gpus: Sequence[int] = (1, 2, 4, 8),
                ranks: Sequence[int] = (16, 64, 128), seqs: Sequence[int] = (2048, 4096, 8192, 16384),
                ckpts: Sequence[str] = ("full", "none"), micro: Sequence[int] = (1, 2, 4), optimizer: str = "adamw") -> List[Dict[str, Any]]:
    """QLoRA (NF4 base, bf16 compute, fp32 adapters) memory per GPU. Multi-GPU = data parallel, each GPU holds the full
    4-bit base (zero=0); FSDP+QLoRA (zero=3) is listed separately because its bitsandbytes support must be verified."""
    g, sp, rows = GPUS[gpu], ALL_SPECS[spec], []
    for n in n_gpus:
        for z in ((0,) if n == 1 else (0, 3)):
            for r in ranks:
                for S in seqs:
                    for ck in ckpts:
                        for mb in micro:
                            p = Plan("qlora", "nf4", ck, optimizer, S, mb, 1, r, "all_linear", True, False, False, False, z, n, True)
                            m = train_memory(sp, p, g)
                            t = train_time(sp, p, g)
                            rows.append({"n_gpus": n, "zero": z, "lora_r": r, "seq_len": S, "grad_ckpt": ck, "micro_batch": mb,
                                         "gib": {k: round(v, 1) for k, v in m["gib"].items()}, "fits": m["fits"],
                                         "trainable_params": int(m["trainable"]), "est_tokens_per_s_per_gpu": round(t["tokens_per_s"] / n, 1)})
    return rows


def grpo_memory(spec: str = "Qwen3-32B", gpu: str = "rtx_pro_6000_blackwell", lora_r: int = 32, prompt_len: int = 1024,
                max_new: int = 1024, prompts_per_iter: int = 8, group: int = 8, logprob_micro: int = 1) -> Dict[str, Any]:
    """GRPO on one GPU: training step (logprob micro-batch of full sequences, grad ckpt) + rollout KV cache for P*G
    sequences generated in one batch. Reference policy = adapters disabled (no second copy of the base)."""
    S = prompt_len + max_new
    p = Plan("qlora", "nf4", "full", "adamw", S, logprob_micro, 1, lora_r, "all_linear", True, False, False, False, 0, 1, False)
    m = train_memory(ALL_SPECS[spec], p, GPUS[gpu])
    kv = kv_cache_gib(spec, prompts_per_iter * group, S)
    base = m["gib"]["weights"] + m["gib"]["grads"] + m["gib"]["optimizer"]
    rollout_total = base * 1.06 + 1.5 + kv            # activations are freed during generation
    peak = max(m["gib"]["total"], rollout_total)
    return {"train_step_gib": round(m["gib"]["total"], 1), "rollout_kv_gib": round(kv, 1), "rollout_total_gib": round(rollout_total, 1),
            "peak_gib": round(peak, 1), "fits": peak <= 0.95 * GPUS[gpu].vram_gib,
            "note": "KV in bf16; HF generate without paged KV may need more. If it does not fit, generate in chunks of sequences."}


# ------------------------------------------------------------------ gates
def check_gates(cfg: Dict[str, Any], *, train_rows: Optional[List[dict]] = None, holdout_rows: Optional[List[dict]] = None,
                references: Optional[List[Tuple[str, str]]] = None, regression_evidence: Optional[dict] = None,
                approval_token: Optional[str] = None, registry: Optional[Dict[str, dict]] = None) -> Dict[str, Any]:
    from ..datafactory import train_guard
    models = [cfg["student"]] + list(cfg.get("teachers", []))
    ds = [licensing.check_student(cfg["student"], registry=registry, strict=True)] + \
         [licensing.check_teacher(t, registry=registry, strict=True) for t in cfg.get("teachers", [])]
    lic_blocked = [f"{d.model}: {d.reason}" for d in ds if not d.allowed]
    if train_rows is None or holdout_rows is None:
        decon = {"pass": False, "reason": "no train/holdout rows supplied"}
    else:
        c = train_guard.contamination(train_rows, holdout_rows, references if references is not None else train_guard.reference_texts())
        decon = {"pass": c["clean"], "counts": c["counts"]}
    reg_ok = bool(regression_evidence and regression_evidence.get("pass") is True)
    g = {"licence_verified": {"pass": not lic_blocked, "checked": models, "blocked": lic_blocked},
         "decontaminated_data": decon,
         "regression_gate": {"pass": reg_ok, "reason": "" if reg_ok else "no passing regression evidence"},
         "human_approval": {"pass": bool(approval_token), "reason": "" if approval_token else "no operator approval token"}}
    g["all_pass"] = all(v["pass"] for v in g.values())
    return g


# ------------------------------------------------------------------ checkpointing
def _trainable_state(model) -> Dict[str, torch.Tensor]:
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


class Checkpointer:
    """<root>/<stage>/step_<k>.pt + .sha256 (atomic rename); <root>/<stage>/DONE when the stage finished."""

    def __init__(self, root: Path, keep_last: int = 2, config_hash: Optional[str] = None):
        """config_hash: hash of the run config; stored in every checkpoint and DONE marker. Restoring a checkpoint or
        skipping a DONE stage written under a different hash raises ConfigMismatch (no silent mixing of runs)."""
        self.root, self.keep_last, self.config_hash = Path(root), keep_last, config_hash

    def _check_hash(self, found: Optional[str], what: str) -> None:
        if self.config_hash is not None and found != self.config_hash:
            from .trainer import ConfigMismatch
            raise ConfigMismatch(f"{what} was written under config_hash {str(found)[:12]}, current run is "
                                 f"{self.config_hash[:12]}; use a fresh checkpoint_dir for a changed config")

    def save(self, stage: str, step: int, model, opt, extra: Optional[dict] = None) -> Path:
        d = self.root / stage
        d.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        torch.save({"step": step, "trainable": _trainable_state(model), "optim": opt.state_dict() if opt else None,
                    "py_rng": random.getstate(), "torch_rng": torch.get_rng_state(), "extra": extra or {},
                    "config_hash": self.config_hash}, buf)
        data = buf.getvalue()
        path = d / f"step_{step:08d}.pt"
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        path.with_suffix(".sha256").write_text(hashlib.sha256(data).hexdigest())
        for old in sorted(d.glob("step_*.pt"))[:-self.keep_last]:
            old.unlink()
            old.with_suffix(".sha256").unlink(missing_ok=True)
        return path

    def latest(self, stage: str) -> Optional[dict]:
        """Newest checkpoint whose SHA-256 matches (a torn/corrupt newest file falls back to the previous one)."""
        for path in sorted((self.root / stage).glob("step_*.pt"), reverse=True):
            h = path.with_suffix(".sha256")
            data = path.read_bytes()
            if h.exists() and h.read_text().strip() == hashlib.sha256(data).hexdigest():
                return torch.load(io.BytesIO(data), weights_only=True)   # no arbitrary unpickling
        return None

    def restore(self, stage: str, model, opt) -> int:
        ck = self.latest(stage)
        if ck is None:
            return 0
        self._check_hash(ck.get("config_hash"), f"checkpoint {stage}/step_{int(ck['step']):08d}")
        params = dict(model.named_parameters())
        with torch.no_grad():
            for n, t in ck["trainable"].items():
                params[n].copy_(t)
        if opt is not None and ck["optim"] is not None:
            opt.load_state_dict(ck["optim"])
        random.setstate(ck["py_rng"])
        torch.set_rng_state(ck["torch_rng"])
        return int(ck["step"])

    def mark_done(self, stage: str, summary: dict) -> None:
        (self.root / stage).mkdir(parents=True, exist_ok=True)
        tmp = self.root / stage / "DONE.tmp"
        tmp.write_text(json.dumps({**summary, "config_hash": self.config_hash}, default=str))
        os.replace(tmp, self.root / stage / "DONE")

    def done(self, stage: str) -> Optional[dict]:
        p = self.root / stage / "DONE"
        if not p.exists():
            return None
        d = json.loads(p.read_text())
        self._check_hash(d.get("config_hash"), f"DONE marker of stage {stage}")
        return d


# ------------------------------------------------------------------ runner
class DryRunError(RuntimeError):
    pass


def dry_run_flag(value: Optional[str] = None) -> bool:
    """DRY_RUN guard: anything other than an explicit 'false'/'0'/'no' means dry run."""
    v = os.environ.get("DRY_RUN", "true") if value is None else value
    return str(v).strip().lower() not in ("false", "0", "no")


def _opt(model, lr):
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, betas=(0.9, 0.95), weight_decay=0.0)


def _sft_steps(stage, model, data, codec, ck, steps, lr, bs, seed, every, stop_after=None):
    opt = _opt(model, lr)
    start = ck.restore(stage, model, opt)
    model.train()
    for s in range(start, steps):
        batch = random.Random(seed * 1_000_003 + s).sample(list(data), min(bs, len(data)))
        loss, _ = algos.sft_loss(model, *codec.collate(batch))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        if (s + 1) % every == 0 or s + 1 == steps:
            ck.save(stage, s + 1, model, opt)
        if stop_after is not None and s + 1 >= stop_after:
            raise KeyboardInterrupt(f"simulated preemption after step {s + 1}")
    return {"resumed_from": start, "steps": steps}


class _AdapterOff:
    """Reference policy for (Q)LoRA = same network with adapters disabled; for plain modules a frozen copy."""

    def __init__(self, model):
        self.m = model
        hf = getattr(model, "hf", None)
        self.peft = hf is not None and hasattr(hf, "disable_adapter")
        if not self.peft:
            self.ref = copy.deepcopy(model).eval()
            for p in self.ref.parameters():
                p.requires_grad_(False)

    def __call__(self, ids):
        if self.peft:
            with self.m.hf.disable_adapter():
                return self.m(ids)
        return self.ref(ids)


def plan(cfg: Dict[str, Any]) -> Dict[str, Any]:
    st = cfg["stages"]
    return {"dry_run": True, "student": cfg["student"], "stages": [{"name": k, **v} for k, v in st.items()],
            "memory": {"sft": memory_grid(cfg.get("spec", "Qwen3-32B"), n_gpus=(1,), ranks=(cfg.get("lora_r", 64),),
                                          seqs=(cfg.get("max_len", 4096),), ckpts=("full",), micro=(1,)),
                       "grpo": grpo_memory(cfg.get("spec", "Qwen3-32B"), lora_r=cfg.get("lora_r", 64),
                                           max_new=st["grpo"].get("max_new", 1024), prompts_per_iter=st["grpo"].get("P", 8),
                                           group=st["grpo"].get("G", 8))}}


def run_staged(cfg: Dict[str, Any], model, codec, gold: Sequence[Pair], prompts: Sequence[str], verify: Callable[[str, str], bool],
               eval_fn: Callable[[Any], Dict[str, float]], ckpt_dir: Path, gates: Optional[Dict[str, Any]] = None,
               dry_run: bool = True, regression_tol: float = 0.02, only: Optional[str] = None,
               _stop_after: Optional[Dict[str, int]] = None, holdout_rows: Optional[List[dict]] = None,
               references: Optional[List[Tuple[str, str]]] = None) -> Dict[str, Any]:
    """Run sft -> rft -> grpo (cfg['stages'][name] hyper-parameters). Refuses unless dry_run is False AND gates['all_pass'].
    After each stage eval_fn(model) is logged; if the primary metric ('acc') drops by more than regression_tol versus the
    previous stage, the pipeline stops and the regressed stage is NOT marked done (its checkpoint is kept for analysis).
    only: run just this stage (one Databricks task per stage); earlier stages must be DONE and are restored from their
    checkpoints, later stages are left for their own tasks."""
    if dry_run:
        return plan(cfg)
    if not (gates and gates.get("all_pass")):
        raise DryRunError(f"gates not passed: {json.dumps({k: v for k, v in (gates or {}).items() if k != 'all_pass'}, default=str)[:400]}")
    from ..datafactory import train_guard
    # contamination guard on the data actually passed to the stages (the gates dict alone is caller-supplied):
    # gold SFT rows and RL prompts must not match holdout prompts or evaluation reference texts. Raises before any step.
    train_guard.guard_training_rows([{"prompt": p, "response": c} for p, c in gold] + [{"prompt": p} for p in prompts],
                                    holdout=holdout_rows, references=references)
    from .trainer import config_hash
    chash = config_hash(cfg)
    ck, st, seed = Checkpointer(Path(ckpt_dir), config_hash=chash), cfg["stages"], cfg.get("seed", 0)
    stop = _stop_after or {}
    from .lockfile import fingerprint
    report: Dict[str, Any] = {"stages": {}, "evals": {"base": eval_fn(model)}, "config_hash": chash,
                              "environment": fingerprint()}
    prev = report["evals"]["base"]["acc"]
    for name in ("sft", "rft", "grpo"):
        if name not in st:
            continue
        hp = st[name]
        if ck.done(name):
            ck.restore(name, model, None)
            if only == name:
                report["stages"][name] = {"skipped": "already DONE", **ck.done(name)}
                return report
            report["stages"][name] = {"skipped": "already DONE", **ck.done(name)}
            prev = ck.done(name)["eval"]["acc"]
            continue
        if only is not None and name != only:
            if list(st).index(name) < list(st).index(only):
                raise RuntimeError(f"stage {only} requested but earlier stage {name} is not DONE")
            break
        if name == "sft":
            info = _sft_steps(name, model, gold, codec, ck, hp["steps"], hp["lr"], hp["bs"], seed, hp.get("ckpt_every", 10), stop.get(name))
        elif name == "rft":
            dpath = ck.root / name / "rft_data.json"          # sampled once; a resumed stage reuses the same self-data
            if dpath.exists():
                data = json.loads(dpath.read_text())
            else:
                acc = algos.rejection_sample(model, list(prompts), verify, hp["n"], hp.get("temperature", 1.0), hp["max_new"],
                                             torch.Generator().manual_seed(seed + 17), codec=codec)
                data = [list(x) for x in list(gold) + acc]
                train_guard.guard_training_rows([{"prompt": p, "response": c} for p, c in acc], holdout=holdout_rows,
                                                references=references)      # self-generated rows can echo eval text
                dpath.parent.mkdir(parents=True, exist_ok=True)
                tmp = dpath.with_suffix(".tmp")
                tmp.write_text(json.dumps(data))
                os.replace(tmp, dpath)
            info = _sft_steps(name, model, [tuple(x) for x in data], codec, ck, hp["steps"], hp["lr"], hp["bs"], seed + 1,
                              hp.get("ckpt_every", 10), stop.get(name))
            info["accepted"] = len(data) - len(gold)
        else:
            info = _grpo(name, model, prompts, verify, codec, ck, hp, seed, stop.get(name))
        ev = eval_fn(model)
        report["evals"][name] = ev
        report["stages"][name] = info
        if ev["acc"] < prev - regression_tol:
            report["stopped"] = f"stage {name} regressed acc {prev:.3f} -> {ev['acc']:.3f} (tol {regression_tol})"
            return report
        ck.mark_done(name, {"eval": ev, **{k: v for k, v in info.items() if k != "log"}})
        prev = ev["acc"]
    return report


def _grpo(name, model, prompts, verify, codec, ck, hp, seed, stop_after):
    ref = _AdapterOff(model)
    opt = _opt(model, hp["lr"])
    start = ck.restore(name, model, opt)
    gen = torch.Generator().manual_seed(seed * 7919)
    rates = None
    if start:                    # resume the rollout sampler and the band filter exactly where the checkpoint left them
        extra = (ck.latest(name) or {}).get("extra", {})
        if "gen" in extra:
            gen.set_state(extra["gen"])
        rates = extra.get("rates")
    T, max_new, lo, hi = hp.get("temperature", 1.0), hp["max_new"], *hp.get("band", (0.1, 0.8))
    log, stopped = [], None
    model.train()
    for it in range(start, hp["iters"]):
        if it % hp.get("refilter_every", 10) == 0 or rates is None:
            rates = [sum(verify(p, c) for c in cs) / hp["G"] for p, cs in
                     zip(prompts, codec.generate(model, list(prompts), max_new, T, hp["G"], gen))]
        pool = [p for p, r in zip(prompts, rates) if lo <= r <= hi]
        if len(pool) < hp["P"]:
            stopped = f"band pool {len(pool)} < P at iter {it}"
            break
        ps = random.Random(seed * 104729 + it).sample(pool, hp["P"])
        comps, R = algos.rollout(model, ps, hp["G"], lambda p, c: float(verify(p, c)), T, max_new, gen, codec=codec)
        loss, met = algos.grpo_loss(model, ref, ps, comps, R, beta=hp["beta"], codec=codec, max_new=max_new, temperature=T)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        log.append({"it": it, **met})
        if (it + 1) % hp.get("ckpt_every", 5) == 0:
            ck.save(name, it + 1, model, opt, {"gen": gen.get_state(), "rates": rates})
        if met["kl"] > hp.get("kl_stop", 0.5):
            stopped = f"kl {met['kl']:.3f} > kl_stop at iter {it}"
            break
        if stop_after is not None and it + 1 >= stop_after:
            raise KeyboardInterrupt(f"simulated preemption after iter {it + 1}")
    ck.save(name, len(log) + start, model, opt, {"gen": gen.get_state(), "rates": rates})
    return {"resumed_from": start, "iters_run": len(log), "stopped": stopped, "log": log}


# ------------------------------------------------------------------ Databricks job JSON (never submitted here)
def databricks_job(cfg: Dict[str, Any], node_type: str = "<OPERATOR: RTX PRO 6000 Blackwell node type>", n_gpus: int = 1,
                   notebook: str = "/Workspace/Repos/vincent-ai/notebooks/10_staged_qlora") -> Dict[str, Any]:
    """Jobs API 2.1 payload: one task per stage chained with depends_on; DRY_RUN defaults to 'true' in every task."""
    tasks, prev = [], None
    for name in cfg["stages"]:
        t = {"task_key": f"stage_{name}", "notebook_task": {"notebook_path": notebook, "base_parameters": {
                "DRY_RUN": "true", "STAGE": name, "CONFIG": cfg.get("config_path", "configs/staged_qlora_rtxpro6000.yaml"),
                "APPROVAL_TOKEN": "<OPERATOR>", "REGRESSION_EVIDENCE": "<OPERATOR: path to passing gate JSON>"}},
             "job_cluster_key": "gpu", "max_retries": 2, "min_retry_interval_millis": 60000, "retry_on_timeout": True,
             # a retry re-runs the notebook: the stage is idempotent (DONE marker skip, mid-stage resume from the newest
             # SHA-verified checkpoint, config_hash mismatch refuses to mix runs), so retries never restart from step 0
             "timeout_seconds": 36 * 3600}
        if prev:
            t["depends_on"] = [{"task_key": prev}]
        tasks.append(t)
        prev = t["task_key"]
    return {"name": "vincent-staged-qlora-qwen3-32b", "max_concurrent_runs": 1, "timeout_seconds": 72 * 3600,
            "tags": {"project": "vincent", "dry_run_generated": "true"},
            "job_clusters": [{"job_cluster_key": "gpu", "new_cluster": {
                "spark_version": "<OPERATOR: ML GPU runtime with CUDA >= 12.8 (sm_120)>", "node_type_id": node_type,
                "num_workers": 0, "spark_conf": {"spark.databricks.cluster.profile": "singleNode", "spark.master": "local[*]"},
                "custom_tags": {"ResourceClass": "SingleNode", "gpus": str(n_gpus)}}}],
            "tasks": tasks}

"""Training strategies for the independent Vincent model: distillation, RL with verified rewards, adaptive curriculum,
and the staged recipe that chains them. Built on the existing pieces (algos.multi_teacher_kd_loss / grpo_loss /
rejection_sample, grpo.collect_rollout_batch / grpo_update_epochs, algolab.core.train_loop, curriculum.pacing,
licensing) rather than re-implementing them.

  Knowledge distillation
    logit_kd        token-level KD from a frozen LOCAL teacher with logits: (1-a) CE(gold) + a T^2 KL(p_T || p_S).
    seq_kd_data     sequence-level KD: the teacher (a local model or any prompt->text fn) answers prompts, only
                    verifier-accepted answers are kept. The licence gate runs BEFORE any teacher call
                    (licensing.require_teachers, fail-closed); a verified-solution set is the degenerate teacher.
  RL with verified rewards
    pass_rates      per-prompt empirical pass rate under the current policy (n samples, exact/sandbox verifier).
    band_filter     keep prompts whose pass rate lies in [lo, hi] (default 10-80%): outside it GRPO groups carry no
                    signal (all fail / all pass) and waste rollouts.
    grpo_rlvr       GRPO (stored rollout log-probs, multi-epoch clipped updates, k3 KL to a frozen reference) with band
                    filtering, frac_pos (share of groups with reward variance) and KL monitoring; stops early when the
                    KL exceeds kl_stop (guard against drift / reward hacking).
  Curriculum
    competence_curriculum   adaptive SFT: every `probe_every` steps measure each training item's greedy pass status;
                    sample mostly from the frontier (unsolved items, ordered by static difficulty and admitted at
                    competence-paced rate) and a replay share from solved items to prevent forgetting.
  Staged recipe
    staged          SFT (optionally curriculum) -> RFT (rejection-sampled verified self-data) -> GRPO (band filtered).
Every function returns a `compute` dict (gradient steps, sampled sequences, teacher calls) so arms can be compared
at known cost.
"""
from __future__ import annotations

import copy
import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from .. import licensing
from . import algos, grpo as GRPO
from .algolab.core import train_loop
from .curriculum import pacing
from .tinylm import collate, generate

Pair = Tuple[str, str]
Verify = Callable[[str, str], bool]


def _batch(data: Sequence[Pair], bs: int, seed: int, step: int) -> List[Pair]:
    rng = random.Random(seed * 1_000_003 + step)
    return rng.sample(list(data), min(bs, len(data)))


# ------------------------------------------------------------------ knowledge distillation
def logit_kd(student, teacher, data: Sequence[Pair], steps: int, lr: float = 3e-3, bs: int = 64, seed: int = 0,
             T: float = 2.0, alpha: float = 0.5) -> Dict[str, object]:
    """Token-level KD on gold sequences. Teacher frozen; both must share the tokenizer (true for TinyLM)."""
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    def fn(s):
        ids, mask = collate(_batch(data, bs, seed, s))
        sl = student(ids)[:, :-1]
        with torch.no_grad():
            tl = teacher(ids)[:, :-1]
        kd = algos.multi_teacher_kd_loss(sl, [tl], mask[:, 1:], ids[:, 1:], T=T, mode="static")
        ce, _ = algos.sft_loss(student, ids, mask)
        return alpha * kd + (1 - alpha) * ce, {"kd": float(kd.detach())}
    log = train_loop(student, fn, steps, lr)
    return {"log": log, "compute": {"grad_steps": steps, "teacher_forward_batches": steps}}


def seq_kd_data(teacher: Callable[[Sequence[str]], List[str]] | torch.nn.Module, prompts: Sequence[str], verify: Optional[Verify],
                teacher_name: str, registry=None, strict: bool = False, n: int = 1, temperature: float = 0.0,
                max_new: int = 6) -> Dict[str, object]:
    """Teacher answers -> verified (prompt, answer) pairs. Raises licensing.LicenseError before the first teacher call
    when `teacher_name` is not cleared for output distillation (strict=True also requires human verified_on)."""
    licensing.require_teachers([teacher_name], strict=strict, registry=registry)
    if isinstance(teacher, torch.nn.Module):
        outs = generate(teacher, list(prompts), max_new, temperature, n)
    else:
        outs = [[o] for o in teacher(list(prompts))]
    recs, rejected = [], 0
    for p, cs in zip(prompts, outs):
        good = [c for c in cs if verify is None or verify(p, c)]
        if good:
            recs.append((p, min(good, key=len)))
        else:
            rejected += 1
    return {"pairs": recs, "rejected": rejected, "teacher": teacher_name, "compute": {"teacher_samples": len(prompts) * n}}


# ------------------------------------------------------------------ RL with verified rewards
@torch.no_grad()
def pass_rates(model, prompts: Sequence[str], verify: Verify, n: int = 8, temperature: float = 1.0, max_new: int = 6,
               gen: Optional[torch.Generator] = None) -> List[float]:
    outs = generate(model, list(prompts), max_new, temperature, n, gen)
    return [sum(bool(verify(p, c)) for c in cs) / n for p, cs in zip(prompts, outs)]


def band_filter(prompts: Sequence[str], rates: Sequence[float], lo: float = 0.1, hi: float = 0.8) -> List[str]:
    if not 0 <= lo <= hi <= 1:
        raise ValueError("need 0 <= lo <= hi <= 1")
    return [p for p, r in zip(prompts, rates) if lo <= r <= hi]


def grpo_rlvr(base, prompts: Sequence[str], reward_fn: Callable[[str, str], float], verify: Verify, iters: int, P: int = 8,
              G: int = 8, lr: float = 5e-4, beta: float = 0.02, clip: float = 0.2, band: Tuple[float, float] = (0.1, 0.8),
              probe_n: int = 8, refilter_every: int = 20, kl_stop: float = 0.5, seed: int = 0, max_new: int = 6,
              adv_mode: str = "grpo", probe_cap: int = 256, temperature: float = 1.0, *,
              ppo_epochs: int = 1, clip_high: Optional[float] = None, adv_clip: Optional[float] = None,
              rollout_chunk_seqs: Optional[int] = None, micro_batch_seqs: Optional[int] = None,
              max_epoch_kl: Optional[float] = None) -> Dict[str, object]:
    """Returns {model, log, compute, band_stats}. Each iteration: sample P in-band prompts, G completions each,
    verified reward, stored rollout log-probs, and `ppo_epochs` clipped GRPO updates with k3 KL to the frozen start policy."""
    model, ref = copy.deepcopy(base), copy.deepcopy(base)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    gen = torch.Generator().manual_seed(seed)
    shuffle_rng = random.Random(seed * 131071 + 7)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    prompts, log, band_stats = list(prompts), [], []
    sampled, steps, pool = 0, 0, []
    stopped = None
    for it in range(iters):
        if it % refilter_every == 0:
            probe = prompts if len(prompts) <= probe_cap else random.Random(seed * 31 + it).sample(prompts, probe_cap)
            rates = pass_rates(model, probe, verify, probe_n, temperature, max_new, gen)
            sampled += len(probe) * probe_n
            pool = band_filter(probe, rates, *band)
            band_stats.append({"iter": it, "in_band": len(pool), "total": len(probe),
                               "mean_pass": sum(rates) / max(1, len(rates))})
        if len(pool) < P:            # too few informative prompts: no useful gradient left at this difficulty
            stopped = stopped or f"band pool {len(pool)} < P={P} at iter {it}"
            break
        rng = random.Random(seed * 104729 + it)
        ps = rng.sample(pool, P)
        batch = GRPO.collect_rollout_batch(
            model, ref, ps, G, reward_fn,
            temperature=temperature, max_new=max_new, gen=gen,
            adv_mode=adv_mode, adv_clip=adv_clip,
            rollout_chunk_seqs=rollout_chunk_seqs, micro_batch_seqs=micro_batch_seqs,
            need_ref_logp=bool(beta),
        )
        sampled += P * G
        met = GRPO.grpo_update_epochs(
            model, opt, batch,
            ppo_epochs=ppo_epochs, clip=clip, clip_high=clip_high, beta=beta,
            micro_batch_seqs=micro_batch_seqs, grad_clip=1.0, max_epoch_kl=max_epoch_kl,
            shuffle_rng=shuffle_rng,
        )
        steps += met["epochs_run"]
        log.append({k: v for k, v in met.items() if k != "epoch_metrics"})
        if met["kl"] > kl_stop:
            stopped = f"kl {met['kl']:.3f} > kl_stop {kl_stop} at iter {it}"
            break
    return {"model": model, "log": log, "band_stats": band_stats, "stopped": stopped,
            "compute": {"grad_steps": steps, "sampled_sequences": sampled}}


# ------------------------------------------------------------------ competence-based adaptive curriculum
@torch.no_grad()
def solved_mask(model, data: Sequence[Pair], verify: Verify, max_new: int = 6) -> List[bool]:
    outs = generate(model, [p for p, _ in data], max_new, 0.0, 1)
    return [bool(verify(p, o[0])) for (p, _), o in zip(data, outs)]


def competence_curriculum(model, data: Sequence[Pair], difficulty: Sequence[float], verify: Verify, steps: int,
                          lr: float = 3e-3, bs: int = 64, seed: int = 0, probe_every: int = 50, replay: float = 0.25,
                          ramp: Optional[int] = None, g0: float = 0.3, probe_cap: int = 600) -> Dict[str, object]:
    """Frontier = unsolved items admitted so far (admission follows pacing() over static difficulty); replay = solved
    items (rehearsal against forgetting). Solved status is re-measured on a rotating probe of <= probe_cap items."""
    data = list(data)
    order = sorted(range(len(data)), key=lambda i: difficulty[i])
    solved = [False] * len(data)
    ramp = ramp or max(1, steps // 2)
    probes, hist = 0, []
    st = {"frontier": order}

    def refresh(s):
        nonlocal probes
        k = max(bs, int(len(order) * pacing(s, ramp, g0)))
        admitted = order[:k]
        rng = random.Random(seed * 31 + s)
        probe = admitted if len(admitted) <= probe_cap else rng.sample(admitted, probe_cap)
        for i, ok in zip(probe, solved_mask(model, [data[i] for i in probe], verify)):
            solved[i] = ok
        probes += len(probe)
        st["frontier"] = [i for i in admitted if not solved[i]] or admitted
        st["solved"] = [i for i in order if solved[i]]
        hist.append({"step": s, "admitted": k, "frontier": len(st["frontier"]), "solved": len(st["solved"])})

    def fn(s):
        if s % probe_every == 0:
            refresh(s)
        rng = random.Random(seed * 1_000_003 + s)
        k_rep = int(bs * replay) if st.get("solved") else 0
        fr = st["frontier"]
        batch = [data[i] for i in rng.choices(fr, k=bs - k_rep)] + [data[i] for i in rng.choices(st.get("solved") or fr, k=k_rep)]
        return algos.sft_loss(model, *collate(batch))
    log = train_loop(model, fn, steps, lr)
    return {"log": log, "history": hist, "compute": {"grad_steps": steps, "probe_generations": probes}}


# ------------------------------------------------------------------ rejection-sampling fine-tuning
def rft(model, gold: Sequence[Pair], prompts: Sequence[str], verify: Verify, steps: int, n: int = 8, lr: float = 2e-3,
        bs: int = 64, seed: int = 0, max_new: int = 6) -> Dict[str, object]:
    """Sample n per prompt, keep the shortest verified answer, continue SFT on gold + accepted self-data."""
    gen = torch.Generator().manual_seed(seed + 17)
    acc = algos.rejection_sample(model, list(prompts), verify, n, 1.0, max_new, gen)
    data = list(gold) + acc

    def fn(s):
        return algos.sft_loss(model, *collate(_batch(data, bs, seed + 1, s)))
    train_loop(model, fn, steps, lr)
    return {"accepted": len(acc), "compute": {"grad_steps": steps, "sampled_sequences": len(prompts) * n}}

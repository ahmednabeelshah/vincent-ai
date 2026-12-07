"""Compounding improvement engine (Part A).

One cycle =
  1. weakness identification   per-skill accuracy (+Wilson CI) and error analysis on a diagnostic set;
  2. targeted generation       programmatic examples of the weakest unmastered skill (exact answers);
  3. independent verification  every example re-checked by two independent checkers (skills.verify_example);
  4. specialist retraining     candidate = champion fine-tuned on targeted data mixed with a replay buffer of
                               previously-mastered skills, optionally with an EWC penalty (full fine-tune) or as a
                               LoRA adapter that is merged on promotion;
  5. held-out evaluation       champion and candidate scored on the SAME gate items (hash-partitioned split);
  6. promotion gate            promote iff the target skill improves (paired-bootstrap CI lower bound > 0 and
                               delta >= min_gain) AND no previously-mastered skill drops by more than ``tol`` AND no
                               other skill shows a statistically clear regression (CI upper bound < 0 with delta<-tol).
Rejected candidates are discarded; the champion is unchanged, so a bad candidate can never degrade the system.

Anti-forgetting.
* Replay: training batches are a mixture  (1-rho) * targeted + rho * replay, where the replay buffer is a per-skill
  reservoir sample (Vitter's algorithm R) of verified examples of every skill already mastered. Rehearsal keeps the
  gradient of the old-task loss in the optimisation objective.
* EWC (Kirkpatrick et al. 2017): Laplace approximation of the posterior over the old tasks around the champion
  theta*, with diagonal (empirical) Fisher F_i = E[(d log p / d theta_i)^2] estimated on replay minibatches. The
  candidate minimises  L_new(theta) + (lambda/2) * sum_i F_i (theta_i - theta*_i)^2 .  F is normalised to mean 1 so
  that lambda is an interpretable anchor strength independent of model size.

Compute-matched baseline: ``targeting="uniform"`` runs the identical loop (same steps, examples, replay, EWC, gate)
but generates examples uniformly over ALL skills instead of the weakest one, isolating the value of targeting.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from vincent.training import algos, lora
from vincent.training.tinylm import collate, generate
from vincent.training.trainer import Trainer, TrainerConfig

from . import skills as S
from . import stats

Pair = Tuple[str, str]


# ------------------------------------------------------------------ replay buffer
class ReplayBuffer:
    """Per-skill reservoir sampling (algorithm R): after seeing N items of a skill, each is retained with probability
    capacity/N, so the buffer is a uniform sample of everything offered for that skill."""

    def __init__(self, capacity_per_skill: int = 1000, seed: int = 0):
        self.cap = capacity_per_skill
        self.rng = random.Random(f"replay|{seed}")
        self.items: Dict[str, List[Pair]] = {}
        self.seen: Dict[str, int] = {}

    def add(self, skill: str, pairs: Sequence[Pair]) -> None:
        buf = self.items.setdefault(skill, [])
        for p in pairs:
            n = self.seen.get(skill, 0) + 1
            self.seen[skill] = n
            if len(buf) < self.cap:
                buf.append(p)
            else:
                j = self.rng.randrange(n)
                if j < self.cap:
                    buf[j] = p

    def skills(self) -> List[str]:
        return sorted(k for k, v in self.items.items() if v)

    def sample(self, k: int, rng: random.Random, only: Optional[Sequence[str]] = None) -> List[Pair]:
        """k examples, skills balanced (uniform over skills, then uniform within skill)."""
        sk = [s for s in (only or self.skills()) if self.items.get(s)]
        if not sk or k <= 0:
            return []
        return [rng.choice(self.items[rng.choice(sk)]) for _ in range(k)]

    def __len__(self) -> int:
        return sum(len(v) for v in self.items.values())


# ------------------------------------------------------------------ EWC
def fisher_diag(model: nn.Module, data: Sequence[Pair], n_batches: int = 16, bs: int = 32, seed: int = 0) -> Dict[str, torch.Tensor]:
    """Empirical diagonal Fisher (minibatch approximation), normalised to mean 1 over all trainable parameters."""
    rng = random.Random(f"fisher|{seed}")
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    F = {n: torch.zeros_like(p) for n, p in params.items()}
    was = model.training
    model.train()
    for _ in range(n_batches):
        ids, mask = collate(rng.sample(list(data), min(bs, len(data))))
        model.zero_grad(set_to_none=True)
        loss, _ = algos.sft_loss(model, ids, mask)
        loss.backward()
        for n, p in params.items():
            if p.grad is not None:
                F[n] += p.grad.detach() ** 2 / n_batches
    model.zero_grad(set_to_none=True)
    model.train(was)
    tot = sum(f.sum() for f in F.values())
    cnt = sum(f.numel() for f in F.values())
    mean = float(tot / max(1, cnt)) or 1.0
    return {n: f / mean for n, f in F.items()}


def ewc_penalty(model: nn.Module, anchor: Dict[str, torch.Tensor], fisher: Dict[str, torch.Tensor]) -> torch.Tensor:
    pen = torch.zeros(())
    for n, p in model.named_parameters():
        if n in fisher:
            pen = pen + (fisher[n] * (p - anchor[n]) ** 2).sum()
    return pen


# ------------------------------------------------------------------ LoRA specialist
def merge_and_unwrap(model: nn.Module) -> nn.Module:
    """Fold every LoRALinear delta into its base weight and replace it by a plain nn.Linear (so the merged model has the
    original architecture and can receive another adapter in the next cycle). All params become trainable again."""
    for name, mod in list(model.named_modules()):
        for cn, ch in list(mod.named_children()):
            if isinstance(ch, lora.LoRALinear):
                if ch.quantized:
                    raise ValueError("cannot unwrap a quantised LoRA layer exactly")
                lin = nn.Linear(ch.in_features, ch.out_features, bias=ch.bias is not None)
                with torch.no_grad():
                    lin.weight.copy_(ch.weight if ch.merged else ch.weight + ch.delta())
                    if ch.bias is not None:
                        lin.bias.copy_(ch.bias)
                setattr(mod, cn, lin)
    for p in model.parameters():
        p.requires_grad = True
    return model


# ------------------------------------------------------------------ config / records
@dataclass
class EngineConfig:
    targeting: str = "weakest"        # weakest | uniform (compute-matched non-targeted baseline)
    mode: str = "full"                # full (fine-tune + replay/EWC) | lora (adapter per weakness, merged on promotion)
    mastery: float = 0.9              # dev accuracy at which a skill counts as mastered
    replay_min_acc: Optional[float] = None   # skills with dev accuracy >= this are replayed; None = only mastered skills
    dev_n: int = 60                   # diagnostic items per skill (train split, fresh seed)
    gate_n: int = 100                 # gate items per skill (gate split)
    gen_n: int = 2000                 # generated examples per cycle
    steps: int = 400
    lr: float = 2e-3
    bs: int = 64
    replay_frac: float = 0.5
    replay_capacity: int = 1000
    ewc_lambda: float = 0.0
    lora_r: int = 16
    min_gain: float = 0.05
    tol: float = 0.03
    boot_iters: int = 2000
    max_attempts: int = 1             # failed attempts per skill before it is skipped
    max_new: int = 6


@dataclass
class Candidate:
    name: str
    target: str
    data: List[Pair]
    replay_frac: float
    lr: float
    ewc_lambda: float
    verified: bool = True
    note: str = ""


def _verified_train_pair(pair: Pair, allowed_skills: Sequence[str]) -> bool:
    """Recompute truth and split membership; never trust a candidate's label."""
    try:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            return False
        prompt, answer = pair
        if not isinstance(prompt, str) or not isinstance(answer, str):
            return False
        if len(prompt) > 128 or len(answer) > 128:
            return False
        a, op, b = S.parse(prompt)
        # Reject alternate spellings of the same expression that would change
        # its hash partition (e.g. inserted whitespace).
        if prompt != S.render(a, op, b)[0]:
            return False
        return (S.split_of(prompt) == "train" and S.skill_of(prompt) in allowed_skills
                and S.verify_example(prompt, answer))
    except (ValueError, TypeError, SyntaxError, OverflowError, KeyError, RecursionError):
        return False


def _rejected_gate(reason: str) -> Dict[str, Any]:
    return {"passed": False, "reasons": [reason], "target_test": None, "per_skill": {}}


def _state_hash(model: nn.Module) -> str:
    h = hashlib.sha1()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().float().numpy().tobytes())
    return h.hexdigest()[:12]


def score_items(model: nn.Module, items: Dict[str, List[Pair]], max_new: int = 6) -> Tuple[Dict[str, List[float]], Dict[str, List[str]]]:
    """Greedy-decode every item; returns per-skill 0/1 scores (in item order) and raw predictions."""
    flat = [(s, p, a) for s, v in items.items() for p, a in v]
    outs = generate(model, [p for _, p, _ in flat], max_new, 0.0, 1) if flat else []
    if len(outs) != len(flat):
        raise ValueError("Incomplete held-out predictions; evaluation aborted")
    scores: Dict[str, List[float]] = {s: [] for s in items}
    preds: Dict[str, List[str]] = {s: [] for s in items}
    for (s, p, a), o in zip(flat, outs):
        scores[s].append(1.0 if S.verify_example(p, o[0].strip()) else 0.0)
        preds[s].append(o[0])
    return scores, preds


def acc_table(scores: Dict[str, List[float]]) -> Dict[str, float]:
    return {s: (sum(v) / len(v) if v else 0.0) for s, v in scores.items()}


def macro(scores: Dict[str, List[float]]) -> float:
    t = acc_table(scores)
    return sum(t.values()) / max(1, len(t))


def gate_decision(champ: Dict[str, List[float]], cand: Dict[str, List[float]], target: Optional[str], mastered: Sequence[str],
                  cfg: EngineConfig, seed: int = 0, comparisons: int = 1) -> Dict[str, Any]:
    """Paired item-level gate; candidate selection uses a Bonferroni-adjusted gain CI."""
    if (not champ or set(champ) != set(cand) or
            (target not in (None, "uniform") and target not in champ) or
            not set(mastered).issubset(champ)):
        return _rejected_gate("Incomplete or mismatched evaluation domains")
    for skill in champ:
        if (not champ[skill] or len(champ[skill]) != len(cand[skill]) or
                any(not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1
                    for v in list(champ[skill]) + list(cand[skill]))):
            return _rejected_gate("Invalid or unmatched paired evaluation scores")
    if type(comparisons) is not int or comparisons < 1:
        return _rejected_gate("Invalid candidate comparison count")
    if cfg.boot_iters < 1:
        return _rejected_gate("Invalid bootstrap iteration count")
    per = {s: stats.paired_bootstrap(cand[s], champ[s], cfg.boot_iters, seed) for s in champ}
    gain_alpha = 0.05 / comparisons
    reasons: List[str] = []
    if target is None or target == "uniform":
        all_c = [x for s in champ for x in cand[s]]
        all_b = [x for s in champ for x in champ[s]]
        tgt = stats.paired_bootstrap(all_c, all_b, cfg.boot_iters, seed, alpha=gain_alpha)
        tname = "pooled(all skills)"
    else:
        tgt = stats.paired_bootstrap(cand[target], champ[target], cfg.boot_iters, seed, alpha=gain_alpha)
        tname = target
    if not (tgt["lo"] > 0 and tgt["delta"] >= cfg.min_gain):
        reasons.append(f"no significant gain on {tname}: delta={tgt['delta']:+.3f} CI=[{tgt['lo']:+.3f},{tgt['hi']:+.3f}]")
    for s, r in per.items():
        if s == target:
            continue
        if s in mastered and r["delta"] < -cfg.tol:
            reasons.append(f"forgetting on mastered {s}: delta={r['delta']:+.3f} (tol {cfg.tol})")
        elif r["hi"] < 0 and r["delta"] < -cfg.tol:
            reasons.append(f"clear regression on {s}: delta={r['delta']:+.3f} CI=[{r['lo']:+.3f},{r['hi']:+.3f}]")
    return {"passed": not reasons, "reasons": reasons, "target_test": tgt,
            "gain_alpha": gain_alpha, "comparisons": comparisons,
            "per_skill": {s: {k: round(v, 4) for k, v in r.items()} for s, r in per.items()}}


# ------------------------------------------------------------------ engine
class CompoundingEngine:
    """Champion/candidate loop. ``log`` holds one JSON-serialisable record per cycle."""

    def __init__(self, champion: nn.Module, cfg: EngineConfig, seed: int = 0, base_data: Optional[Dict[str, List[Pair]]] = None,
                 skills: Sequence[str] = S.SKILL_NAMES, on_record: Optional[Callable[[Dict[str, Any]], None]] = None):
        self.champion, self.cfg, self.seed, self.skills = champion, cfg, seed, list(skills)
        self.replay = ReplayBuffer(cfg.replay_capacity, seed)
        self.attempts: Dict[str, int] = {}
        self.log: List[Dict[str, Any]] = []
        self.version = 0
        self.on_record = on_record
        self.train_steps_used = 0
        self.gate_items = {s: S.make(s, cfg.gate_n, f"gate{seed}", "gate") for s in self.skills}
        self._champ_gate: Optional[Dict[str, List[float]]] = None
        self.base_data = base_data or {}

    # ---- 1. weakness identification
    def diagnose(self, cycle: int) -> Dict[str, Any]:
        dev = {s: S.make(s, self.cfg.dev_n, f"dev{self.seed}-{cycle}", "train", unique=True) for s in self.skills}
        scores, preds = score_items(self.champion, dev, self.cfg.max_new)
        ea = S.error_analysis([p for s in dev for p, _ in dev[s]], [o for s in dev for o in preds[s]])
        table = {}
        for s in self.skills:
            k, n = int(sum(scores[s])), len(scores[s])
            table[s] = {"acc": k / max(1, n), "n": n, "ci95": [round(x, 3) for x in stats.wilson(k, n)],
                        "errors": ea["error_types"].get(s, {})}
        return {"skills": table, "feature_error_rate": ea["feature_error_rate"]}

    def mastered(self, diag: Dict[str, Any]) -> List[str]:
        return [s for s, v in diag["skills"].items() if v["acc"] >= self.cfg.mastery]

    def choose_target(self, diag: Dict[str, Any]) -> Optional[str]:
        if self.cfg.targeting == "uniform":
            return "uniform"
        cands = [(v["acc"], s) for s, v in diag["skills"].items()
                 if v["acc"] < self.cfg.mastery and self.attempts.get(s, 0) < self.cfg.max_attempts]
        return min(cands)[1] if cands else None

    # ---- 2+3. targeted generation + verification
    def generate(self, target: str, cycle: int) -> Tuple[List[Pair], Dict[str, int]]:
        sd = f"train{self.seed}-c{cycle}"
        raw = S.make_mix(self.skills, self.cfg.gen_n, sd, "train") if target == "uniform" else S.make(target, self.cfg.gen_n, sd, "train")
        kept, rej = S.verify_batch(raw)
        return kept, {"generated": len(raw), "verified": len(kept), "rejected": rej}

    # ---- 4. retraining
    def train_candidate(self, cand: Candidate, replay_skills: Sequence[str], cycle: int) -> nn.Module:
        cfg = self.cfg
        model = copy.deepcopy(self.champion)
        rho = cand.replay_frac if replay_skills else 0.0
        n_rep = int(round(cfg.bs * rho))
        data = cand.data
        seed = self.seed * 1000 + cycle

        def batch_fn(step: int):
            rng = random.Random(f"batch|{seed}|{cand.name}|{step}")
            b = [rng.choice(data) for _ in range(cfg.bs - n_rep)] + self.replay.sample(n_rep, rng, replay_skills)
            return collate(b)

        fisher, anchor = None, None
        if cand.ewc_lambda > 0 and replay_skills and cfg.mode == "full":
            rep = [p for s in replay_skills for p in self.replay.items.get(s, [])]
            fisher = fisher_diag(model, rep, seed=seed)
            anchor = {n: p.detach().clone() for n, p in model.named_parameters()}
        if cfg.mode == "lora":
            lora.apply_lora(model, r=cfg.lora_r, alpha=2 * cfg.lora_r)
        lam = cand.ewc_lambda

        def loss_fn(m, batch):
            loss, met = algos.sft_loss(m, *batch)
            if fisher is not None:
                pen = ewc_penalty(m, anchor, fisher)
                loss = loss + 0.5 * lam * pen
                met["ewc"] = float(pen.detach())
            return loss, met

        tc = TrainerConfig(steps=cfg.steps, lr=cand.lr, warmup=min(30, cfg.steps // 5), log_every=max(1, cfg.steps // 4), seed=seed)
        torch.manual_seed(seed)
        Trainer(model, loss_fn, batch_fn, tc).train(resume="none")
        self.train_steps_used += cfg.steps
        if cfg.mode == "lora":
            merge_and_unwrap(model)
        return model

    # ---- full cycle
    def champion_gate_scores(self) -> Dict[str, List[float]]:
        if self._champ_gate is None:
            self._champ_gate = score_items(self.champion, self.gate_items, self.cfg.max_new)[0]
        return self._champ_gate

    def run_cycle(self, cycle: int, extra: Sequence[Callable[["CompoundingEngine", str, List[Pair], int], Candidate]] = ()) -> Dict[str, Any]:
        t0 = time.time()
        cfg = self.cfg
        diag = self.diagnose(cycle)
        mastered = self.mastered(diag)
        thr = cfg.mastery if cfg.replay_min_acc is None else cfg.replay_min_acc
        replayable = [s for s, v in diag["skills"].items() if v["acc"] >= thr]     # superset of `mastered` when thr < mastery
        for s in replayable:                            # refresh replay with verified examples of replayable skills
            if s not in self.replay.items:
                src = self.base_data.get(s) or S.make(s, cfg.replay_capacity, f"replay{self.seed}", "train")
                self.replay.add(s, [tuple(p) for p in src if _verified_train_pair(p, [s])])
        target = self.choose_target(diag)
        rec: Dict[str, Any] = {"cycle": cycle, "champion_version": self.version, "diagnosis": diag, "mastered": mastered,
                               "replayed": replayable, "target": target, "candidates": []}
        if target is None:
            rec["stopped"] = "no unmastered skill with attempts left"
            self.log.append(rec)
            return rec
        data, gen = self.generate(target, cycle)
        rec["generation"] = gen
        cands = [Candidate("targeted" if target != "uniform" else "uniform", target, data, cfg.replay_frac, cfg.lr, cfg.ewc_lambda)]
        cands += [mk(self, target, data, cycle) for mk in extra]
        champ_scores = self.champion_gate_scores()
        best: Optional[Tuple[float, nn.Module, Dict[str, Any]]] = None
        # Recheck actual replay contents, not merely the original source or a
        # flag. Held-out/final items must never enter the training batches.
        for skill, pairs in list(self.replay.items.items()):
            self.replay.items[skill] = [tuple(p) for p in pairs if _verified_train_pair(p, [skill])]
        for c in cands:
            valid_target = c.target == "uniform" or c.target in self.skills
            allowed = self.skills if c.target == "uniform" else [c.target]
            verified = (c.verified is True and valid_target and bool(c.data)
                        and all(_verified_train_pair(p, allowed) for p in c.data))
            info = {"name": c.name, "note": c.note, "verified_data": verified, "n_train": len(c.data), "lr": c.lr,
                    "replay_frac": c.replay_frac, "ewc_lambda": c.ewc_lambda,
                    "gate_acc_champion": acc_table(champ_scores), "gate_macro_champion": macro(champ_scores),
                    "gate_acc_candidate": None, "gate_macro_candidate": None, "decision": "rejected"}
            rec["candidates"].append(info)
            if not verified:
                info["gate"] = _rejected_gate("Training data failed independent verification or train-split isolation")
                continue
            model = self.train_candidate(c, [s for s in replayable if s != target and self.replay.items.get(s)], cycle)
            cs = score_items(model, self.gate_items, cfg.max_new)[0]
            dec = gate_decision(champ_scores, cs, c.target, mastered, cfg, seed=self.seed + cycle,
                                comparisons=len(cands))
            info.update(gate=dec, gate_acc_candidate=acc_table(cs), gate_macro_candidate=macro(cs))
            if dec["passed"] and (best is None or macro(cs) > best[0]):
                best = (macro(cs), model, info)
        if best is not None:
            best[2]["decision"] = "promoted"
            self.champion = best[1]
            self.version += 1
            self._champ_gate = None
            if target != "uniform":
                safe = [tuple(p) for p in data if _verified_train_pair(p, [target])]
                self.replay.add(target, safe[: cfg.replay_capacity])
        elif target != "uniform":
            self.attempts[target] = self.attempts.get(target, 0) + 1
        rec["promoted"] = best[2]["name"] if best else None
        rec["champion_hash"] = _state_hash(self.champion)
        rec["seconds"] = round(time.time() - t0, 2)
        self.log.append(rec)
        if self.on_record:
            self.on_record(rec)
        return rec

    def run(self, n_cycles: int, extra_at: Optional[Dict[int, Sequence[Callable]]] = None) -> List[Dict[str, Any]]:
        for c in range(1, n_cycles + 1):
            r = self.run_cycle(c, (extra_at or {}).get(c, ()))
            if r.get("stopped"):
                break
        return self.log


# ------------------------------------------------------------------ sabotage candidates (must be rejected)
def corrupted_label_candidate(engine: CompoundingEngine, target: str, data: List[Pair], cycle: int) -> Candidate:
    """Verification BYPASSED and every label wrong by +-1/+-10. The gate must reject it."""
    bad = S.corrupt(data, seed=engine.seed * 31 + cycle)
    return Candidate("sabotage_corrupted_labels", target, bad, engine.cfg.replay_frac, engine.cfg.lr, engine.cfg.ewc_lambda,
                     verified=False, note=f"verifier would reject {S.verify_batch(bad)[1]}/{len(bad)} examples")


def forgetful_candidate(engine: CompoundingEngine, target: str, data: List[Pair], cycle: int) -> Candidate:
    """Targeted data only, no replay, no EWC, 5x learning rate: designed to cause catastrophic forgetting."""
    return Candidate("sabotage_no_replay_high_lr", target, data, 0.0, engine.cfg.lr * 5, 0.0, note="no replay/EWC, lr x5")


def summarize_log(log: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compact per-cycle view (drops the bulky diagnosis)."""
    out = []
    for r in log:
        out.append({"cycle": r["cycle"], "target": r["target"], "promoted": r.get("promoted"), "stopped": r.get("stopped"),
                    "candidates": [{k: c[k] for k in ("name", "decision", "gate_macro_champion", "gate_macro_candidate")}
                                   | {"reasons": c["gate"]["reasons"],
                                      "target_delta": round(t["delta"], 4) if t else None,
                                      "target_ci": [round(t["lo"], 4), round(t["hi"], 4)] if t else None}
                                   for c in r["candidates"] for t in [c["gate"]["target_test"]]]})
    return {"cycles": out}


def config_dict(cfg: EngineConfig) -> Dict[str, Any]:
    return json.loads(json.dumps(asdict(cfg)))

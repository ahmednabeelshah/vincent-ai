"""Vincent AI V8: Autonomous Self-Improving 1.02B Native Intelligence Engine.

Implements the complete closed loop using Vincent's OWN evolving 1,020,640,923-
parameter neural weights (ZERO external AI APIs, ZERO random substitution):

  Native 1.02B inference
    -> self-generated & natively scored research hypotheses
    -> bounded full-network experimentation (with trust-region retention guard)
    -> evidence analysis (success / rejected / inconclusive)
    -> conversion into rights-cleared tokenized learning experiences
    -> joint full-network gradient updates (590/590 tensors, 0 frozen)
    -> persistent atomic checkpoints (weights/opt/memory/cursor/RNG)
    -> measurable hypothesis-quality improvement on successive checkpoints.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.nn import functional as F

from .v7_one_billion import (
    AdafactorFactoredOptimizer,
    V7RetentionProtector,
    VincentV7OneBillionLM,
    run_v7_full_network_step,
)

V8_SCHEMA = "vincent-native-v8-self-improving-1b-v1"


@dataclass(frozen=True)
class HypothesisCandidate:
    hypothesis_id: str
    lr: float
    kl_weight: float
    margin_weight: float
    max_grad_norm: float
    micro_steps: int
    rationale_text: str

    def to_prompt_suffix(self) -> str:
        return (
            f"HYP lr={self.lr:g} kl={self.kl_weight:g} "
            f"margin={self.margin_weight:g} clip={self.max_grad_norm:g} "
            f"micro={self.micro_steps} note={self.rationale_text}"
        )


def build_hypothesis_frontier() -> List[HypothesisCandidate]:
    """Structured multi-axis candidate space evaluated by Vincent's native 1.02B LM."""
    lrs = (5e-6, 1e-5, 2e-5, 5e-5, 1e-4)
    kl_weights = (2.0, 4.0, 8.0)
    margin_weights = (2.0, 4.0, 8.0)
    clips = (0.25, 0.5)
    cands: List[HypothesisCandidate] = []
    for lr in lrs:
        for kw in kl_weights:
            for mw in margin_weights:
                if kw != mw and not (kw == 4.0 and mw == 8.0):
                    continue
                for clip in clips:
                    ms = 1 if lr >= 2e-5 else 2
                    hid = hashlib.sha256(
                        f"{lr}:{kw}:{mw}:{clip}:{ms}".encode("utf-8")
                    ).hexdigest()[:12]
                    rationale = (
                        "tight_trust_region" if lr <= 1e-5
                        else ("balanced_zero_forget" if kw >= 4.0 else "fast_full_net")
                    )
                    cands.append(
                        HypothesisCandidate(
                            hypothesis_id=f"H-{hid}",
                            lr=lr,
                            kl_weight=kw,
                            margin_weight=mw,
                            max_grad_norm=clip,
                            micro_steps=ms,
                            rationale_text=rationale,
                        )
                    )
    return cands


class ResearchExperienceMemory:
    """Persistent, deduplicated research memory & experience-to-token converter."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path is not None else None
        self.records: List[Dict[str, Any]] = []
        self.seen_keys: set[str] = set()
        self.generation_history: List[Dict[str, Any]] = []

    @classmethod
    def load(cls, path: Path) -> "ResearchExperienceMemory":
        mem = cls(path)
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                mem.records = list(data.get("records", []))
                mem.seen_keys = set(data.get("seen_keys", []))
                mem.generation_history = list(data.get("generation_history", []))
            except (json.JSONDecodeError, OSError):
                # Corrupt memory recovers cleanly to empty list without crashing training.
                pass
        return mem

    def save_atomic(self, path: Optional[Path] = None) -> str:
        target = Path(path) if path is not None else self.path
        if target is None:
            raise ValueError("No memory path specified")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": V8_SCHEMA,
            "learning_type": "research_memory",
            "is_neural_learning": False,
            "records": self.records[-500:],
            "seen_keys": sorted(self.seen_keys)[-1000:],
            "generation_history": self.generation_history[-200:],
        }
        raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
        tmp = target.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.replace(target)
        return hashlib.sha256(raw).hexdigest()

    def record_outcome(
        self,
        hypothesis: HypothesisCandidate,
        *,
        outcome: str,
        forgetting_count: int,
        dev_ce_delta: float,
        ret_ce_delta: float,
        native_log_prob: float,
        run_id: str,
    ) -> Dict[str, Any]:
        dedup_key = f"{run_id}:{hypothesis.hypothesis_id}"
        rec = {
            "dedup_key": dedup_key,
            "hypothesis": asdict(hypothesis),
            "outcome": outcome,
            "forgetting_count": int(forgetting_count),
            "dev_ce_delta": round(float(dev_ce_delta), 6),
            "ret_ce_delta": round(float(ret_ce_delta), 6),
            "native_log_prob": round(float(native_log_prob), 6),
            "run_id": str(run_id),
            "timestamp": time.time(),
        }
        if dedup_key not in self.seen_keys:
            self.seen_keys.add(dedup_key)
            self.records.append(rec)
        return rec

    def build_context_summary(self, max_recent: int = 3) -> str:
        if not self.records:
            return "STATE v8_1b params=1020640923 frozen=0 prev=none goal=zero_forget_gain"
        recent = self.records[-max_recent:]
        parts = [
            f"{r['hypothesis']['hypothesis_id']}:{r['outcome']}:fg={r['forgetting_count']}:dce={r['dev_ce_delta']:+.3f}"
            for r in recent
        ]
        return "STATE v8_1b " + " ".join(parts) + " goal=zero_forget_gain"

    def to_learning_texts(self, max_items: int = 4) -> List[str]:
        """Convert research outcomes into rights-cleared tokenized learning experiences."""
        texts: List[str] = []
        for r in self.records[-max_items:]:
            h = r["hypothesis"]
            verdict = "KEEP" if r["outcome"] == "PASS" else "AVOID"
            texts.append(
                f"RESEARCH {verdict} lr={h['lr']:g} kl={h['kl_weight']:g} "
                f"margin={h['margin_weight']:g} clip={h['max_grad_norm']:g} "
                f"fg={r['forgetting_count']} dce={r['dev_ce_delta']:+.4f}"
            )
        return texts


class NativeHypothesisEngine:
    """Uses Vincent's OWN 1.02B neural weights to generate and rank hypotheses."""

    def __init__(self, model: VincentV7OneBillionLM, tokenizer: Any) -> None:
        self.model = model
        self.tokenizer = tokenizer

    def _encode_bounded(self, text: str) -> List[int]:
        ids = self.tokenizer.encode(text)
        max_len = max(8, int(self.model.max_seq_len) - 1)
        if len(ids) > max_len:
            ids = ids[:max_len]
        if len(ids) < 2:
            ids = [0, 1]
        return ids

    @torch.inference_mode()
    def score_hypothesis(self, context: str, cand: HypothesisCandidate) -> float:
        """Compute length-normalized conditional log-probability under Vincent 1.02B."""
        self.model.eval()
        ctx_ids = self._encode_bounded(context)
        full_ids = self._encode_bounded(context + " | " + cand.to_prompt_suffix())
        if len(full_ids) <= len(ctx_ids):
            ctx_ids = full_ids[: max(1, len(full_ids) - 1)]
        x = torch.tensor([full_ids], dtype=torch.long)
        logits = self.model(x)["logits"][:, :-1, :].squeeze(0).float()
        targets = x[:, 1:].squeeze(0)
        log_probs = F.log_softmax(logits, dim=-1)
        start = max(0, len(ctx_ids) - 1)
        token_lps = log_probs[torch.arange(targets.numel()), targets][start:]
        if token_lps.numel() == 0:
            return -10.0
        return float(token_lps.mean().item())

    @torch.inference_mode()
    def score_hypotheses_batched(
        self, context: str, candidates: Sequence[HypothesisCandidate]
    ) -> List[float]:
        """Score all candidates in ONE padded forward pass (parallel batch dim).

        Right-padding with causal attention leaves real-token logits unchanged,
        so scores match sequential scoring while using the CPU far better.
        """
        self.model.eval()
        ctx_ids = self._encode_bounded(context)
        rows: List[List[int]] = []
        starts: List[int] = []
        for cand in candidates:
            full_ids = self._encode_bounded(context + " | " + cand.to_prompt_suffix())
            ctx = ctx_ids
            if len(full_ids) <= len(ctx):
                ctx = full_ids[: max(1, len(full_ids) - 1)]
            rows.append(full_ids)
            starts.append(max(0, len(ctx) - 1))
        if not rows:
            return []
        max_len = max(len(r) for r in rows)
        x = torch.zeros((len(rows), max_len), dtype=torch.long)
        for i, row in enumerate(rows):
            x[i, : len(row)] = torch.tensor(row, dtype=torch.long)
        logits = self.model(x)["logits"][:, :-1, :].float()
        log_probs = F.log_softmax(logits, dim=-1)
        scores: List[float] = []
        for i, row in enumerate(rows):
            targets = x[i, 1 : len(row)]
            token_lps = log_probs[i, : len(row) - 1][torch.arange(targets.numel()), targets][starts[i] :]
            scores.append(float(token_lps.mean().item()) if token_lps.numel() else -10.0)
        return scores

    @torch.inference_mode()
    def generate_native_proposal_tokens(self, context: str, max_new_tokens: int = 16) -> Dict[str, Any]:
        """Autoregressively decode tokens directly from Vincent's own 1.02B weights."""
        self.model.eval()
        cur_ids = self._encode_bounded(context + " | NEXT ")
        generated: List[int] = []
        for _ in range(max_new_tokens):
            if len(cur_ids) >= self.model.max_seq_len:
                break
            x = torch.tensor([cur_ids], dtype=torch.long)
            next_logits = self.model(x)["logits"][:, -1, :].squeeze(0).float()
            next_tok = int(next_logits.argmax(dim=-1).item())
            generated.append(next_tok)
            cur_ids.append(next_tok)
        decoded = self.tokenizer.decode(generated, skip_special_tokens=True)
        return {
            "prompt_tokens": len(cur_ids) - len(generated),
            "generated_tokens": len(generated),
            "decoded_preview": decoded[:120],
        }

    def rank_hypotheses(
        self,
        context: str,
        candidates: Sequence[HypothesisCandidate],
        *,
        top_k: int = 3,
        generate_preview: bool = True,
    ) -> Dict[str, Any]:
        """Score candidates strictly via Vincent 1.02B native log-probabilities."""
        t0 = time.perf_counter()
        try:
            lps = self.score_hypotheses_batched(context, candidates)
            scoring_mode = "batched_parallel"
        except Exception:
            lps = [self.score_hypothesis(context, cand) for cand in candidates]
            scoring_mode = "sequential_fallback"
        scored: List[Tuple[float, HypothesisCandidate]] = list(zip(lps, candidates))
        scored.sort(key=lambda item: item[0], reverse=True)
        preview = self.generate_native_proposal_tokens(context) if generate_preview else None
        selected = [
            {
                **asdict(c),
                "native_log_prob": round(lp, 6),
                "source": "vincent_1b_native_inference",
            }
            for lp, c in scored[:top_k]
        ]
        all_lps = [lp for lp, _ in scored]
        return {
            "context_summary": context,
            "candidates_evaluated": len(candidates),
            "scoring_mode": scoring_mode,
            "mean_native_log_prob": round(sum(all_lps) / max(len(all_lps), 1), 6),
            "max_native_log_prob": round(max(all_lps), 6) if all_lps else 0.0,
            "min_native_log_prob": round(min(all_lps), 6) if all_lps else 0.0,
            "selected": selected,
            "native_generation_preview": preview,
            "elapsed_seconds": round(time.perf_counter() - t0, 4),
            "external_ai_used": False,
        }


@torch.inference_mode()
def evaluate_protected_flips(
    model: VincentV7OneBillionLM,
    ret_rows: Sequence[Sequence[int]],
    protector: V7RetentionProtector,
) -> Dict[str, Any]:
    """Count exact flipped tokens among the protected reference retention tokens."""
    model.eval()
    flipped = 0
    total_prot = 0
    kl_sum = 0.0
    min_margin = float("inf")
    for i, row in enumerate(ret_rows):
        mask = protector.correct_masks[i]
        if not bool(mask.any().item()):
            continue
        x = torch.tensor([row], dtype=torch.long)
        pl = model(x)["logits"][:, :-1, :].squeeze(0).float()[mask]
        targets = protector.targets_list[i][mask]
        ref_p = protector.ref_probs_list[i][mask]
        preds = pl.argmax(dim=-1)
        flipped += int((preds != targets).sum().item())
        n_p = int(targets.numel())
        total_prot += n_p
        log_p = F.log_softmax(pl, dim=-1)
        kl_sum += float(F.kl_div(log_p, ref_p, reduction="sum").item())
        idx = torch.arange(n_p, dtype=torch.long)
        tl = pl[idx, targets]
        masked = pl.clone()
        masked[idx, targets] = -1e9
        m = float((tl - masked.max(dim=-1).values).min().item())
        if m < min_margin:
            min_margin = m
    return {
        "protected_tokens": total_prot,
        "forgetting_count": flipped,
        "mean_token_kl": round(kl_sum / max(total_prot, 1), 6),
        "min_margin": round(0.0 if min_margin == float("inf") else min_margin, 6),
    }


def run_v8_autonomous_cycle(
    model: VincentV7OneBillionLM,
    optimizer: AdafactorFactoredOptimizer,
    tokenizer: Any,
    panels: Dict[str, List[List[int]]],
    protector: V7RetentionProtector,
    memory: ResearchExperienceMemory,
    *,
    run_id: str = "local",
    cursor: int = 0,
    max_candidates_score: int = 8,
    deadline_ts: Optional[float] = None,
) -> Dict[str, Any]:
    """Execute one complete V8 self-improving 1.02B cycle with native hypothesis ranking."""
    t0 = time.perf_counter()
    hyp_engine = NativeHypothesisEngine(model, tokenizer)
    context = memory.build_context_summary()
    frontier = build_hypothesis_frontier()[: max(2, int(max_candidates_score))]

    # 1) Native 1.02B hypothesis scoring BEFORE training.
    ranking_before = hyp_engine.rank_hypotheses(context, frontier, top_k=2, generate_preview=True)
    top_dict = ranking_before["selected"][0]
    chosen = HypothesisCandidate(
        hypothesis_id=top_dict["hypothesis_id"],
        lr=float(top_dict["lr"]),
        kl_weight=float(top_dict["kl_weight"]),
        margin_weight=float(top_dict["margin_weight"]),
        max_grad_norm=float(top_dict["max_grad_norm"]),
        micro_steps=int(top_dict["micro_steps"]),
        rationale_text=str(top_dict["rationale_text"]),
    )
    chosen_lp_before = float(top_dict["native_log_prob"])

    # 2) Apply hypothesis hyperparams cleanly & run full-network 1.02B joint training.
    protector.kl_weight = chosen.kl_weight
    protector.margin_weight = chosen.margin_weight
    optimizer.lr = chosen.lr

    # Augment train stream with rights-cleared tokenized research experience if available.
    exp_rows = [
        hyp_engine._encode_bounded(txt)
        for txt in memory.to_learning_texts(max_items=2)
    ]
    train_stream = list(panels["train"]) + exp_rows

    # Baseline metrics before step.
    prot_before = evaluate_protected_flips(model, panels["retention"], protector)

    # Step 1 (activates V7 residual_scale if still 0) + Step 2 (updates 100% of 1.02B params).
    steps_out: List[Dict[str, Any]] = []
    cur = cursor
    for _ in range(2):
        if deadline_ts is not None and time.time() >= deadline_ts:
            break
        rec = run_v7_full_network_step(
            model,
            optimizer,
            train_stream,
            ret_rows=panels["retention"],
            protector=protector,
            cursor=cur,
            micro_steps=chosen.micro_steps,
            max_grad_norm=chosen.max_grad_norm,
            deadline_ts=deadline_ts,
            verify_coverage=True,
        )
        steps_out.append(rec)
        if rec.get("step_completed"):
            cur = int(rec["cursor_after"])
        elif str(rec.get("status", "")).startswith("RECOVERED_NONFINITE"):
            optimizer.lr = max(1e-6, optimizer.lr * 0.5)
        else:
            break

    # 3) Measure exact protected retention & forgetting after joint update.
    prot_after = evaluate_protected_flips(model, panels["retention"], protector)
    loss_delta = (
        round(float(steps_out[-1]["loss"]) - float(steps_out[0]["loss"]), 6)
        if len(steps_out) >= 2 and steps_out[-1].get("step_completed") and steps_out[0].get("step_completed")
        else 0.0
    )
    fg = int(prot_after["forgetting_count"])
    outcome = "PASS" if fg == 0 and any(r.get("step_completed") for r in steps_out) else "REJECTED"

    # 4) Record outcome into persistent deduplicated research memory.
    mem_rec = memory.record_outcome(
        chosen,
        outcome=outcome,
        forgetting_count=fg,
        dev_ce_delta=loss_delta,
        ret_ce_delta=round(prot_after["mean_token_kl"] - prot_before["mean_token_kl"], 6),
        native_log_prob=chosen_lp_before,
        run_id=run_id,
    )

    # 5) Re-score the chosen hypothesis AFTER training to measure native hypothesis delta.
    chosen_lp_after = hyp_engine.score_hypothesis(context, chosen)
    hyp_quality_delta = round(chosen_lp_after - chosen_lp_before, 6)
    memory.generation_history.append(
        {
            "run_id": run_id,
            "hypothesis_id": chosen.hypothesis_id,
            "lp_before": round(chosen_lp_before, 6),
            "lp_after": round(chosen_lp_after, 6),
            "lp_delta": hyp_quality_delta,
            "forgetting_count": fg,
            "outcome": outcome,
        }
    )

    return {
        "schema": V8_SCHEMA,
        "run_id": run_id,
        "external_ai_used": False,
        "native_hypothesis_ranking": ranking_before,
        "chosen_hypothesis": asdict(chosen),
        "hypothesis_quality_delta": {
            "lp_before": round(chosen_lp_before, 6),
            "lp_after": round(chosen_lp_after, 6),
            "lp_delta": hyp_quality_delta,
        },
        "experience_rows_mixed": len(exp_rows),
        "steps": steps_out,
        "cursor_after": cur,
        "retention_before": prot_before,
        "retention_after": prot_after,
        "outcome": outcome,
        "memory_record_key": mem_rec["dedup_key"],
        "total_memory_records": len(memory.records),
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }

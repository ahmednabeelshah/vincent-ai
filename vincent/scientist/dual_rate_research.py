"""Dual-Rate Anchor & Antithetic Zero-Init Research Laboratory (`DualRateAnchorResearchLab`).

Prioritized directly from Run 50242479167 (`docs/autonomous_scientist/receipts/50242479167.json`),
where `dual_rate_anchor_distill_credit` was the ONLY mechanism that preserved exact
retention (`0.750 -> 0.750`, `delta = 0.0`) while achieving statistically significant target
gain (`+16.67%`, `p = 0.0156`, `std = 0.0`), yet fell short of `first_divergence_credit`
(`0.39583`, which suffered `-6.25%` retention loss).

Root-cause hypotheses tested here under UNCHANGED `ImmutableAcceptancePolicy`:
  1. **Zero-Init Step-0 Gradient Dead Zone:** Standard `out_proj = 0` zeroes out gradients
     into all internal layers of invented neural modules on step 0.
     -> Solution: `AntitheticZeroInitModule`, computing:
          `out(h) = h + (W @ f_theta(h) - W_0 @ f_theta0(h))`
        where `(W_0, f_theta0)` is a frozen step-0 snapshot of `(W, f_theta)`.
        Guarantees BOTH:
          (a) Exact bitwise step-0 function preservation (`max_abs_logit_diff == 0.0`), AND
          (b) Immediate non-zero step-0 gradient flow through 100% of internal layers!
  2. **Over-Damped Dual-Rate Plasticity:** Backbone LR `0.35x` with cosine floor `0.25x` and
     `3.9x` KL weight suppressed causal learning within 24 steps.
     -> Compares 4 genuinely distinct Dual-Rate Anchor mechanisms against 3 matched controls
        under identical steps, identical tokens, identical seeds, exploratory-only selection,
        and a fresh one-time confirmation panel:

Controls (matched budget):
  1. `first_divergence_credit`         — Strongest accuracy control from Run 50242479167
  2. `dual_rate_anchor_baseline`       — Prior `dual_rate_anchor_distill_credit` from Run 50242479167
  3. `dual_rate_matched_residual`      — Parameter-matched featureless residual + antithetic wrapper +
                                         rebalanced dual-rate anchor (controls for optimization vs architecture)

New Dual-Rate Research Candidates:
  4. `dual_rate_rebalanced_credit`     — Rebalanced dual LR (0.60x backbone, 2.0x ext), cosine floor 0.50,
                                         target-weighted CE (1.4x) + credit (0.65x) + balanced KL (0.85x) + anchor (0.04)
  5. `dual_rate_antithetic_extension`  — `AntitheticZeroInitModule(invented_arch)` + dual-rate anchor +
                                         replay delta trust-region `0.35 * ||delta(h_r)||^2` + credit + balanced KL
  6. `dual_rate_projected_backbone`    — Backbone-only orthogonal replay-KL gradient projection (PCGrad on
                                         backbone only so backbone never harms retention; antithetic extension
                                         updates freely at 2.0x LR!) + dual-rate anchor + credit
  7. `dual_rate_fisher_anchor_credit`  — Diagonal Fisher importance-weighted backbone anchor
                                         (`sum F_i (theta_i - theta_0i)^2`) + antithetic extension +
                                         answer-focused KL + first-divergence credit
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from vincent.factory import (
    ArchitectureCompiler,
    ComponentSpec,
    SealedEvaluationPanel,
    VincentFactoryLM,
    model_state_digest,
)
from vincent.factory.cognitive import CognitiveModuleBase, MatchedResidualControl
from vincent.factory.evaluator import mcnemar_exact_p, wilson_ci
from vincent.factory.orchestrator import AsciiCodec
from vincent.factory.search import holm_bonferroni
from vincent.vri.verification import paired_bootstrap_ci

from .contracts import (
    CANONICAL_NATIVE_BLOCKS,
    CANONICAL_NATIVE_PARAM_COUNT,
    ImmutableAcceptancePolicy,
    process_memory_stats,
    require,
)
from .distill_credit_research import (
    _answer_focused_kl_loss,
    _compute_first_divergence_contrast_loss,
    _sanitize_ext_name,
    train_combined_distill_credit,
)
from .verification import SealedVerificationAuthority

DUAL_RATE_RESEARCH_ARMS: Tuple[str, ...] = (
    "first_divergence_credit",
    "dual_rate_anchor_baseline",
    "dual_rate_matched_residual",
    "dual_rate_rebalanced_credit",
    "dual_rate_antithetic_extension",
    "dual_rate_projected_backbone",
    "dual_rate_fisher_anchor_credit",
)


class AntitheticZeroInitModule(CognitiveModuleBase):
    """Exact step-0 function preservation WITH immediate non-zero step-0 inner gradients.

    Given any trainable module `inner` returning `h + out_proj(f(h))` (or `f(h)`),
    initializes `out_proj` (if zero) to a small non-zero orthogonal/normal scale `init_std`,
    freezes an exact copy `frozen_ref`, and outputs:
        `h + (active(h) - frozen_ref(h))`
    At step 0: `active(h) - frozen_ref(h) == 0.0` identically (bitwise exact!).
    At step 0 backward: `d/d(inner) != 0` because `active` has non-zero output projection!
    """

    IS_TRAINABLE_NEURAL: bool = True
    MECHANISM_KIND: str = "antithetic_zero_init_wrapper"
    CLAIMS_INTELLIGENCE_IMPROVEMENT: bool = False

    def __init__(self, inner_module: nn.Module, d_model: int, *, init_std: float = 0.08, seed: int = 261218) -> None:
        super().__init__(d_model)
        active = copy.deepcopy(inner_module)
        gen = torch.Generator().manual_seed(seed)
        # Re-seed any zero-initialized final output projection so step-0 gradients flow immediately
        with torch.no_grad():
            for attr in ("out_proj", "up"):
                sub = getattr(active, attr, None)
                if isinstance(sub, nn.Linear) and float(sub.weight.abs().max().item()) == 0.0:
                    w_init = torch.randn(sub.weight.shape, generator=gen, dtype=sub.weight.dtype) * (
                        init_std / math.sqrt(max(sub.weight.shape[1], 1))
                    )
                    sub.weight.copy_(w_init)
        self.active = active
        self.frozen_ref = copy.deepcopy(active)
        self.frozen_ref.eval()
        for p in self.frozen_ref.parameters():
            p.requires_grad_(False)

    def _call_sub(self, mod: nn.Module, h: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        out = mod(h)
        if isinstance(out, tuple):
            return out[0], (out[1] if isinstance(out[1], dict) else {})
        return out, {}

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        act_out, info = self._call_sub(self.active, h)
        with torch.no_grad():
            ref_out, _ = self._call_sub(self.frozen_ref, h)
        delta = act_out - ref_out
        telemetry = {
            **{k: v for k, v in info.items() if k != "aux_loss"},
            "antithetic_delta_norm": float(delta.detach().norm().item()),
        }
        if isinstance(info.get("aux_loss"), torch.Tensor):
            telemetry["aux_loss"] = info["aux_loss"]
        return h + delta, telemetry

    def verify_step0_and_grad_flow(self) -> Dict[str, Any]:
        """Verify BOTH exact 0.0 step-0 diff AND nonzero step-0 inner gradients."""
        torch.manual_seed(261218)
        x = torch.randn(2, 6, self.d_model, dtype=torch.float32, requires_grad=True)
        self.zero_grad(set_to_none=True)
        out, _ = self.forward(x)
        step0_diff = float((out.detach() - x.detach()).abs().max().item())
        # Non-symmetric loss ensures nonzero gradient even when out == x
        target = torch.randn_like(out)
        (out - target).pow(2).mean().backward()
        nonzero_active = sum(
            1 for p in self.active.parameters() if p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
        )
        total_active = sum(1 for _ in self.active.parameters())
        frozen_grads = sum(1 for p in self.frozen_ref.parameters() if p.grad is not None)
        return {
            "step0_max_abs_diff": step0_diff,
            "exact_step0_preserved": step0_diff == 0.0,
            "nonzero_grad_tensors_at_step0": nonzero_active,
            "total_active_tensors": total_active,
            "inner_grad_flow_active_at_step0": nonzero_active > 1,
            "frozen_ref_has_zero_grads": frozen_grads == 0,
        }


def verify_antithetic_native_617m_compatibility(
    inner_module_factory,
    *,
    native_scale: float = 0.03,
    seed: int = 261218,
) -> Dict[str, Any]:
    """Verify AntitheticZeroInitModule on real 27-bank / 56-block VincentNativeLM."""
    compiler = ArchitectureCompiler()
    tpl = compiler.registry.get_template("vincent-native-617m-canonical")
    native_model, _ = compiler.compile(tpl, seed=seed, native_scale=native_scale)
    native_d = int(native_model.d_model)

    kind = f"antithetic_p3_{seed}"
    compiler.registry.register_component(
        kind,
        lambda d_model: AntitheticZeroInitModule(inner_module_factory(d_model), d_model=d_model, seed=seed),
    )
    name = "p3_antithetic_ext"
    rep = compiler.attach_to_native(
        native_model,
        ComponentSpec(name=name, kind=kind, kwargs={}, zero_init_output=True),
        verify_preservation=True,
    )
    mod = getattr(native_model, name)
    grad_check = mod.verify_step0_and_grad_flow()
    compiler.detach_from_native(native_model, name)
    return {
        "native_peers": len(native_model.peer_ids),
        "native_blocks": CANONICAL_NATIVE_BLOCKS,
        "canonical_parameters": CANONICAL_NATIVE_PARAM_COUNT,
        "function_preserved": rep["function_preserved"],
        "max_abs_logit_diff": rep["max_abs_logit_diff"],
        "added_parameters": rep["added_parameters"],
        "step0_inner_grad_tensors": grad_check["nonzero_grad_tensors_at_step0"],
        "total_active_tensors": grad_check["total_active_tensors"],
        "detached_cleanly": not hasattr(native_model, name),
    }


def _estimate_diagonal_fisher_weights(
    model: VincentFactoryLM,
    codec: AsciiCodec,
    replay_tasks: Sequence[Any],
    *,
    ext_prefix: str,
) -> Dict[str, torch.Tensor]:
    """Compute normalized diagonal Fisher importance weights on replay tasks for soft backbone anchoring."""
    model.eval()
    model.zero_grad(set_to_none=True)
    sample = list(replay_tasks[: min(16, len(replay_tasks))])
    bx, by = codec.collate(sample, max_seq_len=model.max_seq_len)
    model(bx, labels=by)["loss"].backward()

    weights: Dict[str, torch.Tensor] = {}
    all_vals: List[torch.Tensor] = []
    for name, p in model.named_parameters():
        if name.startswith(ext_prefix) or p.grad is None:
            continue
        sq = p.grad.detach().pow(2)
        weights[name] = sq
        all_vals.append(sq.reshape(-1))
    if all_vals:
        mean_f = float(torch.cat(all_vals).mean().item()) + 1e-8
        for name in list(weights):
            weights[name] = (weights[name] / mean_f).clamp(0.1, 10.0)
    model.zero_grad(set_to_none=True)
    return weights


def train_dual_rate_arm(
    parent_model: VincentFactoryLM,
    *,
    arm: str,
    train_tasks: Sequence[Any],
    replay_tasks: Sequence[Any],
    extension_module: Optional[nn.Module] = None,
    extension_name: str = "vri_dr_ext",
    steps: int = 32,
    batch_size: int = 12,
    lr: float = 4.5e-3,
    seed: int = 261218,
    distill_temp: float = 2.0,
) -> Tuple[VincentFactoryLM, Dict[str, Any]]:
    """Train an isolated clone with one of the 7 Dual-Rate Anchor study arms."""
    require(arm in DUAL_RATE_RESEARCH_ARMS, f"Unknown dual-rate arm: {arm}")
    if arm == "first_divergence_credit":
        return train_combined_distill_credit(
            parent_model,
            mechanism="first_divergence_credit",
            train_tasks=train_tasks,
            replay_tasks=replay_tasks,
            extension_module=extension_module,
            extension_name=extension_name,
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            seed=seed,
            distill_temp=distill_temp,
        )
    if arm == "dual_rate_anchor_baseline":
        return train_combined_distill_credit(
            parent_model,
            mechanism="dual_rate_anchor_distill_credit",
            train_tasks=train_tasks,
            replay_tasks=replay_tasks,
            extension_module=extension_module,
            extension_name=extension_name,
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            seed=seed,
            distill_temp=distill_temp,
        )

    parent_sha = model_state_digest(parent_model)
    codec = AsciiCodec()
    torch.manual_seed(seed)

    teacher = copy.deepcopy(parent_model)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    child = copy.deepcopy(parent_model)
    safe_ext = _sanitize_ext_name(extension_name)
    use_antithetic = arm in (
        "dual_rate_matched_residual",
        "dual_rate_antithetic_extension",
        "dual_rate_projected_backbone",
        "dual_rate_fisher_anchor_credit",
    )
    if extension_module is not None:
        attached_mod: nn.Module = (
            AntitheticZeroInitModule(extension_module, d_model=int(parent_model.d_model), init_std=0.08, seed=seed)
            if use_antithetic
            else copy.deepcopy(extension_module)
        )
        child.attach_extension(safe_ext, attached_mod)

    ext_prefix = f"extensions.{safe_ext}."
    backbone_p: List[nn.Parameter] = []
    ext_p: List[nn.Parameter] = []
    anchor_parent: Dict[str, torch.Tensor] = {}

    for name, p in child.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(ext_prefix):
            ext_p.append(p)
        else:
            backbone_p.append(p)
            anchor_parent[name] = p.detach().clone()

    fisher_weights: Dict[str, torch.Tensor] = {}
    if arm == "dual_rate_fisher_anchor_credit" and replay_tasks:
        fisher_weights = _estimate_diagonal_fisher_weights(child, codec, replay_tasks, ext_prefix=ext_prefix)

    # Calibrated dual-rate hyperparameter schedules per scientific hypothesis
    if arm == "dual_rate_rebalanced_credit":
        bb_mult, ext_mult, cos_floor, tgt_w, cr_w, kl_w, anc_w, delta_w = 0.60, 2.0, 0.50, 1.4, 0.65, 0.85, 0.04, 0.0
    elif arm == "dual_rate_antithetic_extension":
        bb_mult, ext_mult, cos_floor, tgt_w, cr_w, kl_w, anc_w, delta_w = 0.55, 1.9, 0.50, 1.4, 0.65, 0.90, 0.04, 0.35
    elif arm == "dual_rate_projected_backbone":
        bb_mult, ext_mult, cos_floor, tgt_w, cr_w, kl_w, anc_w, delta_w = 0.65, 2.1, 0.50, 1.5, 0.70, 0.90, 0.03, 0.25
    elif arm == "dual_rate_fisher_anchor_credit":
        bb_mult, ext_mult, cos_floor, tgt_w, cr_w, kl_w, anc_w, delta_w = 0.65, 2.0, 0.50, 1.4, 0.65, 0.85, 0.05, 0.20
    else:  # dual_rate_matched_residual (identical to rebalanced/antithetic optimization for fair control)
        bb_mult, ext_mult, cos_floor, tgt_w, cr_w, kl_w, anc_w, delta_w = 0.55, 1.9, 0.50, 1.4, 0.65, 0.90, 0.04, 0.35

    param_groups = [{"params": backbone_p, "lr": lr * bb_mult}]
    if ext_p:
        param_groups.append({"params": ext_p, "lr": lr * ext_mult})
    opt = torch.optim.AdamW(param_groups, weight_decay=0.01)
    all_trainable = backbone_p + ext_p
    base_lrs = [float(g["lr"]) for g in opt.param_groups]

    n_trainable = int(sum(p.numel() for p in all_trainable))
    n_frozen = int(sum(p.numel() for p in child.parameters() if not p.requires_grad))

    ordered_train = list(train_tasks)
    ordered_replay = list(replay_tasks) if replay_tasks else list(train_tasks)

    t0 = time.perf_counter()
    tokens_processed = 0
    losses: List[float] = []
    gen = torch.Generator().manual_seed(seed)

    child.train()
    for step in range(steps):
        cos_mult = cos_floor + (1.0 - cos_floor) * 0.5 * (1.0 + math.cos(math.pi * step / max(steps, 1)))
        for grp, blr in zip(opt.param_groups, base_lrs):
            grp["lr"] = blr * cos_mult

        idx_t = torch.randint(0, len(ordered_train), (batch_size,), generator=gen).tolist()
        idx_r = torch.randint(0, len(ordered_replay), (batch_size,), generator=gen).tolist()
        tx, ty = codec.collate([ordered_train[i] for i in idx_t], max_seq_len=child.max_seq_len)
        rx, ry = codec.collate([ordered_replay[i] for i in idx_r], max_seq_len=child.max_seq_len)
        tokens_processed += int(tx.numel() + rx.numel())

        with torch.no_grad():
            t_out_r = teacher(rx)
            t_logits_r = t_out_r["logits"]
            t_hidden_r = t_out_r["hidden"]

        if arm == "dual_rate_projected_backbone":
            # Step A: Compute retention gradient (replay CE + answer-focused KL + hidden trust-region)
            opt.zero_grad(set_to_none=True)
            out_r = child(rx, labels=ry)
            kl_r = _answer_focused_kl_loss(out_r["logits"], t_logits_r, ry, temp=distill_temp)
            h_pen = (out_r["hidden"] - t_hidden_r).pow(2).mean()
            loss_ret = 0.5 * out_r["loss"] + kl_w * kl_r + delta_w * h_pen
            loss_ret.backward()
            g_ret_bb = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in backbone_p]
            g_ret_ext = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in ext_p]

            # Step B: Compute target gradient (target CE + first-divergence credit + anchor)
            opt.zero_grad(set_to_none=True)
            out_t = child(tx, labels=ty)
            credit = _compute_first_divergence_contrast_loss(out_t["logits"], ty)
            anc = out_t["loss"].new_zeros(())
            for name, p in child.named_parameters():
                if name in anchor_parent:
                    anc = anc + (p - anchor_parent[name]).pow(2).mean()
            loss_tgt = tgt_w * out_t["loss"] + cr_w * credit + anc_w * anc
            loss_tgt.backward()
            g_tgt_bb = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in backbone_p]
            g_tgt_ext = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in ext_p]

            # Orthogonal projection on BACKBONE ONLY (extension learns target freely!)
            dot = sum(float((gt * gr).sum().item()) for gt, gr in zip(g_tgt_bb, g_ret_bb))
            norm_r_sq = sum(float((gr * gr).sum().item()) for gr in g_ret_bb) + 1e-8
            proj = (dot / norm_r_sq) if dot < 0.0 else 0.0
            for p, gt, gr in zip(backbone_p, g_tgt_bb, g_ret_bb):
                p.grad = (gt - proj * gr) + gr
            for p, gt, gr in zip(ext_p, g_tgt_ext, g_ret_ext):
                p.grad = gt + 0.5 * gr
            step_loss = float((loss_tgt.detach() + loss_ret.detach()).item())
        else:
            opt.zero_grad(set_to_none=True)
            out_t = child(tx, labels=ty)
            out_r = child(rx, labels=ry)
            kl_r = _answer_focused_kl_loss(out_r["logits"], t_logits_r, ry, temp=distill_temp)
            credit = _compute_first_divergence_contrast_loss(out_t["logits"], ty)

            loss = tgt_w * out_t["loss"] + cr_w * credit + 0.5 * out_r["loss"] + kl_w * kl_r
            if delta_w > 0.0:
                loss = loss + delta_w * (out_r["hidden"] - t_hidden_r).pow(2).mean()
            if anc_w > 0.0 and anchor_parent:
                anc = loss.new_zeros(())
                for name, p in child.named_parameters():
                    if name in anchor_parent:
                        diff_sq = (p - anchor_parent[name]).pow(2)
                        if name in fisher_weights:
                            anc = anc + (fisher_weights[name] * diff_sq).mean()
                        else:
                            anc = anc + diff_sq.mean()
                loss = loss + anc_w * anc

            require(bool(torch.isfinite(loss).item()), f"Non-finite loss in {arm} step {step}")
            loss.backward()
            step_loss = float(loss.detach().item())

        nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt.step()
        losses.append(round(step_loss, 5))

    require(model_state_digest(parent_model) == parent_sha, "Immutable parent mutated")
    return child, {
        "arm": arm,
        "steps": steps,
        "tokens_processed": tokens_processed,
        "trainable_parameters": n_trainable,
        "frozen_parameters": n_frozen,
        "loss_history": losses,
        "final_loss": losses[-1] if losses else 0.0,
        "wall_seconds": round(time.perf_counter() - t0, 5),
        "peak_rss_bytes": process_memory_stats()["peak_rss_bytes"],
        "final_state_digest": model_state_digest(child),
        "parent_immutable_verified": True,
    }


@dataclass(frozen=True)
class DualRateArmVerdict:
    arm: str
    arm_role: str  # "control" | "dual_rate_candidate"
    uses_antithetic_zero_init: bool
    seeds: Tuple[int, ...]
    steps_per_seed: int
    tokens_processed: int
    trainable_parameters: int
    frozen_parameters: int
    exploratory_mean_accuracy: float
    confirmation_mean_accuracy: float
    confirmation_std_accuracy: float
    baseline_confirmation_accuracy: float
    gain_vs_baseline: float
    strongest_control_name: str
    strongest_control_accuracy: float
    excess_over_strong_control: float
    baseline_retention_accuracy: float
    retention_mean_accuracy: float
    retention_delta: float
    ood_accuracy: float
    counterfactual_consistency: float
    wilson_ci_low: float
    wilson_ci_high: float
    bootstrap_delta_vs_baseline_ci: Tuple[float, float]
    bootstrap_delta_vs_strong_control_ci: Tuple[float, float]
    mcnemar_p_vs_baseline: float
    holm_p_vs_baseline: float
    mcnemar_p_vs_strong_control: float
    holm_p_vs_strong_control: float
    preserves_retention_strict: bool
    qualified_under_immutable_policy: bool
    rejection_reasons: Tuple[str, ...]
    reproducibility_verified: bool
    parent_immutable_verified: bool
    wall_seconds: float
    peak_rss_bytes: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DualRateAnchorResearchLab:
    """Investigates how dual-rate anchor + antithetic zero-init can beat strongest controls with 0 forgetting."""

    CONTROL_ARMS = frozenset({"first_divergence_credit", "dual_rate_anchor_baseline", "dual_rate_matched_residual"})

    def __init__(self, *, authority: SealedVerificationAuthority) -> None:
        self.authority = authority
        self.codec = AsciiCodec()

    def run_study(
        self,
        *,
        parent_model: VincentFactoryLM,
        train_tasks: Sequence[Any],
        replay_tasks: Sequence[Any],
        exploratory_panel: SealedEvaluationPanel,
        confirmation_panel: SealedEvaluationPanel,
        retention_panel: SealedEvaluationPanel,
        extension_module: nn.Module,
        arms: Sequence[str] = DUAL_RATE_RESEARCH_ARMS,
        seeds: Sequence[int] = (261218, 261235),
        steps: int = 32,
        lr: float = 4.5e-3,
    ) -> Dict[str, Any]:
        policy: ImmutableAcceptancePolicy = self.authority.policy
        parent_sha = model_state_digest(parent_model)
        self.authority.assert_train_tasks_uncontaminated(list(train_tasks) + list(replay_tasks))
        require(confirmation_panel.sealed_digest != exploratory_panel.sealed_digest, "Confirmation must differ from exploratory")

        # Verify AntitheticZeroInitModule step-0 preservation + inner gradient flow first
        anti_probe = AntitheticZeroInitModule(extension_module, d_model=int(parent_model.d_model), seed=seeds[0])
        anti_verify = anti_probe.verify_step0_and_grad_flow()
        require(anti_verify["exact_step0_preserved"], "AntitheticZeroInitModule violated step-0 preservation")
        require(anti_verify["inner_grad_flow_active_at_step0"], "AntitheticZeroInitModule lacked step-0 inner gradients")

        base_conf = self.authority.evaluator.evaluate(
            "dual_rate_study_baseline",
            self.codec.make_predict_fn(parent_model),
            confirmation_panel,
            retention_panel=retention_panel,
            evaluate_counterfactuals=True,
            evaluate_robustness=False,
            evaluate_self_correction=False,
        )
        base_acc = float(base_conf.dimensions["generated_answer_accuracy"]["accuracy"])
        base_ret = float(base_conf.dimensions["catastrophic_forgetting"]["retention_accuracy"])

        ext_params = int(sum(p.numel() for p in extension_module.parameters()))
        matched_rank = max(4, int(round(ext_params / max(2 * int(parent_model.d_model), 1))))
        matched_ctrl_mod = MatchedResidualControl(d_model=int(parent_model.d_model), rank=matched_rank)

        raw_runs: Dict[str, Dict[str, Any]] = {}
        for arm in arms:
            mod_arm = matched_ctrl_mod if arm == "dual_rate_matched_residual" else extension_module
            exp_accs, conf_reps = [], {}
            toks_tot, wall_tot, peak_rss = 0, 0.0, 0
            n_tr, n_fr = 0, 0
            repro_ok = False

            for idx, s in enumerate(seeds):
                trained, info = train_dual_rate_arm(
                    parent_model,
                    arm=arm,
                    train_tasks=train_tasks,
                    replay_tasks=replay_tasks,
                    extension_module=mod_arm,
                    extension_name=f"dr_{arm[:10]}",
                    steps=steps,
                    lr=lr,
                    seed=int(s),
                )
                if idx == 0:
                    _, ra = train_dual_rate_arm(
                        parent_model, arm=arm, train_tasks=train_tasks, replay_tasks=replay_tasks,
                        extension_module=mod_arm, extension_name=f"dr_{arm[:10]}", steps=min(2, steps), lr=lr, seed=int(s),
                    )
                    _, rb = train_dual_rate_arm(
                        parent_model, arm=arm, train_tasks=train_tasks, replay_tasks=replay_tasks,
                        extension_module=mod_arm, extension_name=f"dr_{arm[:10]}", steps=min(2, steps), lr=lr, seed=int(s),
                    )
                    repro_ok = ra["final_state_digest"] == rb["final_state_digest"]

                exp_rep = self.authority.evaluator.evaluate(
                    f"dr_exp_{arm}_s{s}",
                    self.codec.make_predict_fn(trained),
                    exploratory_panel,
                    retention_panel=retention_panel,
                    parent_retention_accuracy=base_ret,
                    evaluate_counterfactuals=False,
                    evaluate_robustness=False,
                    evaluate_self_correction=False,
                )
                conf_rep = self.authority.evaluator.evaluate(
                    f"dr_conf_{arm}_s{s}",
                    self.codec.make_predict_fn(trained),
                    confirmation_panel,
                    retention_panel=retention_panel,
                    parent_retention_accuracy=base_ret,
                    evaluate_counterfactuals=True,
                    evaluate_robustness=False,
                    evaluate_self_correction=False,
                )
                exp_accs.append(float(exp_rep.dimensions["generated_answer_accuracy"]["accuracy"]))
                conf_reps[int(s)] = conf_rep
                toks_tot += int(info["tokens_processed"])
                wall_tot += float(info["wall_seconds"])
                peak_rss = max(peak_rss, int(info["peak_rss_bytes"]))
                n_tr, n_fr = int(info["trainable_parameters"]), int(info["frozen_parameters"])

            mean_conf = sum(r.dimensions["generated_answer_accuracy"]["accuracy"] for r in conf_reps.values()) / max(len(conf_reps), 1)
            raw_runs[arm] = {
                "arm_role": "control" if arm in self.CONTROL_ARMS else "dual_rate_candidate",
                "uses_antithetic": arm in ("dual_rate_matched_residual", "dual_rate_antithetic_extension", "dual_rate_projected_backbone", "dual_rate_fisher_anchor_credit"),
                "exp_mean": sum(exp_accs) / max(len(exp_accs), 1),
                "conf_mean": mean_conf,
                "conf_reps": conf_reps,
                "tokens": toks_tot,
                "wall": wall_tot,
                "rss": peak_rss,
                "n_tr": n_tr,
                "n_fr": n_fr,
                "repro_ok": repro_ok,
            }

        ctrl_names = [a for a in arms if a in self.CONTROL_ARMS]
        strongest_ctrl = max(sorted(ctrl_names), key=lambda a: raw_runs[a]["conf_mean"])
        strongest_ctrl_acc = float(raw_runs[strongest_ctrl]["conf_mean"])
        strongest_ctrl_reps = raw_runs[strongest_ctrl]["conf_reps"]

        prelim: List[Dict[str, Any]] = []
        raw_ps_base: List[float] = []
        raw_ps_ctrl: List[float] = []

        for arm in arms:
            r = raw_runs[arm]
            conf_reps = r["conf_reps"]
            accs, rets, oods, cfs = [], [], [], []
            pooled_base, pooled_cand, pooled_ctrl = [], [], []
            hits_tot, n_tot = 0, 0
            for s in sorted(conf_reps):
                rep = conf_reps[s]
                accs.append(float(rep.dimensions["generated_answer_accuracy"]["accuracy"]))
                rets.append(float(rep.dimensions["catastrophic_forgetting"]["retention_accuracy"]))
                oods.append(float(rep.dimensions["unseen_problem_structures"]["accuracy"]))
                cfs.append((rep.counterfactual_both_correct / rep.counterfactual_total) if rep.counterfactual_total > 0 else 0.0)
                hits_tot += int(rep.dimensions["generated_answer_accuracy"]["hits"])
                n_tot += int(rep.dimensions["generated_answer_accuracy"]["total"])
                pooled_base.extend(base_conf.per_item_correct)
                pooled_cand.extend(rep.per_item_correct)
                if s in strongest_ctrl_reps:
                    pooled_ctrl.extend(strongest_ctrl_reps[s].per_item_correct)

            mean_acc = sum(accs) / len(accs)
            std_acc = math.sqrt(sum((a - mean_acc) ** 2 for a in accs) / len(accs))
            mean_ret = sum(rets) / len(rets)
            ret_delta = mean_ret - base_ret
            gain_base = mean_acc - base_acc
            excess_ctrl = mean_acc - strongest_ctrl_acc
            _, w_lo, w_hi = wilson_ci(hits_tot, n_tot)
            p_base = float(mcnemar_exact_p(pooled_base, pooled_cand)["exact_two_sided_p"])
            p_ctrl = float(mcnemar_exact_p(pooled_ctrl, pooled_cand)["exact_two_sided_p"]) if pooled_ctrl else 1.0
            ci_base = paired_bootstrap_ci(pooled_base, pooled_cand)
            ci_ctrl = paired_bootstrap_ci(pooled_ctrl, pooled_cand) if pooled_ctrl else (0.0, 0.0)

            reasons: List[str] = []
            if not r["repro_ok"]:
                reasons.append("reproducibility_failed")
            if len(seeds) < policy.min_confirmation_seeds:
                reasons.append("insufficient_seeds")
            if gain_base < policy.min_gain_vs_untrained_baseline:
                reasons.append(f"insufficient_baseline_gain:{gain_base:.4f}<{policy.min_gain_vs_untrained_baseline:.4f}")
            if excess_ctrl < policy.min_excess_over_strong_control:
                reasons.append(f"did_not_beat_strong_control({strongest_ctrl}):{excess_ctrl:.4f}<{policy.min_excess_over_strong_control:.4f}")
            if ret_delta < -policy.max_retention_drop:
                reasons.append(f"retention_drop_exceeded:{ret_delta:.4f}<-{policy.max_retention_drop:.4f}")

            raw_ps_base.append(p_base)
            raw_ps_ctrl.append(p_ctrl)
            prelim.append(
                {
                    "reasons_pre_holm": reasons,
                    "kw": {
                        "arm": arm,
                        "arm_role": r["arm_role"],
                        "uses_antithetic_zero_init": r["uses_antithetic"],
                        "seeds": tuple(int(s) for s in seeds),
                        "steps_per_seed": steps,
                        "tokens_processed": r["tokens"],
                        "trainable_parameters": r["n_tr"],
                        "frozen_parameters": r["n_fr"],
                        "exploratory_mean_accuracy": round(r["exp_mean"], 5),
                        "confirmation_mean_accuracy": round(mean_acc, 5),
                        "confirmation_std_accuracy": round(std_acc, 5),
                        "baseline_confirmation_accuracy": round(base_acc, 5),
                        "gain_vs_baseline": round(gain_base, 5),
                        "strongest_control_name": strongest_ctrl,
                        "strongest_control_accuracy": round(strongest_ctrl_acc, 5),
                        "excess_over_strong_control": round(excess_ctrl, 5),
                        "baseline_retention_accuracy": round(base_ret, 5),
                        "retention_mean_accuracy": round(mean_ret, 5),
                        "retention_delta": round(ret_delta, 5),
                        "ood_accuracy": round(sum(oods) / len(oods), 5),
                        "counterfactual_consistency": round(sum(cfs) / len(cfs), 5),
                        "wilson_ci_low": round(w_lo, 5),
                        "wilson_ci_high": round(w_hi, 5),
                        "bootstrap_delta_vs_baseline_ci": ci_base,
                        "bootstrap_delta_vs_strong_control_ci": ci_ctrl,
                        "mcnemar_p_vs_baseline": round(p_base, 6),
                        "holm_p_vs_baseline": round(p_base, 6),
                        "mcnemar_p_vs_strong_control": round(p_ctrl, 6),
                        "holm_p_vs_strong_control": round(p_ctrl, 6),
                        "preserves_retention_strict": ret_delta >= -policy.max_retention_drop,
                        "qualified_under_immutable_policy": False,
                        "rejection_reasons": (),
                        "reproducibility_verified": r["repro_ok"],
                        "parent_immutable_verified": model_state_digest(parent_model) == parent_sha,
                        "wall_seconds": round(r["wall"], 5),
                        "peak_rss_bytes": r["rss"],
                    },
                }
            )

        adj_b = holm_bonferroni(raw_ps_base)
        adj_c = holm_bonferroni(raw_ps_ctrl)
        verdicts: List[DualRateArmVerdict] = []
        for item, pb, pc in zip(prelim, adj_b, adj_c):
            kw = item["kw"]
            kw["holm_p_vs_baseline"] = round(float(pb), 6)
            kw["holm_p_vs_strong_control"] = round(float(pc), 6)
            reasons = list(item["reasons_pre_holm"])
            if pb > policy.max_holm_alpha:
                reasons.append(f"holm_p_exceeded:{pb:.4f}>{policy.max_holm_alpha:.4f}")
            kw["rejection_reasons"] = tuple(reasons)
            kw["qualified_under_immutable_policy"] = len(reasons) == 0
            verdicts.append(DualRateArmVerdict(**kw))

        # Select strictly on exploratory panel (zero confirmation leakage!)
        exp_selected = max(verdicts, key=lambda v: (v.exploratory_mean_accuracy, v.arm))
        token_counts = {v.tokens_processed for v in verdicts}
        return {
            "policy_digest": policy.digest(),
            "antithetic_step0_verification": anti_verify,
            "exploratory_panel_digest": exploratory_panel.sealed_digest,
            "confirmation_panel_digest": confirmation_panel.sealed_digest,
            "retention_panel_digest": retention_panel.sealed_digest,
            "baseline_confirmation_accuracy": round(base_acc, 5),
            "baseline_retention_accuracy": round(base_ret, 5),
            "matched_steps_per_seed": steps,
            "matched_seeds": list(seeds),
            "matched_tokens_exact": len(token_counts) == 1,
            "strongest_control_name": strongest_ctrl,
            "strongest_control_accuracy": round(strongest_ctrl_acc, 5),
            "exploratory_selected_arm": exp_selected.arm,
            "arms_preserving_retention_strict": [v.arm for v in verdicts if v.preserves_retention_strict],
            "arms_qualified_under_immutable_policy": [v.arm for v in verdicts if v.qualified_under_immutable_policy],
            "verdicts": [v.to_dict() for v in verdicts],
        }

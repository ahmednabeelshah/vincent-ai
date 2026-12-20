# Vendored actual implementation. Source: vincent/recursive_adaptive/recursive_core.py @ research/gemini-recursive-adaptive-intelligence (cb52f2e95b755e460a62f68dc552e224d80c8e72).
# Original SHA-256: 653a58d07b14d22588f4c89a4eb0768269ccb0e2c2d8d2f49ad66075ae2c87fa. Import rewrites: none.
"""Shared-Weight Recursive Reasoning Core & Unified Vincent Adapter.

Synthesizes architectural principles from:
  - Tiny Recursive Models (TRM, Jolicoeur-Martineau 2025): shared-weight latent refinement
    with persistent input anchor `x`, deep supervision, and answer-state updates.
  - Hierarchical Reasoning Models (HRM, Wang et al. 2025): dual-timescale recursion
    (fast latent micro-cycles `z_L` + slow outer state `z_H`) with 1-step detached gradient stability.
  - Universal Transformers & ACT: shared-weight depth reuse with step embeddings and adaptive halting.
  - Vincent Antithetic Zero-Init: `act(u) - frozen_ref(u)` achieves exact `0.0` step-0 logit drift
    while preserving immediate non-zero step-0 inner gradients.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .adaptive_compute import (
    AdaptiveComputeController,
    ComputeTelemetry,
    PrefixStateCache,
    ponder_geometric_kl,
)
from .config import RecursiveAdaptiveConfig, require


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class AntitheticSwiGLUBlock(nn.Module):
    """Parameter-efficient SwiGLU residual operator with antithetic zero-init."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, *, init_std: float = 0.08, seed: int = 261219) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.gate = nn.Linear(in_dim, hidden_dim, bias=False)
        self.up = nn.Linear(in_dim, hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, out_dim, bias=False)
        with torch.no_grad():
            s_in = 1.0 / math.sqrt(max(in_dim, 1))
            s_out = init_std / math.sqrt(max(hidden_dim, 1))
            self.gate.weight.copy_(torch.randn(self.gate.weight.shape, generator=gen) * s_in)
            self.up.weight.copy_(torch.randn(self.up.weight.shape, generator=gen) * s_in)
            self.down.weight.copy_(torch.randn(self.down.weight.shape, generator=gen) * s_out)

        self.ref_gate = copy.deepcopy(self.gate)
        self.ref_up = copy.deepcopy(self.up)
        self.ref_down = copy.deepcopy(self.down)
        for p in (*self.ref_gate.parameters(), *self.ref_up.parameters(), *self.ref_down.parameters()):
            p.requires_grad_(False)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        act = self.down(F.silu(self.gate(u)) * self.up(u))
        with torch.no_grad():
            ref = self.ref_down(F.silu(self.ref_gate(u)) * self.ref_up(u))
        return act - ref


class SharedRecursiveReasoner(nn.Module):
    """Shared-weight latent reasoning core supporting TRM & HRM dual-timescale recursion."""

    def __init__(self, d_model: int, config: RecursiveAdaptiveConfig) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.config = config
        r = int(config.bottleneck_rank)

        self.step_embed = nn.Embedding(config.max_steps + 1, self.d_model)
        nn.init.normal_(self.step_embed.weight, mean=0.0, std=0.02)

        self.causal_mix = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=3, groups=self.d_model, bias=False
        )
        with torch.no_grad():
            self.causal_mix.weight.zero_()
            self.causal_mix.weight[:, 0, 2] = 1.0

        self.lat_norm = _RMSNorm(self.d_model)
        self.ans_norm = _RMSNorm(self.d_model)

        in_mult = 3 if config.use_input_injection else 2
        self.lat_in = nn.Linear(in_mult * self.d_model, r, bias=False)
        self.lat_out = nn.Linear(r, self.d_model, bias=False)
        gen = torch.Generator().manual_seed(config.seed)
        with torch.no_grad():
            self.lat_in.weight.copy_(torch.randn(self.lat_in.weight.shape, generator=gen) / math.sqrt(in_mult * self.d_model))
            self.lat_out.weight.copy_(torch.randn(self.lat_out.weight.shape, generator=gen) * (0.05 / math.sqrt(r)))

        if config.use_antithetic_zero_init:
            self.ans_delta = AntitheticSwiGLUBlock(
                2 * self.d_model, r, self.d_model, init_std=config.init_std, seed=config.seed + 7
            )
        else:
            self.ans_delta = nn.Sequential(
                nn.Linear(2 * self.d_model, r, bias=False),
                nn.SiLU(),
                nn.Linear(r, self.d_model, bias=False),
            )
            nn.init.zeros_(self.ans_delta[-1].weight)

        self.anchor_alpha = nn.Parameter(torch.tensor(0.5))

    def _causal_token_mix(self, h: torch.Tensor) -> torch.Tensor:
        ht = h.transpose(1, 2)
        ht = F.pad(ht, (2, 0))
        return self.causal_mix(ht).transpose(1, 2)

    def refine_step(
        self,
        *,
        y: torch.Tensor,
        z: torch.Tensor,
        x_anchor: torch.Tensor,
        step_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cfg = self.config
        n_inner = cfg.inner_cycles if (cfg.use_dual_timescale or cfg.mode == "hrm_dual") else 1
        step_vec = self.step_embed.weight[min(step_idx, cfg.max_steps)].view(1, 1, -1)

        z_cur = z
        for _ in range(n_inner):
            z_mix = self._causal_token_mix(z_cur + step_vec)
            if cfg.use_input_injection:
                fused = torch.cat([z_mix, y, self.anchor_alpha * x_anchor], dim=-1)
            else:
                fused = torch.cat([z_mix, y], dim=-1)
            z_upd = self.lat_out(F.silu(self.lat_in(fused)))
            z_cur = self.lat_norm(z_cur + z_upd)

        ans_in = torch.cat([self.ans_norm(y), z_cur], dim=-1)
        y_next = y + self.ans_delta(ans_in)
        return y_next, z_cur


class RecursiveVincentAdapter(nn.Module):
    """Modular wrapper adding recursive reasoning & adaptive compute to ANY Vincent causal LM."""

    def __init__(self, base_model: nn.Module, config: RecursiveAdaptiveConfig) -> None:
        super().__init__()
        require(
            hasattr(base_model, "d_model") and hasattr(base_model, "vocab_size") and hasattr(base_model, "lm_head"),
            "base_model must expose d_model, vocab_size, and lm_head",
        )
        self.base_model = base_model
        self.config = config
        self.d_model = int(base_model.d_model)
        self.vocab_size = int(base_model.vocab_size)
        self.max_seq_len = int(getattr(base_model, "max_seq_len", 512))

        self.reasoner = SharedRecursiveReasoner(self.d_model, config)
        self.controller = AdaptiveComputeController(self.d_model, config)
        self.prefix_cache = PrefixStateCache(max_entries=256)
        self._weights_version: int = 0

        # uniform_loop always takes _run_shared_backbone_step in forward(),
        # regardless of share_backbone_layers. Keep the gate invariant aligned
        # with that dispatch so direct configs cannot register missing gates.
        if config.mode == "uniform_loop" or config.share_backbone_layers:
            reference = next(base_model.parameters(), None)
            parameter_options = (
                {} if reference is None else
                {"device": reference.device, "dtype": reference.dtype}
            )
            self.backbone_step_gate = nn.Parameter(
                torch.zeros(config.max_steps, **parameter_options)
            )
            self.backbone_anchor_mix = nn.Parameter(
                torch.full((config.max_steps,), 0.25, **parameter_options)
            )
        else:
            self.register_parameter("backbone_step_gate", None)
            self.register_parameter("backbone_anchor_mix", None)

    def notify_weights_updated(self) -> None:
        self._weights_version += 1
        self.prefix_cache.clear()

    def parameter_overhead_report(self) -> Dict[str, Any]:
        base_trainable = sum(p.numel() for p in self.base_model.parameters() if p.requires_grad)
        base_total = sum(p.numel() for p in self.base_model.parameters()) + sum(
            b.numel() for b in self.base_model.buffers() if b.dtype == torch.int8
        )
        adapter_trainable = sum(
            p.numel() for n, p in self.named_parameters() if not n.startswith("base_model.") and p.requires_grad
        )
        adapter_frozen = sum(
            p.numel() for n, p in self.named_parameters() if not n.startswith("base_model.") and not p.requires_grad
        )
        active_tr = int(adapter_trainable) if self.config.enabled else 0
        active_fr = int(adapter_frozen) if self.config.enabled else 0
        return {
            "enabled": bool(self.config.enabled),
            "base_total_elements": int(base_total),
            "base_trainable_params": int(base_trainable),
            "adapter_trainable_params": active_tr,
            "adapter_frozen_ref_params": active_fr,
            "adapter_total_params": active_tr + active_fr,
            "allocated_adapter_params": int(adapter_trainable + adapter_frozen),
            "overhead_pct_of_base_trainable": round(100.0 * active_tr / max(base_trainable, 1), 4),
            "overhead_pct_of_617m": round(100.0 * (active_tr + active_fr) / 617_426_443, 6),
        }

    def _run_base_backbone(
        self,
        input_ids: torch.Tensor,
        *,
        use_cache: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        if use_cache and (not self.training) and self.config.cache_frozen_prefix:
            cached = self.prefix_cache.get(self._weights_version, input_ids)
            if cached is not None:
                logits0 = self.base_model.lm_head(cached)
                return cached, logits0, cached.new_zeros(()), True

        base_out = self.base_model(input_ids)
        h0 = base_out["hidden"]
        logits0 = base_out["logits"]
        aux0 = base_out.get("aux_loss", h0.new_zeros(()))
        if use_cache and (not self.training) and self.config.cache_frozen_prefix:
            self.prefix_cache.put(self._weights_version, input_ids, h0)
        return h0, logits0, aux0, False

    def _run_shared_backbone_step(self, h_cur: torch.Tensor, h0: torch.Tensor, step_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        aux = h_cur.new_zeros(())
        if not hasattr(self.base_model, "layers"):
            return h_cur, aux
        mix = torch.sigmoid(self.backbone_anchor_mix[step_idx - 1])
        h_in = (1.0 - mix) * h_cur + mix * h0
        h_next = h_in
        for layer in self.base_model.layers:
            res = layer(h_next)
            if isinstance(res, tuple):
                h_next = res[0]
                if len(res) > 1 and isinstance(res[1], torch.Tensor):
                    aux = aux + res[1]
            else:
                h_next = res
        if hasattr(self.base_model, "final_norm") and self.base_model.final_norm is not None:
            h_next = self.base_model.final_norm(h_next)
        gate = torch.tanh(self.backbone_step_gate[step_idx - 1])
        return h_cur + gate * (h_next - h_cur), aux

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        labels: Optional[torch.Tensor] = None,
        aux_loss_coef: float = 0.01,
        verifier_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        return_trace: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        cfg = self.config
        if (not cfg.enabled) or cfg.mode == "baseline":
            if labels is not None:
                return self.base_model(input_ids, labels=labels, **kwargs)
            return self.base_model(input_ids, **kwargs)

        h0, logits0, aux_total, cache_hit = self._run_base_backbone(input_ids, use_cache=not self.training)
        bsz = input_ids.shape[0]
        device = input_ids.device

        y_cur = h0
        z_cur = torch.zeros_like(h0)
        step_logits: List[torch.Tensor] = [logits0]
        halt_probs: List[torch.Tensor] = []
        halting_reasons: List[str] = []

        halted = torch.zeros(bsz, dtype=torch.bool, device=device)
        effective_steps = torch.ones(bsz, dtype=torch.float32, device=device)
        cum_halt = torch.zeros(bsz, dtype=torch.float32, device=device)
        final_logits = logits0.clone()
        final_hidden = h0.clone()

        sig1 = self.controller.step_signals(h_curr=h0, h_prev=h0, logits=logits0)
        halt_probs.append(sig1["halt_prob"])
        cum_halt = cum_halt + sig1["halt_prob"]
        last_sig = sig1

        if (not self.training) and cfg.mode == "adaptive_halting":
            v_ok = verifier_fn(logits0) if verifier_fn is not None else None
            m1, r1 = self.controller.should_halt_mask(
                step_idx=1, cum_halt_prob=cum_halt, signals=sig1, verifier_ok=v_ok
            )
            halted = halted | m1
            halting_reasons.append(f"s1:{r1}:{int(m1.sum().item())}/{bsz}")

        steps_executed = 1
        for step_idx in range(2, cfg.max_steps + 1):
            if (not self.training) and cfg.mode == "adaptive_halting" and bool(halted.all().item()):
                break

            active_mask = ~halted
            y_prev = y_cur
            if self.training and cfg.detach_between_steps and step_idx > 2:
                y_in = y_cur.detach()
                z_in = z_cur.detach()
            else:
                y_in = y_cur
                z_in = z_cur

            if cfg.mode == "uniform_loop" or cfg.share_backbone_layers:
                y_next, aux_s = self._run_shared_backbone_step(y_in, h0, step_idx)
                aux_total = aux_total + aux_s
                z_next = z_in
                if cfg.mode != "uniform_loop":
                    y_next, z_next = self.reasoner.refine_step(
                        y=y_next, z=z_next, x_anchor=h0, step_idx=step_idx
                    )
            else:
                y_next, z_next = self.reasoner.refine_step(
                    y=y_in, z=z_in, x_anchor=h0, step_idx=step_idx
                )

            logits_k = self.base_model.lm_head(y_next)
            steps_executed = step_idx
            step_logits.append(logits_k)

            sig_k = self.controller.step_signals(h_curr=y_next, h_prev=y_prev, logits=logits_k)
            halt_probs.append(sig_k["halt_prob"])
            last_sig = sig_k

            if (not self.training) and cfg.mode == "adaptive_halting":
                mask_3d = active_mask.view(bsz, 1, 1)
                final_hidden = torch.where(mask_3d, y_next, final_hidden)
                final_logits = torch.where(mask_3d, logits_k, final_logits)
                effective_steps = effective_steps + active_mask.float()
                cum_halt = cum_halt + active_mask.float() * sig_k["halt_prob"]

                v_ok = verifier_fn(logits_k) if verifier_fn is not None else None
                mk, rk = self.controller.should_halt_mask(
                    step_idx=step_idx, cum_halt_prob=cum_halt, signals=sig_k, verifier_ok=v_ok
                )
                newly_halted = active_mask & mk
                halted = halted | newly_halted
                halting_reasons.append(f"s{step_idx}:{rk}:{int(newly_halted.sum().item())}/{bsz}")
            else:
                final_hidden = y_next
                final_logits = logits_k
                effective_steps = torch.full((bsz,), float(step_idx), device=device)

            y_cur, z_cur = y_next, z_next

        telemetry = ComputeTelemetry(
            steps_executed=steps_executed,
            max_steps=cfg.max_steps,
            mean_effective_steps=round(float(effective_steps.mean().item()), 4),
            min_sample_steps=round(float(effective_steps.min().item()), 4),
            max_sample_steps=round(float(effective_steps.max().item()), 4),
            early_exit_rate=round(float((effective_steps < cfg.max_steps).float().mean().item()), 4),
            compute_saved_ratio=round(1.0 - float(effective_steps.mean().item()) / max(cfg.max_steps, 1), 4),
            mean_final_margin=round(float(last_sig["margin"].mean().item()), 4),
            mean_final_entropy=round(float(last_sig["norm_entropy"].mean().item()), 4),
            mean_final_delta_ratio=round(float(last_sig["delta_ratio"].mean().item()), 5),
            prefix_cache_hit=cache_hit,
            halting_reasons=tuple(halting_reasons),
        )

        out: Dict[str, Any] = {
            "logits": final_logits,
            "hidden": final_hidden,
            "aux_loss": aux_total / max(steps_executed, 1),
            "recursive_telemetry": telemetry.to_dict(),
        }
        if return_trace:
            out["step_logits"] = step_logits
            out["halt_probs"] = halt_probs

        if labels is not None:
            loss_dict = self._compute_recursive_loss(
                step_logits=step_logits,
                halt_probs=halt_probs,
                labels=labels,
                aux_loss=out["aux_loss"],
                aux_loss_coef=aux_loss_coef,
            )
            out.update(loss_dict)
        return out

    def _compute_recursive_loss(
        self,
        *,
        step_logits: List[torch.Tensor],
        halt_probs: List[torch.Tensor],
        labels: torch.Tensor,
        aux_loss: torch.Tensor,
        aux_loss_coef: float,
    ) -> Dict[str, torch.Tensor]:
        cfg = self.config
        shift_labels = labels[:, 1:].contiguous()
        valid_mask = shift_labels.ne(-100)
        require(bool(valid_mask.any().item()), "Batch has zero supervised tokens")

        k_total = len(step_logits)
        step_ces: List[torch.Tensor] = []
        for lg in step_logits:
            ce_k = F.cross_entropy(
                lg[:, :-1, :].reshape(-1, self.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            step_ces.append(ce_k)

        final_ce = step_ces[-1]
        if cfg.deep_supervision and k_total > 1:
            weights = [float(i + 1) for i in range(k_total)]
            w_sum = sum(weights)
            ce_loss = sum((w / w_sum) * c for w, c in zip(weights, step_ces))
        else:
            ce_loss = final_ce

        total_loss = ce_loss + aux_loss_coef * aux_loss

        distill_loss = final_ce.new_zeros(())
        if cfg.self_distill_weight > 0.0 and k_total > 1:
            t = cfg.self_distill_temp
            teacher_probs = F.softmax(step_logits[-1][:, :-1, :].detach()[valid_mask] / t, dim=-1)
            for early_lg in step_logits[:-1]:
                s_logp = F.log_softmax(early_lg[:, :-1, :][valid_mask] / t, dim=-1)
                distill_loss = distill_loss + F.kl_div(s_logp, teacher_probs, reduction="batchmean") * (t * t)
            distill_loss = distill_loss / (k_total - 1)
            total_loss = total_loss + cfg.self_distill_weight * distill_loss

        ponder_loss = final_ce.new_zeros(())
        halt_cal_loss = final_ce.new_zeros(())
        if cfg.mode == "adaptive_halting" and len(halt_probs) >= 1:
            exp_steps, p_kl = ponder_geometric_kl(halt_probs, prior_p=cfg.prior_halt_prob)
            ponder_loss = cfg.ponder_penalty * exp_steps + cfg.ponder_kl_weight * p_kl
            total_loss = total_loss + ponder_loss

            if cfg.halt_calibration_weight > 0.0:
                for lg, hp in zip(step_logits, halt_probs):
                    preds = lg[:, :-1, :].detach().argmax(dim=-1)
                    per_tok_ok = (preds == shift_labels) | (~valid_mask)
                    sample_exact = per_tok_ok.all(dim=-1).float()
                    halt_cal_loss = halt_cal_loss + F.binary_cross_entropy(
                        hp.clamp(1e-5, 1.0 - 1e-5), sample_exact
                    )
                halt_cal_loss = halt_cal_loss / len(halt_probs)
                total_loss = total_loss + cfg.halt_calibration_weight * halt_cal_loss

        return {
            "ce_loss": final_ce,
            "deep_ce_loss": ce_loss,
            "self_distill_loss": distill_loss.detach(),
            "ponder_loss": ponder_loss.detach(),
            "halt_cal_loss": halt_cal_loss.detach(),
            "loss": total_loss,
        }

    @torch.no_grad()
    def generate_greedy(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 24,
        stop_token_id: Optional[int] = None,
    ) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
        self.eval()
        cur = input_ids.clone()
        step_trace: List[Dict[str, Any]] = []
        for _ in range(max_new_tokens):
            if cur.shape[1] >= self.max_seq_len:
                break
            out = self.forward(cur)
            nxt = out["logits"][:, -1, :].argmax(dim=-1, keepdim=True)
            if "recursive_telemetry" in out:
                step_trace.append(out["recursive_telemetry"])
            cur = torch.cat([cur, nxt], dim=1)
            if stop_token_id is not None and int(nxt[0, 0].item()) == stop_token_id:
                break
        return cur[:, input_ids.shape[1] :], step_trace

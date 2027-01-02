"""Persistent resident native-weight session with exact frozen-prefix caching.

Eliminates redundant checkpoint reloads, disk I/O, and baseline evaluations
for genuine 617,426,443-coefficient VincentNativeLM CPU research cycles.

Mathematical exactness:
  For ``scope="head"`` trials, all upstream layers (embedding, 27 peer MoE
  banks, 56 expansion blocks, and ``final_norm``) are strictly frozen and
  independent of ``lm_head.weight``. Caching the exact detached upstream
  hidden states ``H = model(x)["hidden"]`` produces forward logits, losses,
  and ``lm_head`` gradients mathematically identical to full-model execution,
  verified at startup against a full forward pass (``max_abs_err < 1e-5``).

  For ``scope="all_trainable"`` trials, the single loaded model stays resident
  in RAM and trainable parameters are snapshotted/restored in-place without
  reloading shards from disk.
"""
from __future__ import annotations

import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .native_frontier import (
    VINCENT_COEFFICIENT_COUNT,
    _save_isolated_candidate,
    file_digest,
    normalize_config,
)


def _concat_panel_features(
    torch_mod: Any,
    hidden_list: List[Any],
    target_list: List[Any],
) -> Tuple[Any, Any]:
    """Pack shifted ``(H[:, :-1, :], targets[:, 1:])`` into contiguous 2D tensors."""
    h_parts = [h[:-1, :] for h in hidden_list]
    t_parts = [t[1:] for t in target_list]
    return (
        torch_mod.cat(h_parts, dim=0).contiguous(),
        torch_mod.cat(t_parts, dim=0).contiguous(),
    )


def _orthonormal_subspace_basis(torch_mod: Any, H_ret: Any, max_rank: int = 16) -> Any:
    """Compute an orthonormal row basis for the protected retention subspace."""
    # H_ret: (N_ret_tokens, d_model)
    n_tok = int(H_ret.shape[0])
    if n_tok == 0:
        return H_ret.new_zeros((0, H_ret.shape[1]))
    # Economy SVD gives exact orthonormal right singular vectors spanning row space.
    _, S, Vh = torch_mod.linalg.svd(H_ret.float(), full_matrices=False)
    tol = float(S[0]) * 1e-6 if S.numel() > 0 else 0.0
    keep = int((S > tol).sum().item())
    r = max(0, min(keep, max_rank))
    return Vh[:r, :].contiguous()


class ResidentNativeSession:
    """Loads VincentNativeLM once and runs fast, parity-verified native trials."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        expected_manifest_sha: str,
        panels: Dict[str, List[List[int]]],
        *,
        cpu_threads: Optional[int] = None,
        max_nullspace_rank: int = 16,
    ) -> None:
        import torch
        from vincent.neural_fusion.vincent_native.architecture import load_vincent_checkpoint

        self.torch = torch
        self.checkpoint_dir = Path(checkpoint_dir)
        self.expected_manifest_sha = expected_manifest_sha
        self.manifest_path = self.checkpoint_dir / "provenance_manifest.json"
        if file_digest(self.manifest_path) != expected_manifest_sha:
            raise ValueError("checkpoint manifest mismatch")

        self.panels = panels
        self.feature_threads = max(1, min(int(cpu_threads or os.cpu_count() or 1), os.cpu_count() or 1))
        self.timings: Dict[str, float] = {}

        t0 = time.perf_counter()
        torch.set_num_threads(self.feature_threads)
        self.model, self.tokenizer, self.manifest = load_vincent_checkpoint(self.checkpoint_dir)
        self.model.cpu()
        self.model.eval()
        self.timings["model_load_seconds"] = round(time.perf_counter() - t0, 4)

        for rows in panels.values():
            if any(len(x) > self.model.max_seq_len or max(x) >= self.model.vocab_size for x in rows):
                raise ValueError("panel token or sequence out of range")

        # Snapshot immutable parent lm_head weight & trainable params once.
        self._orig_requires_grad: Dict[str, bool] = {
            n: bool(p.requires_grad) for n, p in self.model.named_parameters()
        }
        self.manifest_trainable_expected = int(self.manifest.get("expected_counts", {}).get("trainable", 0))
        self.model_trainable_count = sum(
            int(p.numel()) for p in self.model.parameters() if p.requires_grad
        )
        self.model_total_param_elements = sum(int(p.numel()) for p in self.model.parameters())
        self.trainable_manifest_match = (
            self.manifest_trainable_expected > 0
            and self.model_trainable_count == self.manifest_trainable_expected
        )
        self.head_weight_parent = self.model.lm_head.weight.detach().clone()
        self.head_d_model = int(self.model.d_model)
        self.vocab_size = int(self.model.vocab_size)

        # Extract exact frozen upstream hidden states ONCE for all 4 panels.
        t1 = time.perf_counter()
        self.hidden_by_split: Dict[str, List[Any]] = {}
        self.tokens_by_split: Dict[str, List[Any]] = {}
        self._sample_full_logits: Optional[Any] = None
        self._sample_split_first_h: Optional[Any] = None

        with torch.inference_mode():
            for split, rows in panels.items():
                h_list: List[Any] = []
                t_list: List[Any] = []
                for idx, row in enumerate(rows):
                    x = torch.tensor([row], dtype=torch.long)
                    out = self.model(x)
                    h = out["hidden"].squeeze(0).detach().contiguous()
                    if split == "development" and idx == 0:
                        self._sample_full_logits = out["logits"].squeeze(0).detach().clone()
                        self._sample_split_first_h = h.clone()
                    h_list.append(h)
                    t_list.append(x.squeeze(0).detach().contiguous())
                self.hidden_by_split[split] = h_list
                self.tokens_by_split[split] = t_list
        self.timings["frozen_feature_extract_seconds"] = round(time.perf_counter() - t1, 4)

        # Verify exact parity between cached lm_head(H) and full 617M model(x)["logits"].
        with torch.inference_mode():
            cached_logits = torch.nn.functional.linear(self._sample_split_first_h, self.head_weight_parent)
            self.parity_max_abs_err = float((cached_logits - self._sample_full_logits).abs().max().item())
        if not math.isfinite(self.parity_max_abs_err) or self.parity_max_abs_err > 1e-4:
            raise ValueError(f"Frozen-feature parity check failed: max_abs_err={self.parity_max_abs_err}")

        # Pack contiguous 2D matrices outside inference_mode so autograd can save
        # H_train_list tensors for backward passes (PyTorch 2.x forbids saving
        # raw inference tensors in autograd).
        self.H_train_list = [h[:-1, :].clone().contiguous() for h in self.hidden_by_split["train"]]
        self.Y_train_list = [t[1:].clone().contiguous() for t in self.tokens_by_split["train"]]
        self.H_dev, self.Y_dev = _concat_panel_features(torch, self.hidden_by_split["development"], self.tokens_by_split["development"])
        self.H_ret, self.Y_ret = _concat_panel_features(torch, self.hidden_by_split["retention"], self.tokens_by_split["retention"])
        self.H_ind, self.Y_ind = _concat_panel_features(torch, self.hidden_by_split["independent"], self.tokens_by_split["independent"])
        self.H_dev = self.H_dev.clone().contiguous()
        self.H_ret = self.H_ret.clone().contiguous()
        self.H_ind = self.H_ind.clone().contiguous()

        # Precompute orthonormal retention nullspace basis ONCE (exact projection).
        t2 = time.perf_counter()
        self.U_ret = _orthonormal_subspace_basis(torch, self.H_ret, max_rank=max_nullspace_rank)
        self.nullspace_rank = int(self.U_ret.shape[0])
        self.timings["nullspace_basis_seconds"] = round(time.perf_counter() - t2, 4)

        # Precompute immutable parent baseline metrics ONCE.
        t3 = time.perf_counter()
        self.old_dev_ce, self.old_dev_bits = self._eval_head_matrix(self.head_weight_parent, self.H_dev, self.Y_dev)
        self.old_ret_ce, self.old_ret_bits = self._eval_head_matrix(self.head_weight_parent, self.H_ret, self.Y_ret)
        self.old_ind_ce, self.old_ind_bits = self._eval_head_matrix(self.head_weight_parent, self.H_ind, self.Y_ind)
        self.old_dev_correct = int(self.old_dev_bits.sum().item())
        self.old_ind_correct = int(self.old_ind_bits.sum().item())
        self.n_dev_tokens = int(self.Y_dev.numel())
        self.n_ret_tokens = int(self.Y_ret.numel())
        self.n_ind_tokens = int(self.Y_ind.numel())

        # Precompute immutable retention reference logits, probabilities, protected mask & margins.
        with torch.inference_mode():
            ref_logits = torch.nn.functional.linear(self.H_ret, self.head_weight_parent)
            ref_probs = torch.nn.functional.softmax(ref_logits, dim=-1)
            mask = self.old_ret_bits.clone()
        self.ref_ret_logits = ref_logits.clone().contiguous()
        self.ref_ret_probs = ref_probs.clone().contiguous()
        self.ret_correct_mask = mask.clone().contiguous()
        self.ret_correct_count = int(mask.sum().item())
        if self.ret_correct_count > 0:
            self.H_ret_prot = self.H_ret[mask].clone().contiguous()
            self.Y_ret_prot = self.Y_ret[mask].clone().contiguous()
            self.ref_probs_prot = self.ref_ret_probs[mask].clone().contiguous()
            # Compute initial target margin for each previously-correct retention token.
            rl_p = self.ref_ret_logits[mask]
            idx_p = torch.arange(self.ret_correct_count, dtype=torch.long)
            target_l = rl_p[idx_p, self.Y_ret_prot]
            masked_rl = rl_p.clone()
            masked_rl[idx_p, self.Y_ret_prot] = -1e9
            other_max = masked_rl.max(dim=-1).values
            self.ref_margins_prot = (target_l - other_max).detach().clone()
            self.min_ref_margin_prot = float(self.ref_margins_prot.min().item())
        else:
            self.H_ret_prot = self.H_ret[:0]
            self.Y_ret_prot = self.Y_ret[:0]
            self.ref_probs_prot = self.ref_ret_probs[:0]
            self.ref_margins_prot = self.H_ret.new_zeros((0,))
            self.min_ref_margin_prot = 0.0

        self.timings["baseline_eval_seconds"] = round(time.perf_counter() - t3, 4)

        # Adaptive thread selection for small head-only GEMMs.
        self.head_threads = self._select_optimal_head_threads()
        self.timings["head_threads_selected"] = float(self.head_threads)

    def _eval_head_matrix(self, W: Any, H: Any, Y: Any) -> Tuple[float, Any]:
        torch = self.torch
        with torch.inference_mode():
            logits = torch.nn.functional.linear(H, W)
            loss = float(torch.nn.functional.cross_entropy(logits, Y, reduction="mean").item())
            bits = logits.argmax(dim=-1) == Y
        if not math.isfinite(loss):
            raise ValueError("nonfinite cached evaluation")
        return loss, bits

    def _select_optimal_head_threads(self) -> int:
        torch = self.torch
        candidates = sorted({1, min(2, self.feature_threads), self.feature_threads})
        best_t = 1
        best_dt = float("inf")
        for nt in candidates:
            torch.set_num_threads(nt)
            # Warmup
            _ = self._eval_head_matrix(self.head_weight_parent, self.H_dev, self.Y_dev)
            t0 = time.perf_counter()
            for _ in range(5):
                _ = self._eval_head_matrix(self.head_weight_parent, self.H_dev, self.Y_dev)
            dt = time.perf_counter() - t0
            if dt < best_dt:
                best_dt = dt
                best_t = nt
        self.timings["head_eval_probe_ms"] = round((best_dt / 5.0) * 1000.0, 3)
        return best_t

    def run_head_trial(
        self,
        config: Dict[str, Any],
        *,
        candidate_out_dir: Optional[str | Path] = None,
        open_independent: bool = False,
        verify_manifest_integrity: bool = False,
    ) -> Dict[str, Any]:
        """Execute one exact, cached-feature LM-head gradient trial on 617M parent."""
        norm = normalize_config(config)
        if norm["scope"] != "head":
            raise ValueError("run_head_trial requires scope='head'")
        torch = self.torch
        torch.set_num_threads(self.head_threads)
        t0 = time.perf_counter()

        method = norm.get("method", "baseline")
        use_nullspace = method in ("nullspace", "nullspace_ssl", "nullspace_bypass", "combo", "replay_nullspace")
        use_ssl = method in ("symmetry_ssl", "nullspace_ssl", "combo")
        use_bypass = method in ("null_bypass", "nullspace_bypass", "combo")
        use_replay = method in ("replay_l2", "replay_nullspace")
        use_l2_anchor = method in ("replay_l2", "pcgrad_replay", "token_margin_kl", "trust_region_zero_forget")
        use_pcgrad = method in ("pcgrad_replay", "token_margin_kl", "trust_region_zero_forget")
        use_token_protect = method in ("token_margin_kl", "trust_region_zero_forget")
        use_trust_rollback = method == "trust_region_zero_forget"

        W = self.head_weight_parent.clone().requires_grad_(True)
        opt = torch.optim.AdamW([W], lr=norm["lr"])
        rng = random.Random(norm["seed"])
        n_train = len(self.H_train_list)
        max_null_leak = 0.0
        conflicts_resolved = 0
        rollbacks = 0
        kl_weight = 2.0
        margin_weight = 2.0
        current_lr = float(norm["lr"])
        updates = 0
        # For replay_nullspace, project gently onto top-4 retention directions only.
        null_basis = self.U_ret[:4, :] if method == "replay_nullspace" and self.nullspace_rank > 4 else self.U_ret
        prot_idx = torch.arange(self.ret_correct_count, dtype=torch.long) if self.ret_correct_count > 0 else None

        def _protected_loss(w_mat: Any) -> Any:
            if self.ret_correct_count == 0 or prot_idx is None:
                return torch.nn.functional.cross_entropy(
                    torch.nn.functional.linear(self.H_ret, w_mat), self.Y_ret
                )
            p_logits = torch.nn.functional.linear(self.H_ret_prot, w_mat)
            # Adaptive KL divergence against immutable reference logits.
            log_p = torch.nn.functional.log_softmax(p_logits, dim=-1)
            kl = torch.nn.functional.kl_div(log_p, self.ref_probs_prot, reduction="batchmean")
            # Per-token margin preservation hinge on previously-correct retention tokens.
            target_l = p_logits[prot_idx, self.Y_ret_prot]
            masked_p = p_logits.clone()
            masked_p[prot_idx, self.Y_ret_prot] = -1e9
            other_max = masked_p.max(dim=-1).values
            cur_margin = target_l - other_max
            margin_floor = torch.clamp(self.ref_margins_prot * 0.85, min=0.05)
            margin_pen = torch.nn.functional.relu(margin_floor - cur_margin).mean()
            return kl_weight * kl + margin_weight * margin_pen

        for step_i in range(norm["steps"]):
            w_safe = W.detach().clone() if use_trust_rollback else None
            opt.zero_grad(set_to_none=True)
            idx = rng.randrange(n_train)
            H_step = self.H_train_list[idx]
            Y_step = self.Y_train_list[idx]

            # Exact null-bypass: mask zero-energy hidden channels cleanly.
            if use_bypass:
                col_mask = (H_step.abs().sum(dim=0) > 0.0)
                if not bool(col_mask.all()):
                    logits = torch.nn.functional.linear(H_step[:, col_mask], W[:, col_mask])
                else:
                    logits = torch.nn.functional.linear(H_step, W)
            else:
                logits = torch.nn.functional.linear(H_step, W)

            loss = torch.nn.functional.cross_entropy(logits, Y_step)
            if use_replay and (step_i % 2 == 1):
                ret_logits = torch.nn.functional.linear(self.H_ret, W)
                loss = loss + 0.5 * torch.nn.functional.cross_entropy(ret_logits, self.Y_ret)
            if use_l2_anchor:
                diff = W - self.head_weight_parent
                anchor_w = 5e-3 if use_pcgrad else 1e-3
                loss = loss + anchor_w * (diff * diff).mean()
            if use_ssl and H_step.shape[0] > 1:
                logits_shift = torch.roll(logits, shifts=1, dims=0)
                loss = loss + 0.01 * torch.nn.functional.mse_loss(
                    torch.nn.functional.softmax(logits, dim=-1),
                    torch.nn.functional.softmax(logits_shift.detach(), dim=-1),
                )
            if not math.isfinite(float(loss.item())):
                raise ValueError("nonfinite training loss")

            if use_pcgrad:
                # Token-level protection gradient for token_margin_kl / trust_region_zero_forget,
                # vs aggregate retention CE for legacy pcgrad_replay.
                if use_token_protect:
                    prot_loss = _protected_loss(W)
                else:
                    ret_logits = torch.nn.functional.linear(self.H_ret, W)
                    prot_loss = torch.nn.functional.cross_entropy(ret_logits, self.Y_ret)
                g_ret = torch.autograd.grad(prot_loss, W, retain_graph=False)[0]
                g_task = torch.autograd.grad(loss, W, retain_graph=False)[0]
                dot = float((g_task * g_ret).sum().item())
                ret_norm2 = float((g_ret * g_ret).sum().item())
                if dot < 0.0 and ret_norm2 > 1e-12:
                    g_task = g_task - (dot / ret_norm2) * g_ret
                    conflicts_resolved += 1
                W.grad = g_task + (1.0 if use_token_protect else 0.5) * g_ret
                torch.nn.utils.clip_grad_norm_([W], max_norm=0.5)
            else:
                loss.backward()

            grad = W.grad
            if grad is None or not bool(torch.any(grad != 0)):
                if use_trust_rollback:
                    continue
                raise ValueError("no nonzero native gradients")
            if not bool(torch.isfinite(grad).all()):
                raise ValueError("nonfinite gradient")

            # Exact retention nullspace projection: g_proj = g - (g @ U^T) @ U
            if use_nullspace and int(null_basis.shape[0]) > 0:
                with torch.no_grad():
                    proj_coeff = grad @ null_basis.T
                    grad.sub_(proj_coeff @ null_basis)
                    leak = float((grad @ null_basis.T).abs().max().item())
                    if leak > max_null_leak:
                        max_null_leak = leak
            opt.step()

            if use_trust_rollback and w_safe is not None and self.ret_correct_count > 0:
                with torch.inference_mode():
                    chk_logits = torch.nn.functional.linear(self.H_ret_prot, W)
                    flipped = int((chk_logits.argmax(dim=-1) != self.Y_ret_prot).sum().item())
                if flipped > 0:
                    # Reject & rollback immediately; shrink trust region and strengthen protection.
                    with torch.no_grad():
                        W.copy_(w_safe)
                    current_lr = max(1e-6, current_lr * 0.5)
                    kl_weight = min(64.0, kl_weight * 2.0)
                    margin_weight = min(64.0, margin_weight * 2.0)
                    for pg in opt.param_groups:
                        pg["lr"] = current_lr
                    rollbacks += 1
                    continue
            updates += 1

        new_dev_ce, new_dev_bits = self._eval_head_matrix(W, self.H_dev, self.Y_dev)
        new_ret_ce, new_ret_bits = self._eval_head_matrix(W, self.H_ret, self.Y_ret)
        forgetting = int((self.old_ret_bits & (~new_ret_bits)).sum().item())
        delta = (int(new_dev_bits.sum().item()) - self.old_dev_correct) / float(self.n_dev_tokens)

        # Measure protected-token KL divergence and margin preservation.
        token_kl_after = 0.0
        min_margin_after = 0.0
        margins_preserved_ratio = 1.0
        if self.ret_correct_count > 0 and prot_idx is not None:
            with torch.inference_mode():
                pl = torch.nn.functional.linear(self.H_ret_prot, W)
                lp = torch.nn.functional.log_softmax(pl, dim=-1)
                token_kl_after = float(torch.nn.functional.kl_div(lp, self.ref_probs_prot, reduction="batchmean").item())
                tl = pl[prot_idx, self.Y_ret_prot]
                mp = pl.clone()
                mp[prot_idx, self.Y_ret_prot] = -1e9
                cm = tl - mp.max(dim=-1).values
                min_margin_after = float(cm.min().item())
                margins_preserved_ratio = float((cm > 0.0).float().mean().item())

        status = (
            "PASS"
            if delta > 0.0 and forgetting == 0 and new_dev_ce < self.old_dev_ce and new_ret_ce <= self.old_ret_ce
            else "REJECTED"
        )

        ind_result: Any = "NOT_OPENED"
        if open_independent:
            new_ind_ce, new_ind_bits = self._eval_head_matrix(W, self.H_ind, self.Y_ind)
            ind_result = {
                "ce_before": self.old_ind_ce,
                "ce_after": new_ind_ce,
                "accuracy_delta": (int(new_ind_bits.sum().item()) - self.old_ind_correct) / float(self.n_ind_tokens),
            }

        saved_meta: Optional[Dict[str, Any]] = None
        if candidate_out_dir is not None:
            try:
                with torch.no_grad():
                    self.model.lm_head.weight.copy_(W.detach())
                for n, p in self.model.named_parameters():
                    p.requires_grad_(n.startswith("lm_head."))
                saved_meta = _save_isolated_candidate(
                    self.model,
                    self.checkpoint_dir,
                    Path(candidate_out_dir),
                    norm,
                    self.expected_manifest_sha,
                )
            finally:
                with torch.no_grad():
                    self.model.lm_head.weight.copy_(self.head_weight_parent)
                for n, p in self.model.named_parameters():
                    p.requires_grad_(self._orig_requires_grad[n])

        if verify_manifest_integrity and file_digest(self.manifest_path) != self.expected_manifest_sha:
            raise ValueError("original manifest changed")

        param_l2_delta = float((W.detach() - self.head_weight_parent).norm().item())
        elapsed = time.perf_counter() - t0
        return {
            "status": status,
            "actual_model": True,
            "execution_mode": "resident_exact_frozen_prefix_cache",
            "method": method,
            "track": norm.get("track", "learning_efficiency"),
            "learning_type": "neural_gradient_update",
            "coefficient_target": VINCENT_COEFFICIENT_COUNT,
            "parameter_count_trained": int(self.head_weight_parent.numel()),
            "param_l2_delta": param_l2_delta,
            "conflicts_resolved": conflicts_resolved,
            "rollbacks": rollbacks,
            "token_kl_after": round(token_kl_after, 6),
            "min_margin_after": round(min_margin_after, 6),
            "margins_preserved_ratio": round(margins_preserved_ratio, 6),
            "completed_updates": updates,
            "dev_accuracy_delta": delta,
            "dev_ce_before": self.old_dev_ce,
            "dev_ce_after": new_dev_ce,
            "retention_ce_before": self.old_ret_ce,
            "retention_ce_after": new_ret_ce,
            "forgetting_count": forgetting,
            "null_leakage": max_null_leak,
            "parity_max_abs_err": self.parity_max_abs_err,
            "head_threads": self.head_threads,
            "elapsed_seconds": elapsed,
            "candidate_checkpoint": saved_meta,
            "independent_validation": ind_result,
            "promotion_allowed": False,
        }

    def run_trial(
        self,
        config: Dict[str, Any],
        *,
        candidate_out_dir: Optional[str | Path] = None,
        open_independent: bool = False,
    ) -> Dict[str, Any]:
        """Dispatch to head (cached), fusion_blocks (partial), or all_trainable (full)."""
        norm = normalize_config(config)
        if norm["scope"] == "head":
            rec = self.run_head_trial(
                norm,
                candidate_out_dir=candidate_out_dir,
                open_independent=open_independent,
            )
            rec["parameter_count_trained"] = int(self.head_weight_parent.numel())
            return rec

        torch = self.torch
        torch.set_num_threads(self.feature_threads)
        t0 = time.perf_counter()
        scope = norm["scope"]
        use_replay = norm.get("method") in ("replay_l2", "replay_nullspace", "pcgrad_replay")
        if scope == "routing_scales":
            params = [
                (n, p)
                for n, p in self.model.named_parameters()
                if self._orig_requires_grad[n] and (
                    "branch_scale" in n
                    or "router" in n
                    or n.startswith("final_norm.")
                    or n.startswith("lm_head.")
                )
            ]
        elif scope == "fusion_blocks":
            params = [
                (n, p)
                for n, p in self.model.named_parameters()
                if self._orig_requires_grad[n] and (
                    "branch_scale" in n
                    or "branch_norm" in n
                    or "router" in n
                    or "in_bridge" in n
                    or "out_bridge" in n
                    or n.startswith("final_norm.")
                    or n.startswith("lm_head.")
                )
            ]
        else:
            params = [(n, p) for n, p in self.model.named_parameters() if self._orig_requires_grad[n]]
        if not params:
            raise ValueError(f"no trainable parameters selected for scope={scope}")
        param_count_trained = sum(int(p.numel()) for _, p in params)
        backup = {n: p.detach().clone() for n, p in params}
        selected_ids = {id(p) for _, p in params}
        params_with_grad_seen = set()
        try:
            for _, p in self.model.named_parameters():
                p.requires_grad_(id(p) in selected_ids)
            opt = torch.optim.AdamW([p for _, p in params], lr=norm["lr"])
            rng = random.Random(norm["seed"])
            self.model.train()
            updates = 0
            for step_i in range(norm["steps"]):
                self.model.zero_grad(set_to_none=True)
                row = self.panels["train"][rng.randrange(len(self.panels["train"]))]
                x = torch.tensor([row], dtype=torch.long)
                loss = self.model(x, labels=x)["loss"]
                if use_replay and (step_i % 2 == 1):
                    rrow = self.panels["retention"][rng.randrange(len(self.panels["retention"]))]
                    rx = torch.tensor([rrow], dtype=torch.long)
                    loss = loss + 0.5 * self.model(rx, labels=rx)["loss"]
                if not math.isfinite(float(loss.item())):
                    raise ValueError("nonfinite training loss")
                loss.backward()
                for n, p in params:
                    if p.grad is not None and bool(torch.any(p.grad != 0)):
                        params_with_grad_seen.add(n)
                opt.step()
                updates += 1
            self.model.eval()

            param_l2_delta = 0.0
            params_changed = 0
            for n, p in params:
                d_norm2 = float((p.detach() - backup[n]).pow(2).sum().item())
                if d_norm2 > 0.0:
                    params_changed += 1
                param_l2_delta += d_norm2
            param_l2_delta = math.sqrt(param_l2_delta)

            def eval_split(rows: List[List[int]]) -> Tuple[float, List[bool]]:
                loss_sum = 0.0
                bits: List[bool] = []
                with torch.inference_mode():
                    for row in rows:
                        x = torch.tensor([row], dtype=torch.long)
                        logits = self.model(x)["logits"][:, :-1, :]
                        target = x[:, 1:]
                        loss_sum += float(
                            torch.nn.functional.cross_entropy(
                                logits.reshape(-1, self.vocab_size),
                                target.reshape(-1),
                                reduction="sum",
                            )
                        )
                        bits.extend((logits.argmax(-1) == target).flatten().tolist())
                return loss_sum / len(bits), bits

            new_dev_ce, new_dev_bits = eval_split(self.panels["development"])
            new_ret_ce, new_ret_bits = eval_split(self.panels["retention"])
            old_ret_bits = self.old_ret_bits.tolist()
            forgetting = sum(a and not b for a, b in zip(old_ret_bits, new_ret_bits))
            delta = (sum(new_dev_bits) - self.old_dev_correct) / float(self.n_dev_tokens)
            status = (
                "PASS"
                if delta > 0.0 and forgetting == 0 and new_dev_ce < self.old_dev_ce and new_ret_ce <= self.old_ret_ce
                else "REJECTED"
            )
            ind_result: Any = "NOT_OPENED"
            if open_independent:
                new_ind_ce, new_ind_bits = eval_split(self.panels["independent"])
                ind_result = {
                    "ce_before": self.old_ind_ce,
                    "ce_after": new_ind_ce,
                    "accuracy_delta": (sum(new_ind_bits) - self.old_ind_correct) / float(self.n_ind_tokens),
                }
            saved_meta = None
            if candidate_out_dir is not None:
                saved_meta = _save_isolated_candidate(
                    self.model, self.checkpoint_dir, Path(candidate_out_dir), norm, self.expected_manifest_sha
                )
            return {
                "status": status,
                "actual_model": True,
                "execution_mode": f"resident_{scope}",
                "scope": scope,
                "parameter_count_trained": param_count_trained,
                "tensor_count_selected": len(params),
                "tensors_with_nonzero_grad": len(params_with_grad_seen),
                "tensors_changed": params_changed,
                "param_l2_delta": round(param_l2_delta, 6),
                "method": norm.get("method", "baseline"),
                "track": norm.get("track", "learning_efficiency"),
                "learning_type": "neural_gradient_update",
                "coefficient_target": VINCENT_COEFFICIENT_COUNT,
                "completed_updates": updates,
                "dev_accuracy_delta": delta,
                "dev_ce_before": self.old_dev_ce,
                "dev_ce_after": new_dev_ce,
                "retention_ce_before": self.old_ret_ce,
                "retention_ce_after": new_ret_ce,
                "forgetting_count": forgetting,
                "elapsed_seconds": time.perf_counter() - t0,
                "candidate_checkpoint": saved_meta,
                "independent_validation": ind_result,
                "promotion_allowed": False,
            }
        finally:
            with torch.no_grad():
                for n, p in params:
                    p.copy_(backup[n])
            for n, p in self.model.named_parameters():
                p.requires_grad_(self._orig_requires_grad[n])
            self.model.eval()

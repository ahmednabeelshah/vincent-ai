"""Actual functional contribution verification and cold-start checkpoint checks.

Never equates tensor similarity, SVD energy retention, or lower training loss
with preserved intelligence. Measures real per-peer behavioral impact on
next-token distributions, joint gradient propagation, behavioral uniqueness,
and exact cold-start checkpoint restoration.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch.nn import functional as F

from .architecture import VincentNativeLM, load_vincent_checkpoint, save_vincent_checkpoint
from .tokenizer import VincentNeutralTokenizer


def verify_peer_functional_contributions(
    model: VincentNativeLM,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
) -> Dict[str, Any]:
    """Verify real forward, backward, ablation, and uniqueness behavior per peer."""
    model.train()
    model.zero_grad(set_to_none=True)

    base = model(input_ids, labels=labels)
    loss = base["loss"]
    if not torch.isfinite(loss).item():
        raise ValueError("Non-finite joint forward loss")
    loss.backward()

    core_grad_norms = {
        "embed": float(model.embed.weight.grad.norm().item()) if model.embed.weight.grad is not None else 0.0,
        "lm_head": float(model.lm_head.weight.grad.norm().item()) if model.lm_head.weight.grad is not None else 0.0,
        "routers_min": min(
            float(layer.router.weight.grad.norm().item()) if layer.router.weight.grad is not None else 0.0
            for layer in model.layers
        ),
        "attention_min": min(
            float(layer.attn.q_proj.weight.grad.norm().item()) if layer.attn.q_proj.weight.grad is not None else 0.0
            for layer in model.layers
        ),
    }
    if any(not math.isfinite(v) or v <= 0.0 for v in core_grad_norms.values()):
        raise ValueError(f"Disconnected native core gradient: {core_grad_norms}")

    grad_by_repo: Dict[str, Dict[str, float]] = {}
    for layer_idx, peer in model.iter_peers():
        in_g = float(peer.in_bridge.weight.grad.norm().item()) if peer.in_bridge.weight.grad is not None else 0.0
        out_g = float(peer.out_bridge.weight.grad.norm().item()) if peer.out_bridge.weight.grad is not None else 0.0
        scale_g = float(peer.branch_scale.grad.abs().item()) if peer.branch_scale.grad is not None else 0.0
        if not all(math.isfinite(x) and x > 0.0 for x in (in_g, out_g, scale_g)):
            raise ValueError(f"Zero or non-finite bridge gradient for peer {peer.repo}")
        grad_by_repo[peer.repo] = {
            "layer": layer_idx,
            "in_bridge_grad_norm": in_g,
            "out_bridge_grad_norm": out_g,
            "scale_grad_abs": scale_g,
        }

    model.eval()
    with torch.no_grad():
        full_out = model(input_ids)
        base_logits = full_out["logits"].detach().double()
        base_probs = F.softmax(base_logits, dim=-1)
        base_log_probs = F.log_softmax(base_logits, dim=-1)
        base_top1 = base_logits.argmax(dim=-1)
        routing_weights = full_out["routing_weights"]

        per_peer: List[Dict[str, Any]] = []
        delta_vectors: Dict[str, torch.Tensor] = {}

        for repo in model.peer_ids:
            abl_logits = model(input_ids, omit_peer=repo)["logits"].detach().double()
            abl_log_probs = F.log_softmax(abl_logits, dim=-1)
            kl = float((base_probs * (base_log_probs - abl_log_probs)).sum(dim=-1).mean().item())
            diff = base_logits - abl_logits
            l2_delta = float(torch.linalg.vector_norm(diff).item())
            top1_flip = float((base_top1 != abl_logits.argmax(dim=-1)).float().mean().item())
            if not (math.isfinite(kl) and kl > 0.0 and math.isfinite(l2_delta) and l2_delta > 0.0):
                raise ValueError(f"Peer {repo} has zero functional impact on logits")
            delta_vectors[repo] = diff.reshape(-1)
            per_peer.append(
                {
                    "repo": repo,
                    **grad_by_repo[repo],
                    "routing_mean_weight": routing_weights[repo],
                    "logit_kl_divergence": kl,
                    "logit_l2_delta": l2_delta,
                    "top1_flip_rate": top1_flip,
                    "functional_contribution_verified": True,
                }
            )

        repos = list(model.peer_ids)
        max_cos = -1.0
        max_pair: Optional[List[str]] = None
        collapsed_pairs = 0
        for i in range(len(repos)):
            vi = delta_vectors[repos[i]]
            ni = float(torch.linalg.vector_norm(vi).item())
            for j in range(i + 1, len(repos)):
                vj = delta_vectors[repos[j]]
                nj = float(torch.linalg.vector_norm(vj).item())
                cos = float(torch.dot(vi, vj).item() / max(ni * nj, 1e-12))
                if cos > max_cos:
                    max_cos = cos
                    max_pair = [repos[i], repos[j]]
                if cos >= 0.999999:
                    collapsed_pairs += 1

    model.zero_grad(set_to_none=True)
    return {
        "status": "ALL_PEERS_FUNCTIONALLY_VERIFIED",
        "peer_count_verified": len(per_peer),
        "core_grad_norms": core_grad_norms,
        "min_logit_kl_divergence": min(p["logit_kl_divergence"] for p in per_peer),
        "max_logit_kl_divergence": max(p["logit_kl_divergence"] for p in per_peer),
        "min_logit_l2_delta": min(p["logit_l2_delta"] for p in per_peer),
        "peers_causing_top1_flips": sum(1 for p in per_peer if p["top1_flip_rate"] > 0.0),
        "pairwise_perturbation_max_cosine": max_cos,
        "pairwise_perturbation_max_pair": max_pair,
        "collapsed_duplicate_peer_behaviors": collapsed_pairs,
        "per_peer": per_peer,
        "frontier_intelligence_claimed": False,
    }


def verify_checkpoint_roundtrip(
    model: VincentNativeLM,
    tokenizer: VincentNeutralTokenizer,
    ckpt_dir: Path,
    sample_ids: torch.Tensor,
    *,
    prompt: str = "Calculate net PnL for a trade gaining 15 USDT with 2 USDT fees.",
    extra_provenance: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Save transactional sharded checkpoint, cold-start reload, verify exact parity & generation."""
    model.eval()
    with torch.no_grad():
        expected_logits = model(sample_ids)["logits"].detach()

    manifest = save_vincent_checkpoint(
        model, tokenizer, ckpt_dir, extra_provenance=extra_provenance
    )
    restored, restored_tok, restored_manifest = load_vincent_checkpoint(ckpt_dir)
    restored = restored.to(sample_ids.device)
    restored.eval()
    with torch.no_grad():
        restored_logits = restored(sample_ids)["logits"].detach()

    max_abs_err = float((expected_logits - restored_logits).abs().max().item())
    exact_equal = bool(torch.equal(expected_logits, restored_logits))
    if not exact_equal:
        raise ValueError(f"Cold-start checkpoint reload parity failed: max_abs_err={max_abs_err}")

    gen = restored.generate(restored_tok, prompt, max_new_tokens=24, temperature=0.0)
    if gen["generated_tokens"] < 1:
        raise ValueError("Standalone autoregressive generation emitted zero tokens")

    return {
        "status": "CHECKPOINT_RELOAD_AND_STANDALONE_INFERENCE_VERIFIED",
        "checkpoint_dir": str(ckpt_dir),
        "peer_count": manifest["peer_count"],
        "tensor_count": manifest["tensor_count"],
        "payload_bytes": manifest["payload_bytes"],
        "shard_count": len(manifest["shard_sha256"]),
        "index_sha256": restored_manifest["index_sha256"],
        "config_sha256": restored_manifest["config_sha256"],
        "tokenizer_file_sha256": restored_manifest["tokenizer_file_sha256"],
        "reload_exact_equal": exact_equal,
        "reload_max_abs_error": max_abs_err,
        "standalone_generation_probe": {
            "prompt": prompt,
            "prompt_tokens": gen["prompt_tokens"],
            "generated_tokens": gen["generated_tokens"],
            "generated_text_preview": gen["generated_text"][:160],
        },
    }

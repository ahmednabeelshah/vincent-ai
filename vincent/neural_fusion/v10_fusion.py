"""Vincent V10 functional fusion corrections.

Evidence (docs/research/v10_bottleneck_diagnosis.md) shows three defects in
the V7 to V9B fusion path:

1. Bridges are initialised by ``spectral_bridge_basis``. It maps student
   residual coordinate i onto the i-th singular direction of the source
   weight. Student coordinates carry no relation to source features, so a
   pretrained source expert receives inputs it was never trained on, and its
   stored knowledge is not addressable.
2. Training gives the bridges no room to adapt. V9B used lr 2e-6, gains of
   0.0005 and 4.5x KL to V7, which kept the model identical to V7.
3. Training coverage is two arithmetic templates, and there is no
   supervision of operation identity or operand extraction.

This module implements the corrections in a model-neutral way. Every peer
is treated identically, so no source backbone is privileged.

* ``anchor_bridge``: ridge least-squares bridges fitted on paired anchor
  representations (shared token strings, or paired activations on the same
  inputs). In-bridges map student space to source space; out-bridges map
  source space back to student space.
* ``align_peer_branch``: applies anchor bridges to a
  ``HeterogeneousPeerBranch``-shaped module (``in_bridge`` and
  ``out_bridge`` Linear layers).
* ``ReasoningAuxHeads``: operation-identity and operand-position heads that
  supervise the shared residual stream. They are training-only and are
  dropped at inference.
* ``v10_param_groups``: separate learning rates for bridges and gains versus
  the shared trunk.
* ``v10_loss``: task CE, plus auxiliary CE, plus KL to the parent checkpoint
  computed only on registered replay rows, so retention never suppresses
  learning on new material.
* ``gains_zeroed``: a context manager for causal ablation of fused
  contributions.
"""
from __future__ import annotations

import contextlib
import math
import unicodedata
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "normalize_token_string",
    "shared_token_anchors",
    "anchor_bridge",
    "orthogonal_procrustes",
    "align_peer_branch",
    "ReasoningAuxHeads",
    "v10_param_groups",
    "v10_loss",
    "gains_zeroed",
    "bridge_alignment_report",
]


# ---------------------------------------------------------------------------
# Anchors
# ---------------------------------------------------------------------------

_SPACE_MARKERS = ("▁", "Ġ", "##")


def normalize_token_string(token: str) -> str:
    """Canonical form used to match token strings across tokenizers.

    SentencePiece (U+2581), byte-level BPE (U+0120) and WordPiece (##)
    whitespace markers are removed, Unicode is NFKC-normalised and the result
    is lowercased. Empty results do not match anything.
    """
    t = unicodedata.normalize("NFKC", token)
    for marker in _SPACE_MARKERS:
        if t.startswith(marker):
            t = t[len(marker):]
    return t.strip().lower()


def shared_token_anchors(
    student_vocab: Mapping[str, int],
    source_vocab: Mapping[str, int],
    *,
    min_chars: int = 1,
    exclude: Iterable[str] = (),
) -> List[Tuple[int, int]]:
    """Pairs ``(student_id, source_id)`` whose normalised strings match.

    When several ids normalise to the same string, the lowest id is kept on
    each side, which makes the result deterministic. Strings in ``exclude``
    (for example special tokens) are skipped.
    """
    excluded = {normalize_token_string(x) for x in exclude}

    def index(vocab: Mapping[str, int]) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for tok, i in vocab.items():
            key = normalize_token_string(tok)
            if len(key) < min_chars or key in excluded:
                continue
            if key not in out or i < out[key]:
                out[key] = int(i)
        return out

    s, r = index(student_vocab), index(source_vocab)
    return sorted((s[k], r[k]) for k in s.keys() & r.keys())


# ---------------------------------------------------------------------------
# Bridges
# ---------------------------------------------------------------------------

def anchor_bridge(
    src: torch.Tensor,
    dst: torch.Tensor,
    *,
    ridge: float = 1e-2,
    center: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Ridge least-squares map W with ``dst ~= src @ W``.

    ``src`` is (n, d_in) and ``dst`` is (n, d_out). Returns W (d_in, d_out)
    and fit statistics (training R^2, number of anchors, conditioning). The
    ridge term is scaled by the mean squared singular value of ``src`` so it
    is invariant to activation scale.
    """
    if src.ndim != 2 or dst.ndim != 2 or src.shape[0] != dst.shape[0]:
        raise ValueError("anchor_bridge needs paired 2D anchors")
    if src.shape[0] < 2:
        raise ValueError("anchor_bridge needs at least two anchors")
    x = src.detach().to(torch.float64)
    y = dst.detach().to(torch.float64)
    if center:
        x = x - x.mean(0, keepdim=True)
        y = y - y.mean(0, keepdim=True)
    gram = x.T @ x
    scale = torch.trace(gram) / max(1, gram.shape[0])
    lam = ridge * float(scale) if float(scale) > 0 else ridge
    w = torch.linalg.solve(gram + lam * torch.eye(gram.shape[0], dtype=gram.dtype), x.T @ y)
    resid = y - x @ w
    ss_res = float((resid ** 2).sum())
    ss_tot = float((y ** 2).sum())
    eig = torch.linalg.eigvalsh(gram + lam * torch.eye(gram.shape[0], dtype=gram.dtype))
    stats = {
        "anchors": int(src.shape[0]),
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0,
        "condition": float(eig.max() / eig.min().clamp_min(1e-30)),
        "ridge_effective": lam,
    }
    return w.to(torch.float32), stats


def orthogonal_procrustes(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Semi-orthogonal W (d_in, d_out) minimising ``||src @ W - dst||``.

    This is useful when the bridge must preserve norms (no rescaling of the
    source expert's input distribution).
    """
    if src.ndim != 2 or dst.ndim != 2 or src.shape[0] != dst.shape[0]:
        raise ValueError("orthogonal_procrustes needs paired 2D anchors")
    m = src.detach().to(torch.float64).T @ dst.detach().to(torch.float64)
    u, _, vh = torch.linalg.svd(m, full_matrices=False)
    return (u @ vh).to(torch.float32)


def _rescale_to_unit_rms(w: torch.Tensor, src: torch.Tensor, target_rms: float) -> torch.Tensor:
    out = src.to(torch.float32) @ w
    rms = float(out.pow(2).mean().sqrt())
    return w if rms <= 0 else w * (target_rms / rms)


@torch.no_grad()
def align_peer_branch(
    branch: nn.Module,
    student_anchor: torch.Tensor,
    source_anchor: torch.Tensor,
    *,
    ridge: float = 1e-2,
    match_source_rms: bool = True,
) -> Dict[str, float]:
    """Set ``branch.in_bridge`` and ``branch.out_bridge`` from paired anchors.

    ``student_anchor`` (n, d_model) and ``source_anchor`` (n, d_src) are
    representations of the same anchors (the same token strings or the same
    inputs) in the student and source spaces. ``in_bridge`` is a Linear from
    d_model to d_src, and ``out_bridge`` is a Linear from d_src to d_model.
    Biases, if present, are zeroed. With ``match_source_rms`` the in-bridge
    is rescaled so mapped anchors have the same RMS as genuine source
    anchors, keeping the frozen expert in its trained input range.
    """
    w_in, s_in = anchor_bridge(student_anchor, source_anchor, ridge=ridge)
    if match_source_rms:
        target = float(source_anchor.to(torch.float32).pow(2).mean().sqrt())
        w_in = _rescale_to_unit_rms(w_in, student_anchor, target)
    w_out, s_out = anchor_bridge(source_anchor, student_anchor, ridge=ridge)
    in_bridge, out_bridge = branch.in_bridge, branch.out_bridge
    if tuple(in_bridge.weight.shape) != (w_in.shape[1], w_in.shape[0]):
        raise ValueError("in_bridge shape does not match anchors")
    if tuple(out_bridge.weight.shape) != (w_out.shape[1], w_out.shape[0]):
        raise ValueError("out_bridge shape does not match anchors")
    in_bridge.weight.copy_(w_in.T.to(in_bridge.weight.dtype))
    out_bridge.weight.copy_(w_out.T.to(out_bridge.weight.dtype))
    for lin in (in_bridge, out_bridge):
        if getattr(lin, "bias", None) is not None:
            lin.bias.zero_()
    return {
        "in_r2": s_in["r2"], "out_r2": s_out["r2"], "anchors": s_in["anchors"],
        "in_condition": s_in["condition"], "out_condition": s_out["condition"],
    }


@torch.no_grad()
def bridge_alignment_report(
    in_bridge_weight: torch.Tensor,
    student_anchor: torch.Tensor,
    source_anchor: torch.Tensor,
) -> Dict[str, float]:
    """How well an existing in-bridge maps student anchors onto source anchors.

    Returns mean cosine between mapped and genuine source anchors (centred)
    and the linear-probe R^2 ceiling, so an SVD-energy bridge can be compared
    with an anchor bridge on the same anchors.
    """
    x = student_anchor.to(torch.float32)
    y = source_anchor.to(torch.float32)
    mapped = x @ in_bridge_weight.to(torch.float32).T
    mc = mapped - mapped.mean(0, keepdim=True)
    yc = y - y.mean(0, keepdim=True)
    cos = F.cosine_similarity(mc, yc, dim=-1)
    _, stats = anchor_bridge(x, y)
    return {"mean_cosine": float(cos.mean()), "probe_r2_ceiling": stats["r2"]}


# ---------------------------------------------------------------------------
# Auxiliary reasoning supervision
# ---------------------------------------------------------------------------

class ReasoningAuxHeads(nn.Module):
    """Operation-identity and operand-position heads on the residual stream.

    * ``op_logits`` classifies the operation of the whole prompt from the
      mean-pooled hidden state of the prompt tokens.
    * ``operand_logits`` tags each prompt token as O (not an operand) or as
      operand slot 1..``max_operands``. This teaches the trunk where the
      numbers it must combine are, without giving it the answer.

    The heads are discarded at inference and add no parameters to the
    deployed model.
    """

    def __init__(self, d_model: int, n_ops: int, max_operands: int = 3) -> None:
        super().__init__()
        self.n_ops = int(n_ops)
        self.max_operands = int(max_operands)
        self.op = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, n_ops))
        self.operand = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, max_operands + 1))

    def forward(self, hidden: torch.Tensor, prompt_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        m = prompt_mask.to(hidden.dtype).unsqueeze(-1)
        pooled = (hidden * m).sum(1) / m.sum(1).clamp_min(1.0)
        return {"op_logits": self.op(pooled), "operand_logits": self.operand(hidden)}

    @staticmethod
    def loss(out: Mapping[str, torch.Tensor], op_label: torch.Tensor, operand_tags: torch.Tensor) -> torch.Tensor:
        """``operand_tags`` uses -100 for positions outside the prompt."""
        op = F.cross_entropy(out["op_logits"], op_label)
        tags = out["operand_logits"]
        opd = F.cross_entropy(tags.reshape(-1, tags.shape[-1]), operand_tags.reshape(-1), ignore_index=-100)
        return op + opd


# ---------------------------------------------------------------------------
# Optimisation
# ---------------------------------------------------------------------------

_BRIDGE_KEYS = ("in_bridge", "out_bridge", "branch_scale", "branch_norm", "gains")


def v10_param_groups(
    model: nn.Module,
    *,
    trunk_lr: float,
    bridge_lr: float,
    aux: Optional[nn.Module] = None,
    weight_decay: float = 0.0,
    frozen_substrings: Sequence[str] = ("expert",),
) -> List[Dict[str, object]]:
    """Two learning-rate groups: bridges and gains, then the trunk.

    Parameters whose names contain any of ``frozen_substrings`` (the
    dequantised pretrained source experts by default) get
    ``requires_grad=False`` so pretrained knowledge is preserved and only its
    interface is learned. Auxiliary heads train at the bridge rate.
    """
    bridge, trunk = [], []
    for name, p in model.named_parameters():
        if any(s in name for s in frozen_substrings):
            p.requires_grad_(False)
            continue
        if not p.requires_grad:
            continue
        (bridge if any(k in name for k in _BRIDGE_KEYS) else trunk).append(p)
    groups: List[Dict[str, object]] = []
    if trunk:
        groups.append({"params": trunk, "lr": trunk_lr, "weight_decay": weight_decay, "name": "trunk"})
    if bridge:
        groups.append({"params": bridge, "lr": bridge_lr, "weight_decay": 0.0, "name": "bridges_and_gains"})
    if aux is not None:
        groups.append({"params": list(aux.parameters()), "lr": bridge_lr, "weight_decay": 0.0, "name": "aux_heads"})
    if not groups:
        raise ValueError("No trainable parameters")
    return groups


def v10_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    parent_logits: Optional[torch.Tensor] = None,
    replay_mask: Optional[torch.Tensor] = None,
    aux_loss: Optional[torch.Tensor] = None,
    kl_weight: float = 0.5,
    aux_weight: float = 0.3,
    temperature: float = 2.0,
) -> Dict[str, torch.Tensor]:
    """Task CE + aux CE + KL to the parent on replay rows only.

    ``logits`` is (B, T, V) and ``labels`` (B, T) uses -100 for ignored
    positions. ``replay_mask`` (B,) marks registered replay rows. KL is
    averaged over supervised positions of replay rows. Rows that are new
    curriculum are never pulled toward the parent, which was the V9B failure.
    """
    v = logits.shape[-1]
    ce = F.cross_entropy(logits.reshape(-1, v), labels.reshape(-1), ignore_index=-100)
    total = ce
    out: Dict[str, torch.Tensor] = {"ce": ce.detach()}
    if parent_logits is not None and replay_mask is not None and bool(replay_mask.any()):
        pos = (labels != -100) & replay_mask.unsqueeze(1)
        if bool(pos.any()):
            t = float(temperature)
            p_log = F.log_softmax(parent_logits[pos] / t, -1)
            s_log = F.log_softmax(logits[pos] / t, -1)
            kl = F.kl_div(s_log, p_log, log_target=True, reduction="batchmean") * t * t
            total = total + kl_weight * kl
            out["kl_replay"] = kl.detach()
    if aux_loss is not None:
        total = total + aux_weight * aux_loss
        out["aux"] = aux_loss.detach()
    out["loss"] = total
    return out


@contextlib.contextmanager
def gains_zeroed(modules: Iterable[nn.Module], attr: str = "gain"):
    """Temporarily zero a scalar or tensor gain on each module for ablation."""
    saved = []
    try:
        with torch.no_grad():
            for m in modules:
                g = getattr(m, attr)
                saved.append((m, g.detach().clone()))
                g.zero_()
        yield
    finally:
        with torch.no_grad():
            for m, g in saved:
                getattr(m, attr).copy_(g)


def cosine_lr(step: int, total: int, *, warmup: int, floor: float = 0.1) -> float:
    """Multiplier with linear warmup and cosine decay to ``floor``."""
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

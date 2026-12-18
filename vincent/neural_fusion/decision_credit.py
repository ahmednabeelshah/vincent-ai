"""Native first-divergence credit objective with opt-in retention protection, developmental only.

The actual private diagnostic (run 428409781880058) found no correct top-1 decisions,
despite nonzero signed contrast. This objective tests task-conditioned credit rather
than increasing training volume or selecting banks by gradient magnitude.
Conventional, paired and shuffled arms use identical native CE supervision.

Added `retention_protected_credit_loss` (2026-12-18) integrating Phase 3's verified
retention-preservation contract (answer-focused frozen-teacher KL + replay CE +
first-divergence contrast) for native `VincentNativeLM` / `Unified` compatibility.
No access to acceptance datasets, private source acquisition or execution.
"""
from dataclasses import dataclass

import torch
from torch.nn import functional as F
from experiments.v9b_engine.workload import tensors

ARMS = ("conventional", "paired", "shuffled")


@dataclass(frozen=True)
class DecisionPlan:
    batch: str
    positions: tuple
    targets: tuple
    paired_foils: tuple
    shuffled_foils: tuple
    supervised_tokens: int


@dataclass(frozen=True)
class ReplayAnchorPlan:
    replay_batch: str
    teacher_logits_digest: str
    answer_positions: int
    supervised_tokens: int


def freeze_pairs(ids, labels, *, eos_id, pad_id):
    """Preregister adjacent train-only pairs with first differing *answer* token.

    Rows may have differing prompt lengths but must include the same initial
    answer prefix in each pair. Native labels are unshifted: token at position
    j is predicted by the causal logit at j-1. No EOS or padding target.
    Shuffle the foil multiset across pairs with no true target or true foil
    substitution; refuse a batch when a valid matched control does not exist.
    """
    if (
        ids.ndim != 2
        or labels.shape != ids.shape
        or ids.dtype != torch.long
        or labels.dtype != torch.long
        or len(ids) < 4
        or len(ids) % 2 != 0
        or ids.device.type != "cpu"
        or labels.device.type != "cpu"
    ):
        raise ValueError("paired native CPU batch")
    if type(eos_id) is not int or type(pad_id) is not int or min(eos_id, pad_id) < 0:
        raise ValueError("special token identity")
    rows = []
    for x, y in zip(ids, labels, strict=True):
        kept = torch.nonzero(y.ne(-100), as_tuple=True)[0]
        if len(kept) < 2 or int(kept[0]) <= 0 or int(kept[-1]) - int(kept[0]) + 1 != len(kept):
            raise ValueError("contiguous nonempty answer supervision")
        if not torch.equal(x[kept], y[kept]) or bool((y[kept] < 0).any()):
            raise ValueError("native unshifted label mismatch")
        start = int(kept[0])
        rows.append((start, tuple(int(v) for v in y[kept])))
    positions = []
    targets = []
    foils = []
    for i in range(0, len(rows), 2):
        a, b = rows[i], rows[i + 1]
        if tuple(ids[i, : a[0]].tolist()) == tuple(ids[i + 1, : b[0]].tolist()):
            raise ValueError("duplicate prompt")
        j = next((idx for idx, (xv, yv) in enumerate(zip(a[1], b[1])) if xv != yv), None)
        if j is None or any(v in (eos_id, pad_id) for v in (a[1][j], b[1][j])):
            raise ValueError("no eligible content divergence")
        left, right = a[1][j], b[1][j]
        positions.extend((a[0] + j - 1, b[0] + j - 1))
        targets.extend((left, right))
        foils.extend((right, left))
    n = len(targets)
    shuffled = None
    for offset in range(2, n, 2):
        candidate = foils[offset:] + foils[:offset]
        if all(c not in (a, b) for a, b, c in zip(targets, foils, candidate, strict=True)):
            shuffled = candidate
            break
    if shuffled is None:
        raise ValueError("no matched shuffled foil control")
    return DecisionPlan(
        tensors([("ids", ids), ("labels", labels)]),
        tuple(positions),
        tuple(targets),
        tuple(foils),
        tuple(shuffled),
        int(labels[:, 1:].ne(-100).sum()),
    )


def freeze_replay_anchor(replay_ids, replay_labels, teacher_logits):
    """Freeze a train-only replay batch and its immutable parent teacher logits."""
    if (
        replay_ids.ndim != 2
        or replay_labels.shape != replay_ids.shape
        or replay_ids.dtype != torch.long
        or replay_labels.dtype != torch.long
        or replay_ids.device.type != "cpu"
        or replay_labels.device.type != "cpu"
    ):
        raise ValueError("replay native CPU batch")
    if teacher_logits.ndim != 3 or teacher_logits.shape[:2] != replay_ids.shape or teacher_logits.device.type != "cpu":
        raise ValueError("teacher replay logits shape")
    if not bool(torch.isfinite(teacher_logits).all()):
        raise ValueError("nonfinite teacher logits")
    ans_mask = replay_labels[:, 1:].ne(-100)
    ans_count = int(ans_mask.sum().item())
    if ans_count <= 0:
        raise ValueError("empty replay answer supervision")
    return ReplayAnchorPlan(
        replay_batch=tensors([("replay_ids", replay_ids), ("replay_labels", replay_labels)]),
        teacher_logits_digest=tensors([("teacher_logits", teacher_logits.detach())]),
        answer_positions=ans_count,
        supervised_tokens=ans_count,
    )


def credit_loss(model, ids, labels, plan, arm, *, memory_enabled=False):
    """One native forward, matched CE tokens, same contrast computation per arm."""
    if arm not in ARMS or not isinstance(plan, DecisionPlan) or tensors([("ids", ids), ("labels", labels)]) != plan.batch:
        raise ValueError("unregistered batch or arm")
    if len(ids) != len(plan.positions) or min(plan.positions) < 0 or max(plan.positions) >= ids.shape[1] - 1:
        raise ValueError("causal decision position")
    out = model(ids, labels=labels, memory_enabled=memory_enabled)
    logits = out["logits"]
    if logits.ndim != 3 or logits.shape[:2] != ids.shape:
        raise ValueError("native logits shape")
    other = plan.shuffled_foils if arm == "shuffled" else plan.paired_foils
    if min(plan.targets + other) < 0 or max(plan.targets + other) >= logits.shape[-1]:
        raise ValueError("target outside actual tokenizer")
    idx = torch.arange(len(ids), device=logits.device)
    pos = torch.tensor(plan.positions, device=logits.device)
    target = torch.tensor(plan.targets, device=logits.device)
    foil = torch.tensor(other, device=logits.device)
    if not torch.equal(labels[idx, pos + 1], target):
        raise ValueError("target/logit alignment")
    margin = logits[idx, pos, target] - logits[idx, pos, foil]
    signed = margin.reshape(-1, 2).mean(1)
    contrast = F.softplus(-signed).mean()
    loss = out["loss"] + (0.0 if arm == "conventional" else 0.5) * contrast
    if not bool(torch.isfinite(loss)):
        raise ValueError("nonfinite objective")
    return loss, {
        "ce": out["ce_loss"].detach(),
        "contrast": contrast.detach(),
        "signed_margin": signed.detach(),
        "supervised_tokens": plan.supervised_tokens,
    }


def retention_protected_credit_loss(
    model,
    ids,
    labels,
    plan,
    arm,
    *,
    replay_ids,
    replay_labels,
    teacher_replay_logits,
    replay_plan,
    memory_enabled=False,
    replay_ce_weight=0.5,
    kl_weight=1.5,
    kl_temp=2.0,
):
    """Matched first-divergence credit + frozen-teacher answer-focused KL retention guard."""
    if not isinstance(replay_plan, ReplayAnchorPlan):
        raise ValueError("unregistered replay anchor plan")
    if tensors([("replay_ids", replay_ids), ("replay_labels", replay_labels)]) != replay_plan.replay_batch:
        raise ValueError("replay batch digest mismatch")
    if tensors([("teacher_logits", teacher_replay_logits.detach())]) != replay_plan.teacher_logits_digest:
        raise ValueError("teacher logits digest mismatch")
    if kl_temp <= 0.0 or replay_ce_weight < 0.0 or kl_weight < 0.0:
        raise ValueError("invalid retention hyperparameters")

    base_loss, rec = credit_loss(model, ids, labels, plan, arm, memory_enabled=memory_enabled)
    out_r = model(replay_ids, labels=replay_labels, memory_enabled=memory_enabled)
    s_logits = out_r["logits"]
    if s_logits.shape != teacher_replay_logits.shape:
        raise ValueError("replay logits shape mismatch")

    t_det = teacher_replay_logits.detach()
    kl_all = F.kl_div(
        F.log_softmax(s_logits / kl_temp, dim=-1),
        F.softmax(t_det / kl_temp, dim=-1),
        reduction="batchmean",
    ) * (kl_temp ** 2)
    ans_mask = replay_labels[:, 1:].ne(-100)
    kl_ans = F.kl_div(
        F.log_softmax(s_logits[:, :-1, :][ans_mask] / kl_temp, dim=-1),
        F.softmax(t_det[:, :-1, :][ans_mask] / kl_temp, dim=-1),
        reduction="batchmean",
    ) * (kl_temp ** 2)
    kl_focused = 2.6 * kl_ans + 0.4 * kl_all
    total_loss = base_loss + replay_ce_weight * out_r["loss"] + kl_weight * kl_focused
    if not bool(torch.isfinite(total_loss)):
        raise ValueError("nonfinite retention-protected objective")
    rec["replay_ce"] = out_r["ce_loss"].detach()
    rec["replay_kl_answer"] = kl_ans.detach()
    rec["replay_kl_focused"] = kl_focused.detach()
    rec["total_supervised_tokens"] = plan.supervised_tokens + replay_plan.supervised_tokens
    return total_loss, rec

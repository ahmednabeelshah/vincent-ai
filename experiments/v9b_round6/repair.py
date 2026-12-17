"""Opt-in, training-only repairs for a disposable native FP32 CPU student.

The caller owns scope admission, private custody, immutable parent, data firewall,
checkpointing and evaluation. Discard the working state on ANY failed update.
No decoder changes, external labels, teacher model, or new model parameters.
"""
from collections import defaultdict
import math

import torch
from torch.nn import functional as F

from experiments.v9b_engine.objective import validate
from experiments.v9b_engine.optimizer import Adam
from experiments.v9b_engine.resources import require
from experiments.v9b_round5.learning import layers, margin, rival


ARMS = ("control", "prefix", "head", "credit", "align", "guard", "joint")


def _inputs(model, row):
    require(0 < row.prompt <= row.answer < row.end <= len(row.ids) <= model.max_seq_len,
            "invalid assistant boundaries")
    x = torch.tensor([row.ids], device="cpu")
    labels = x.clone()
    labels[:, :row.prompt] = -100
    validate(model, x, labels)
    return x, labels


def _bank(model, step):
    """Uniform deterministic coverage. Low-probability banks get equal probes."""
    require(type(step) is int and step >= 0, "invalid probe index")
    depth = step % len(model.layers)
    layer = model.layers[depth]
    require(len(model.layers) == 3 and layer.top_k == layer.num_peers == 9,
            "dense V9B routes required")
    index = (step // len(model.layers)) % layer.num_peers
    return layer, depth, index


def _credit(model, x, row, hidden, scores, layer, depth, index, context):
    """Fixed foil, factual minus zeroed bank. Do not renormalize other gates."""
    pos = slice(row.answer-1, row.end-1)
    target = x[0, row.answer:row.end]
    with torch.no_grad():
        omitted = model(x, omit_peer=layer.peer_ids[index])
        actual = scores[0, pos]
        alternate = omitted["logits"][0, pos]
        foil = rival(actual, target)
        effect = margin(actual, target, foil) - margin(alternate, target, foil)
        require(torch.isfinite(effect).all(), "nonfinite omission effect")
        # Require independent target likelihood confirmation for a teacher.
        better = (F.cross_entropy(alternate, target, reduction="none") <
                  F.cross_entropy(actual, target, reduction="none"))
        strength = torch.tanh(effect / 0.1)
        trust = (-strength).clamp_min(0) * better
        teacher = omitted["hidden"][0, pos].detach()

    # Train only the router with this term. The normal CE still reaches all
    # peers. The conditional loss has bounded logit gradient even near p=0.
    logits = layer.router(context)
    rivals = torch.cat([logits[:, :index], logits[:, index+1:]], dim=1)
    odds = logits[:, index] - torch.logsumexp(rivals, dim=1)
    routing = (strength.abs() * F.softplus(-strength.sign() * odds)).mean()
    distance = 1 - F.cosine_similarity(hidden[0, pos], teacher, dim=-1)
    align = (trust * distance).mean()
    require(torch.isfinite(routing + align), "nonfinite auxiliary objective")
    stats = dict(depth=depth, bank=index, tokens=len(target),
                 margin_effect=float(effect.mean()), gate=float(odds.detach().sigmoid().mean()),
                 helpful=int((effect > 0).sum()), harmful=int((effect < 0).sum()),
                 teacher_tokens=int((trust > 0).sum()), distance=float(distance.detach().mean()))
    return routing, align, stats


def _forward(model, x, row, probe):
    """Record detached context only on the first forward, never on recompute."""
    context = []
    hook = None
    if probe is not None:
        layer, _, _ = probe

        def capture(module, inputs):
            context.append(inputs[0][0, row.answer-1:row.end-1].detach().clone())

        hook = layer.router.register_forward_pre_hook(capture)
    try:
        if torch.is_grad_enabled():
            hidden, aux = layers(model, x, (), reference=True)
            scores = model.lm_head(hidden)
        else:
            native = model(x)
            hidden, scores, aux = native["hidden"], native["logits"], None
    finally:
        if hook is not None:
            hook.remove()
    if probe is not None:
        require(len(context) == 1, "router trace incomplete")
        credit = _credit(model, x, row, hidden, scores, *probe, context[0])
    else:
        credit = None
    return hidden, scores, aux, credit


@torch.no_grad()
def causal_credit(model, row, step=0):
    """No change to train/eval mode. No token IDs or texts are returned."""
    require(row.split in ("train", "validation"), "internal diagnostic only")
    x, _ = _inputs(model, row)
    _, _, _, (_, _, stats) = _forward(model, x, row, _bank(model, step))
    return stats


def _first_error(scores, labels):
    """First discrepancy along the reference prefix, including stop tokens."""
    errors = (scores.detach().argmax(-1) != labels) & labels.ne(-100)
    return int(errors.int().argmax()) if bool(errors.any()) else None


def objective(model, row, arm="control", *, step=0):
    """Unshifted assistant labels. Exact Round 4 arithmetic in the base term."""
    require(arm in ARMS and row.split == "train", "unknown arm or foreign split")
    x, labels = _inputs(model, row)
    probe = _bank(model, step) if arm in ("credit", "align", "joint") else None
    h, z, aux, credit = _forward(model, x, row, probe)
    logits, truth = z[0, :-1], labels[0, 1:]
    ce = F.cross_entropy(logits, truth, ignore_index=-100)
    loss = ce + .01 * aux / len(model.layers)
    first = _first_error(logits, truth)
    if first is not None and arm in ("prefix", "head", "joint"):
        chosen = logits[first]
        if arm == "head":
            chosen = model.lm_head(h.detach())[0, first]
        loss = loss + .20 * F.cross_entropy(chosen[None], truth[first:first+1])
    if credit is not None:
        routing, align, _ = credit
        if arm in ("credit", "joint"):
            loss = loss + .05 * routing
        if arm in ("align", "joint"):
            loss = loss + .10 * align
    require(torch.isfinite(loss), "nonfinite objective")
    return loss, dict(ce=float(ce.detach()), prefix_error=first is not None,
                      credit=None if credit is None else credit[2])


def _group(name):
    fields = name.split(".")
    if fields[0] != "layers":
        return fields[0]
    return ".".join(fields[:4 if fields[2] == "peers" else 3])


@torch.no_grad()
def project_displacement(params, before, replay):
    """First-order replay constraint on actual FP32 delta, including decay.

    Keep the unconstrained AdamW moments. On roundoff that leaves a positive
    replay derivative, cancel the group's parameter displacement entirely.
    """
    groups = defaultdict(list)
    for name in params:
        groups[_group(name)].append(name)
    count = reverted = 0
    worst = 0.
    for names in groups.values():
        def derivative():
            return math.fsum(float(torch.dot((params[n] - before[n]).flatten(),
                                             replay[n].flatten())) for n in names)
        dot = derivative()
        require(math.isfinite(dot), "nonfinite displacement")
        if dot <= 0.:
            continue
        count += 1
        square = math.fsum(float(torch.dot(replay[n].flatten(), replay[n].flatten()))
                           for n in names)
        require(math.isfinite(square), "nonfinite replay gradient")
        if square > 1e-30:
            for n in names:
                params[n].add_(replay[n], alpha=-dot / square)
            dot = derivative()
            require(math.isfinite(dot), "nonfinite projection")
        if dot > 0.:
            reverted += 1
            for n in names:
                params[n].copy_(before[n])
        worst = max(worst, derivative())
    require(worst <= 0., "unsafe projected update")
    return dict(projected_groups=count, reverted_groups=reverted, groups=len(groups))


def _bind_optimizer(optimizer, params):
    if isinstance(optimizer, Adam):
        require(optimizer.storage in ("ram", "paged") and 0 < optimizer.lr < 1,
                "expected engine AdamW")
        active = optimizer.params.values()
    else:
        require(isinstance(optimizer, torch.optim.AdamW) and len(optimizer.param_groups) == 1,
                "single group AdamW required")
        group = optimizer.param_groups[0]
        require(0 < group["lr"] < 1 and group["foreach"] is False and group["fused"] is False
                and not group["maximize"] and not group["amsgrad"], "use FP32 reference AdamW")
        active = group["params"]
    require(list(map(id, active)) == list(map(id, params.values())), "optimizer binding")


def update(model, optimizer, current, replay, arm="control", *, step=0, clip=1.0):
    """Accumulate one row at a time, one equally weighted row-mean per example.

    Replay always uses the control objective. A failed update must never be
    checkpointed. The external caller enforces the stage and wall-time limits.
    """
    require(arm in ARMS and type(step) is int and step >= 0 and 0 < clip <= 10
            and torch.is_grad_enabled() and not torch.is_autocast_enabled("cpu"),
            "invalid arm, step, clip or gradient mode")
    require(0 < len(current) <= 256 and 0 < len(replay) <= 256 and
            all(r.split == "train" for r in [*current, *replay]), "training partitions required")
    params = dict(model.named_parameters())
    require(all(p.requires_grad and p.device.type == "cpu" and p.dtype == torch.float32
                for p in params.values()), "dense FP32 CPU student required")
    _bind_optimizer(optimizer, params)
    model.train()
    model.zero_grad(set_to_none=True)
    total = len(current) + len(replay)
    guard = arm in ("guard", "joint")
    losses, probes = [], []
    errors = 0

    def accumulate(row, recipe, tick):
        nonlocal errors
        loss, stats = objective(model, row, recipe, step=tick)
        (loss / total).backward()
        losses.append(float(loss.detach()))
        errors += int(stats["prefix_error"])
        if stats["credit"] is not None:
            probes.append(stats["credit"])
        return stats["ce"]

    replay_ce = [accumulate(row, "control", step) for row in replay]
    require(all(p.grad is not None for p in params.values()), "missing replay gradients")
    if guard:
        anchor = {n: p.grad.clone() for n, p in params.items()}
    current_ce = [accumulate(row, arm, step * len(current) + i) for i, row in enumerate(current)]
    norm = torch.nn.utils.clip_grad_norm_(list(params.values()), clip, foreach=False,
                                          error_if_nonfinite=True)
    if guard:
        before = {n: p.detach().clone() for n, p in params.items()}
    if isinstance(optimizer, Adam):
        optimizer.step(list(params))
        states = (tensor for _, tensor in optimizer.items())
    else:
        optimizer.step()
        states = (tensor for state in optimizer.state.values() for tensor in state.values()
                  if torch.is_tensor(tensor))
    require(all(torch.isfinite(t).all() for t in states), "nonfinite optimizer state")
    projection = project_displacement(params, before, anchor) if guard else None
    require(all(torch.isfinite(p).all() for p in params.values()), "nonfinite student")
    model.zero_grad(set_to_none=True)
    return dict(arm=arm, step=step+1, rows=total, loss=math.fsum(losses)/total,
                ce=math.fsum(current_ce)/len(current), replay_ce=math.fsum(replay_ce)/len(replay),
                prefix_error_rows=errors, norm=float(norm), projection=projection, probes=probes)

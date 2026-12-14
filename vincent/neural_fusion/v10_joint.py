"""V10 joint training for the real 27-peer ``VincentNativeLM`` (GPU runner helper).

Differences from ``v9_retention.train_joint``, each tied to measured evidence:

* Two learning-rate groups (``v10_fusion.v10_param_groups``): bridges, branch
  scales, branch norms and expansion gains train at ``bridge_lr`` (default
  3e-4); the shared trunk trains at ``trunk_lr`` (default 2e-5). V9B used a
  single 2e-6 rate, which left bridges unchanged (loss 2.419 to 2.428).
* Retention: KL to the parent (V7 or V9B, which are identical on the panel)
  is computed only on registered replay rows, at weight 0.5. V9B applied 4x
  KL to every row, including new reasoning rows, which cancelled learning.
* Coverage: rows come from ``v10_curriculum.training_curriculum`` (11
  operation types, many phrasings, multistep traces) instead of two
  templates.
* Auxiliary heads (``ReasoningAuxHeads``) supervise operation identity and
  operand positions on the final hidden state. They are discarded after
  training and add nothing to the saved model.
* Routing telemetry: mean router entropy and the largest peer weight are
  logged so routing collapse or dilution is measured, not assumed.

The pretrained source experts stay frozen (they are int8 buffers), so
knowledge is preserved and only its interface is learned. No API call, no
external inference and no privileged backbone are involved.
"""
from __future__ import annotations

import math
import time
from collections import Counter
from typing import Dict, List, Sequence

import torch
import torch.nn.functional as F

from .v10_fusion import ReasoningAuxHeads, cosine_lr, v10_loss, v10_param_groups


def encode_curriculum_row(tok, row, max_len: int):
    """Encode a chat row; return ids, labels (assistant only) and operand tags.

    Operand tags mark prompt tokens that overlap an operand span (1-based
    slot index), 0 for other prompt tokens and -100 elsewhere. Token offsets
    are recovered by encoding growing prefixes of the prompt, so no tokenizer
    internals are assumed.
    """
    prompt = row["messages"][0]["content"]
    rendered_prompt = tok.render_chat([row["messages"][0]], add_generation_prompt=True)
    full = tok.render_chat(row["messages"])
    p_ids = tok.encode(rendered_prompt)
    ids = tok.encode(full)
    if ids[:len(p_ids)] != p_ids:
        raise ValueError("Prompt prefix not stable under tokenization")
    if len(ids) > max_len:
        raise ValueError("Curriculum row exceeds context")
    labels = [-100] * len(p_ids) + ids[len(p_ids):]
    head = rendered_prompt[:rendered_prompt.index(prompt)]
    base = len(tok.encode(head))
    tags = [-100] * len(ids)
    # Character end offset of each prompt token, from prefix encodings.
    prev = base
    pos = 0
    ends = []
    for c in range(1, len(prompt) + 1):
        n = len(tok.encode(head + prompt[:c]))
        while prev < n:
            ends.append(c)
            prev += 1
        pos = c
    for j, end in enumerate(ends):
        i = base + j
        if i >= len(p_ids):
            break
        start = ends[j - 1] if j > 0 else 0
        tag = 0
        for slot, (s, e) in enumerate(row["operand_spans"][:3], start=1):
            if start < e and end > s:
                tag = slot
                break
        tags[i] = tag
    return ids, labels, tags


def _collate(rows: Sequence[Dict], pad_id: int, device):
    n = max(len(r["input_ids"]) for r in rows)
    x = torch.full((len(rows), n), pad_id, dtype=torch.long)
    y = torch.full((len(rows), n), -100, dtype=torch.long)
    t = torch.full((len(rows), n), -100, dtype=torch.long)
    for i, r in enumerate(rows):
        k = len(r["input_ids"])
        x[i, :k] = torch.tensor(r["input_ids"])
        y[i, :k] = torch.tensor(r["labels"])
        if "tags" in r:
            t[i, :k] = torch.tensor(r["tags"])
    return x.to(device), y.to(device), t.to(device)


def router_entropy(model, x) -> Dict[str, float]:
    """Mean normalised router entropy and max mean peer weight per layer."""
    stats = []
    h = model.embed(x)
    with torch.no_grad():
        for layer in model.layers:
            hh = h + layer.attn(layer.attn_norm(h))
            logits = layer.router(layer.moe_norm(hh))
            p = F.softmax(logits.float(), -1)
            ent = -(p * p.clamp_min(1e-12).log()).sum(-1).mean() / math.log(p.shape[-1])
            stats.append((float(ent), float(p.mean((0, 1)).max())))
            h, _, _ = layer(h)
    return {"mean_normalized_entropy": sum(s[0] for s in stats) / len(stats),
            "max_mean_peer_weight": max(s[1] for s in stats), "layers": len(stats)}


def train_v10_joint(model, parent, tok, replay_rows: List[Dict], curriculum_rows: List[Dict], *,
                    steps: int = 1024, replay_per_step: int = 2, curriculum_per_step: int = 6,
                    trunk_lr: float = 2e-5, bridge_lr: float = 3e-4, kl_weight: float = 0.5,
                    aux_weight: float = 0.3, seed: int = 261232, resume_store=None, budget=None, checkpoint_every: int = 64, stop_after_step: int | None = None) -> Dict[str, object]:
    """Joint V10 optimisation. Rows must already carry ``input_ids`` and ``labels``.

    Curriculum rows also carry ``tags`` and ``op``. Replay rows are the
    registered trading replay, the only rows pulled toward ``parent``.
    """
    if stop_after_step is not None and (type(stop_after_step) is not int or not 1 <= stop_after_step <= steps or resume_store is None):
        raise ValueError("Bounded training slice requires a valid stop and recovery store")
    if not replay_rows or not curriculum_rows:
        raise ValueError("Replay and curriculum rows are both required")
    device = next(model.parameters()).device
    parent.eval().requires_grad_(False)
    aux = ReasoningAuxHeads(model.d_model if hasattr(model, "d_model") else model.embed.embedding_dim,
                            n_ops=1 + max(r["op"] for r in curriculum_rows), max_operands=3).to(device)
    groups = v10_param_groups(model, trunk_lr=trunk_lr, bridge_lr=bridge_lr, aux=aux, frozen_substrings=())
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    base = [g["lr"] for g in opt.param_groups]
    params = [p for g in opt.param_groups for p in g["params"]]
    g = torch.Generator().manual_seed(seed)
    history, sources = [], Counter()
    model.train()
    t0 = time.monotonic()
    probe_x = None
    start_step = 0
    elapsed_prior = 0.0
    if resume_store is not None:
        if not 1 <= checkpoint_every <= 1024:
            raise ValueError("Invalid checkpoint interval")
        from .v10_resume import digest
        identity = digest(dict(replay=replay_rows, curriculum=curriculum_rows, steps=steps,
            replay_per_step=replay_per_step,curriculum_per_step=curriculum_per_step,
            trunk_lr=trunk_lr,bridge_lr=bridge_lr,kl_weight=kl_weight,aux_weight=aux_weight,seed=seed))
        state = resume_store.latest_step()
        if state is not None:
            if state["training_identity"] != identity or not 0 < state["next_step"] <= steps:
                raise ValueError("Training resume identity mismatch")
            named = dict(model.named_parameters())
            if set(state["parameters"]) != {n for n,p in named.items() if p.requires_grad}:
                raise ValueError("Training resume parameter coverage")
            with torch.no_grad():
                for n, p in state["parameters"].items():
                    named[n].copy_(p)
            aux.load_state_dict(state["aux"], strict=True)
            opt.load_state_dict(state["optimizer"])
            g.set_state(state["generator"])
            torch.set_rng_state(state["cpu_rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(state["cuda_rng"], device=device)
            history, sources = state["history"], Counter(state["sources"])
            probe_x = state["probe_x"].to(device)
            start_step, elapsed_prior = state["next_step"], state["seconds"]
            if len(history) != start_step:
                raise ValueError("Training resume history mismatch")
    last_saved = start_step

    def save_progress(next_step):
        nonlocal last_saved
        if resume_store is None or next_step == last_saved:
            return
        resume_store.save_step(next_step, dict(next_step=next_step, training_identity=identity,
            parameters={n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},
            aux=aux.state_dict(), optimizer=opt.state_dict(), generator=g.get_state(),
            cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(device) if device.type=="cuda" else None,
            history=history,sources=dict(sources),probe_x=probe_x.cpu(),
            seconds=elapsed_prior+time.monotonic()-t0))
        last_saved = next_step
        print("V10_TRAIN_CHECKPOINT",next_step,flush=True)

    if stop_after_step is not None and start_step > stop_after_step:
        raise ValueError("Recovery state exceeds reviewed slice")
    for step in range(start_step, steps):
        if (stop_after_step is not None and step >= stop_after_step) or (budget is not None and budget.remaining() <= 240):
            save_progress(step)
            model.eval()
            return {"complete":False,"steps":step,"target_steps":steps,"seconds":elapsed_prior+time.monotonic()-t0}
        mult = cosine_lr(step, steps, warmup=max(1, steps // 32))
        for pg, b in zip(opt.param_groups, base):
            pg["lr"] = b * mult
        ri = torch.randint(len(replay_rows), (replay_per_step,), generator=g).tolist()
        ci = torch.randint(len(curriculum_rows), (curriculum_per_step,), generator=g).tolist()
        rows = [replay_rows[i] for i in ri] + [curriculum_rows[i] for i in ci]
        sources.update(r.get("source_kind", "registered_replay") for r in rows[:replay_per_step])
        x, y, tags = _collate(rows, tok.pad_token_id, device)
        if probe_x is None:
            probe_x = x[:4].detach()
        replay_mask = torch.zeros(len(rows), dtype=torch.bool, device=device)
        replay_mask[:replay_per_step] = True
        out = model(x)
        with torch.no_grad():
            parent_logits = parent(x[:replay_per_step])["logits"]
        full_parent = torch.zeros_like(out["logits"])
        full_parent[:replay_per_step] = parent_logits.to(full_parent.dtype)
        shifted = y.clone()
        shifted[:, :-1] = y[:, 1:]
        shifted[:, -1] = -100
        cur = slice(replay_per_step, None)
        aux_out = aux(out["hidden"][cur].float(), tags[cur] != -100)
        op = torch.tensor([r["op"] for r in rows[replay_per_step:]], device=device)
        aux_l = ReasoningAuxHeads.loss(aux_out, op, tags[cur])
        parts = v10_loss(out["logits"], shifted, parent_logits=full_parent, replay_mask=replay_mask,
                         aux_loss=aux_l, kl_weight=kl_weight, aux_weight=aux_weight)
        loss = parts["loss"] + 0.01 * out["aux_loss"]
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite V10 objective")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        history.append({k: float(v.detach()) for k, v in parts.items()})
        if resume_store is not None and ((step+1) % checkpoint_every == 0 or step+1 == steps):
            save_progress(step+1)
    model.eval()
    seconds = elapsed_prior + time.monotonic() - t0
    first = history[: max(1, steps // 16)]
    last = history[-max(1, steps // 16):]
    mean = lambda hs, k: sum(h.get(k, 0.0) for h in hs) / len(hs)  # noqa: E731
    return {
        "complete": True, "steps": steps, "presentations": steps * (replay_per_step + curriculum_per_step),
        "replay_presentations": steps * replay_per_step, "curriculum_presentations": steps * curriculum_per_step,
        "trunk_lr": trunk_lr, "bridge_lr": bridge_lr, "kl_weight": kl_weight, "aux_weight": aux_weight,
        "first_window": {k: mean(first, k) for k in ("loss", "ce", "kl_replay", "aux")},
        "last_window": {k: mean(last, k) for k in ("loss", "ce", "kl_replay", "aux")},
        "router": router_entropy(model, probe_x),
        "param_groups": {pg["name"]: sum(p.numel() for p in pg["params"]) for pg in groups},
        "registered_sources": dict(sources), "seconds": seconds,
    }

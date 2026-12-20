"""Synthetic-only, greedy, model-verified block decode research.

Layer weights are read once per proposed block, but every token's arithmetic
uses the original one-token shapes and order. No alternative model, batched
GEMM, changed weights, training, checkpoint writes or scheduler integration.
"""
import torch
import torch.nn.functional as F

from q480.engine import (Checkpoint, attention, expert_forward, rmsnorm,
                         rope_cos_sin, route)

MAX_BLOCK = 8


def prompt_lookup(history, limit=MAX_BLOCK - 1, max_suffix=16):
    """Deterministic draft: earlier continuation after the longest recent suffix.

    Predictions are never authoritative. An unmatched history gives no draft.
    """
    if type(limit) is not int or not 0 <= limit < MAX_BLOCK:
        raise ValueError("invalid draft limit")
    if type(max_suffix) is not int or not 1 <= max_suffix <= 16:
        raise ValueError("invalid suffix limit")
    if not limit:
        return []
    ids = list(history)
    for n in range(min(max_suffix, len(ids) - 1), 0, -1):
        tail = len(ids) - n
        for start in range(tail - 1, -1, -1):
            end = start + n
            if end < tail + n and ids[start:end] == ids[tail:]:
                return ids[end:min(end + limit, len(ids))]
    return []



class AdaptiveBlockSizer:
    """AIMD-like proposal controller driven only by verified outcomes.

    This changes the number of prompt-lookup guesses, never model arithmetic,
    weights, token acceptance, or KV state. A fully accepted block grows by
    one; a rejection targets the first unaccepted position, bounded below by
    the prior size minus one. EOS observations are terminal and do not tune
    future blocks. This is a synthetic research helper, not a Qwen480 runtime
    integration or a measured acceptance-rate claim.
    """
    def __init__(self, initial=1, minimum=1, maximum=MAX_BLOCK - 1):
        values = (initial, minimum, maximum)
        if any(type(x) is not int for x in values):
            raise ValueError("block sizes must be integers")
        if not 1 <= minimum <= initial <= maximum <= MAX_BLOCK - 1:
            raise ValueError("invalid adaptive block bounds")
        self.minimum = minimum
        self.maximum = maximum
        self.current = initial
        self.blocks = 0
        self.total_accepted = 0
        self.total_proposed = 0
        self.full_acceptance_blocks = 0
        self.rejected_blocks = 0
        self.terminal_blocks = 0

    def limit(self, remaining=None):
        """Return a safe guess count, optionally capped by remaining output."""
        if remaining is None:
            return self.current
        if type(remaining) is not int or remaining < 0:
            raise ValueError("remaining output must be a non-negative integer")
        return min(self.current, remaining)

    def observe(self, accepted, proposed, *, stopped=False):
        """Update from verify_greedy's accepted/proposed/stopped receipt fields."""
        if type(accepted) is not int or type(proposed) is not int:
            raise ValueError("acceptance counts must be integers")
        if not isinstance(stopped, bool):
            raise ValueError("stopped must be boolean")
        if not 0 <= accepted <= proposed <= self.maximum:
            raise ValueError("invalid verified acceptance counts")
        if proposed == 0:
            return self.current
        self.blocks += 1
        self.total_accepted += accepted
        self.total_proposed += proposed
        if stopped:
            self.terminal_blocks += 1
            return self.current
        if accepted == proposed:
            self.full_acceptance_blocks += 1
            self.current = min(self.maximum, self.current + 1)
        else:
            self.rejected_blocks += 1
            first_unaccepted = accepted + 1
            self.current = max(self.minimum, min(self.current - 1, first_unaccepted))
        return self.current

    def snapshot(self):
        return {
            "minimum": self.minimum,
            "maximum": self.maximum,
            "current": self.current,
            "blocks": self.blocks,
            "total_accepted": self.total_accepted,
            "total_proposed": self.total_proposed,
            "full_acceptance_blocks": self.full_acceptance_blocks,
            "rejected_blocks": self.rejected_blocks,
            "terminal_blocks": self.terminal_blocks,
        }


def _token_ids(model, ids):
    ids = list(ids)
    if not 1 <= len(ids) <= MAX_BLOCK:
        raise ValueError("invalid block length")
    if any(type(i) is not int or not 0 <= i < model.cfg.vocab for i in ids):
        raise ValueError("invalid token id")
    return ids


@torch.inference_mode()
def decode_block(model, ids, kvs, start_pos):
    """Return one-token-shaped logits for every supplied input, and tentative KV.

    Caller-owned KV is never mutated; no accepted/rejected decision here.
    Memory: one layer's shared tensors and one expert at a time, plus bounded
    candidate hidden states/KV. Use only on reviewed synthetic fixtures.
    """
    ids = _token_ids(model, ids)
    if type(start_pos) is not int or start_pos < 0 or len(kvs) != model.cfg.layers:
        raise ValueError("invalid prefix")
    Checkpoint.validate_kv(kvs, start_pos, len(ids), 0)
    cfg, store = model.cfg, model.store
    if cfg.layers > 4 or cfg.hidden > 128 or cfg.experts > 16 or cfg.vocab > 1024:
        raise ValueError("only bounded synthetic configurations are admitted")
    tentative = [{"k": kv.get("k"), "v": kv.get("v")} for kv in kvs]
    hidden = [model.embed([i]) for i in ids]
    rope = [rope_cos_sin(cfg, torch.arange(start_pos + i, start_pos + i + 1),
                         hidden[i].dtype) for i in range(len(ids))]
    for layer in range(cfg.layers):
        w = model.load_attn(layer)
        # Overlap next-layer shared-weight retrieval with this layer's math.
        # TensorStore groups same-shard ranges and deduplicates pending tensors.
        if layer + 1 < cfg.layers:
            store.prefetch(model.attn_names(layer + 1))
        else:
            store.prefetch(["model.norm.weight", "lm_head.weight"])
        try:
            residuals, flats, masks, routing, finals = [], [], [], [], []
            hit = set()
            # Attention is causal and evaluated with the exact sequential KV
            # length for each token. No multi-token kernel or padded mask.
            for i, h in enumerate(hidden):
                cos, sin = rope[i]
                h = h + attention(cfg, rmsnorm(h, w["in_norm"], cfg.eps),
                                  w, tentative[layer], cos, sin, model.attn)
                flat = rmsnorm(h, w["post_norm"], cfg.eps).reshape(-1, cfg.hidden)
                _, rw, sel = route(cfg, flat, w["gate"])
                mask = F.one_hot(sel, num_classes=cfg.experts).permute(2, 1, 0)
                hit.update(torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero().flatten().tolist())
                residuals.append(h)
                flats.append(flat)
                masks.append(mask)
                routing.append(rw)
                finals.append(torch.zeros_like(flat))
            # Union of EXACT router-selected experts, each fetched once.
            # For each token the expert order, shape, scaling and index_add_
            # match StreamingModel.layer_forward, not a fused candidate GEMM.
            selected = sorted(hit)
            window = max(1, model.window)
            store.prefetch([n for e in selected[:window]
                            for n in model.expert_names(layer, e)])
            for i, e in enumerate(selected):
                nxt = selected[i + window:i + window + 1]
                if nxt:
                    store.prefetch(model.expert_names(layer, nxt[0]))
                names = model.expert_names(layer, e)
                wg, wu, wd = store.get_many(names)
                try:
                    for i, mask in enumerate(masks):
                        idx, top_x = torch.where(mask[e])
                        if not top_x.numel():
                            continue
                        out = expert_forward(flats[i][top_x], wg, wu, wd) * routing[i][top_x, idx, None]
                        finals[i].index_add_(0, top_x, out.to(flats[i].dtype))
                finally:
                    store.drop(names)
                    del wg, wu, wd
            hidden = [h + f.reshape(h.shape) for h, f in zip(residuals, finals)]
        finally:
            store.drop(model.attn_names(layer))
            del w
    norm = store.get("model.norm.weight")
    head = store.get("lm_head.weight")
    try:
        logits = [F.linear(rmsnorm(h, norm, cfg.eps)[:, -1:, :], head) for h in hidden]
    finally:
        store.drop(["lm_head.weight", "model.norm.weight"])
    return logits, tentative


@torch.inference_mode()
def verify_greedy(model, pending, guesses, kvs, start_pos, *, prefetch_lookahead=True, trace=None):
    """Verify continuation after an already-emitted pending token.

    KV represents the committed prefix excluding pending. Return newly emitted
    tokens and fresh committed KV excluding the last emitted token (the new
    pending token). On a mismatch, discard all later proposals and emit the
    true greedy token. Stop at EOS; callers must not continue after EOS.
    """
    guesses = list(guesses)
    ids = _token_ids(model, [pending] + guesses)
    eos = model.cfg.eos
    stops = set(eos if isinstance(eos, (list, tuple)) else [eos])
    if pending in stops:
        raise ValueError("cannot continue after EOS")
    logits, tentative = decode_block(model, ids, kvs, start_pos,
                                     prefetch_lookahead=prefetch_lookahead, trace=trace)
    emitted = []
    accepted = 0
    for i, logit in enumerate(logits):
        true = int(logit.argmax(dim=-1).item())
        emitted.append(true)
        matches = i < len(guesses) and true == guesses[i]
        if matches:
            accepted += 1
        if true in stops or not matches:
            break
    committed = start_pos + len(emitted)
    fresh = [{name: kv[name][..., :committed, :].clone()
              for name in ("k", "v")} for kv in tentative]
    return {"tokens": emitted, "kvs": fresh, "accepted": accepted,
            "proposed": len(guesses), "evaluated_inputs": len(ids),
            "stopped": emitted[-1] in stops}

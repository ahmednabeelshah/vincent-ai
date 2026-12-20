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
    """Return a prior continuation after the longest non-overlapping suffix match."""
    if type(limit) is not int or not 0 <= limit < MAX_BLOCK:
        raise ValueError("invalid draft limit")
    if type(max_suffix) is not int or not 1 <= max_suffix <= 16:
        raise ValueError("invalid suffix limit")
    if not limit:
        return []
    ids = list(history)
    for n in range(min(max_suffix, len(ids) // 2), 0, -1):
        tail = len(ids) - n
        current = ids[tail:]
        for start in range(tail - n, -1, -1):
            end = start + n
            if ids[start:end] == current:
                return ids[end:end + limit]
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



class PrefixKVCache:
    """Bounded in-process prefix KV cache with identity binding and copy isolation."""
    def __init__(self, max_bytes=512 << 20):
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("invalid prefix cache byte budget")
        from collections import OrderedDict
        self.max_bytes = max_bytes
        self.entries = OrderedDict()
        self.used_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    @staticmethod
    def _key(identity):
        import hashlib
        import json
        if not isinstance(identity, dict):
            raise ValueError("prefix identity must be an object")
        required = ("model_revision", "config_sha256", "tokenizer_sha256",
                    "attention", "prompt_ids")
        if any(k not in identity for k in required):
            raise ValueError("prefix identity is incomplete")
        if not isinstance(identity["model_revision"], str) or not identity["model_revision"]:
            raise ValueError("invalid model revision identity")
        for field in ("config_sha256", "tokenizer_sha256"):
            if not isinstance(identity[field], str) or len(identity[field]) != 64 or any(
                ch not in "0123456789abcdef" for ch in identity[field]
            ):
                raise ValueError("invalid prefix identity digest")
        if identity["attention"] not in {"eager", "sdpa"}:
            raise ValueError("invalid prefix attention identity")
        if not isinstance(identity["prompt_ids"], list) or any(
            type(x) is not int or x < 0 for x in identity["prompt_ids"]
        ):
            raise ValueError("invalid prefix prompt IDs")
        raw = json.dumps(identity, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def _clone(kvs):
        copied, size = [], 0
        for kv in kvs:
            k, v = kv.get("k"), kv.get("v")
            if (k is None) != (v is None):
                raise ValueError("incomplete prefix KV pair")
            if k is not None:
                if not isinstance(k, torch.Tensor) or not isinstance(v, torch.Tensor):
                    raise TypeError("prefix KV must be tensors")
                if k.shape != v.shape or k.dtype != v.dtype:
                    raise ValueError("prefix KV shape/dtype mismatch")
                size += k.numel() * k.element_size() + v.numel() * v.element_size()
                copied.append({"k": k.detach().clone(), "v": v.detach().clone()})
            else:
                copied.append({"k": None, "v": None})
        return copied, size

    def get(self, identity):
        key = self._key(identity)
        entry = self.entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        self.entries.move_to_end(key)
        self.hits += 1
        return self._clone(entry[0])[0]

    def put(self, identity, kvs):
        key = self._key(identity)
        copied, size = self._clone(kvs)
        if size > self.max_bytes:
            return False
        old = self.entries.pop(key, None)
        if old:
            self.used_bytes -= old[1]
        while self.entries and self.used_bytes + size > self.max_bytes:
            _, (_, evicted_bytes) = self.entries.popitem(last=False)
            self.used_bytes -= evicted_bytes
            self.evictions += 1
        self.entries[key] = (copied, size)
        self.used_bytes += size
        return True

    def snapshot(self):
        return {"max_bytes": self.max_bytes, "used_bytes": self.used_bytes,
                "entries": len(self.entries), "hits": self.hits,
                "misses": self.misses, "evictions": self.evictions}

def _token_ids(model, ids):
    ids = list(ids)
    if not 1 <= len(ids) <= MAX_BLOCK:
        raise ValueError("invalid block length")
    if any(type(i) is not int or not 0 <= i < model.cfg.vocab for i in ids):
        raise ValueError("invalid token id")
    return ids


@torch.inference_mode()
def decode_block(model, ids, kvs, start_pos, *, prefetch_lookahead=True, trace=None):
    """Return one-token-shaped logits for every supplied input, and tentative KV.

    Caller-owned KV is never mutated; no accepted/rejected decision here.
    Memory: one layer's shared tensors and one expert at a time, plus bounded
    candidate hidden states/KV. Use only on reviewed synthetic fixtures.
    """
    ids = _token_ids(model, ids)
    if not isinstance(prefetch_lookahead, bool):
        raise ValueError("prefetch_lookahead must be boolean")
    if type(start_pos) is not int or start_pos < 0 or len(kvs) != model.cfg.layers:
        raise ValueError("invalid prefix")
    Checkpoint.validate_kv(kvs, start_pos, len(ids), 0)
    cfg, store = model.cfg, model.store
    if cfg.layers > 4 or cfg.hidden > 128 or cfg.experts > 16 or cfg.vocab > 1024:
        raise ValueError("only bounded synthetic configurations are admitted")
    tentative = [{"k": kv.get("k"), "v": kv.get("v")} for kv in kvs]
    embedded = model.embed(ids)
    hidden = [embedded[:, i:i + 1, :] for i in range(len(ids))]
    rope = [rope_cos_sin(cfg, torch.arange(start_pos + i, start_pos + i + 1),
                         hidden[i].dtype) for i in range(len(ids))]
    for layer in range(cfg.layers):
        w = model.load_attn(layer)
        # Overlap next-layer shared-weight retrieval with this layer's math.
        # TensorStore groups same-shard ranges and deduplicates pending tensors.
        if prefetch_lookahead:
            if layer + 1 < cfg.layers:
                store.prefetch(model.attn_names(layer + 1))
            else:
                store.prefetch(["model.norm.weight", "lm_head.weight"])
        try:
            residuals, flats, selections, routing, finals = [], [], [], [], []
            hit = set()
            # Attention is causal and evaluated with the exact sequential KV
            # length for each token. No multi-token kernel or padded mask.
            for i, h in enumerate(hidden):
                cos, sin = rope[i]
                h = h + attention(cfg, rmsnorm(h, w["in_norm"], cfg.eps),
                                  w, tentative[layer], cos, sin, model.attn, trace=trace)
                flat = rmsnorm(h, w["post_norm"], cfg.eps).reshape(-1, cfg.hidden)
                _, rw, sel = route(cfg, flat, w["gate"])
                hit.update(sel.reshape(-1).tolist())
                residuals.append(h)
                flats.append(flat)
                selections.append(sel[0])
                routing.append(rw)
                finals.append(torch.zeros_like(flat))
            # Union of EXACT router-selected experts, each fetched once.
            # For each token the expert order, shape, scaling and index_add_
            # match StreamingModel.layer_forward, not a fused candidate GEMM.
            selected = sorted(hit)
            window = max(1, model.window)
            if prefetch_lookahead:
                store.prefetch([n for e in selected[:window]
                                for n in model.expert_names(layer, e)])
            for i, e in enumerate(selected):
                nxt = selected[i + window:i + window + 1]
                if prefetch_lookahead and nxt:
                    store.prefetch(model.expert_names(layer, nxt[0]))
                names = model.expert_names(layer, e)
                wg, wu, wd = store.get_many(names)
                try:
                    for i, token_routes in enumerate(selections):
                        idx = torch.nonzero(token_routes == e, as_tuple=False).flatten()
                        if not idx.numel():
                            continue
                        top_x = torch.zeros_like(idx)
                        out = expert_forward(flats[i][top_x], wg, wu, wd) * routing[i][top_x, idx, None]
                        finals[i].index_add_(0, top_x, out.to(flats[i].dtype))
                finally:
                    store.drop(names)
                    del wg, wu, wd
            hidden = [h + f.reshape(h.shape) for h, f in zip(residuals, finals)]
            if trace is not None:
                for activation in hidden:
                    trace("layer.output", activation)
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


@torch.inference_mode()
def generate_greedy_adaptive(model, prompt, max_new_tokens, *, sizer=None,
                             draft_fn=prompt_lookup, prefetch_lookahead=True,
                             prefix_cache=None, cache_identity=None, trace=None):
    """Generate greedily with target-verified prompt lookup and adaptive block sizing.

    The final prompt token is pending; returned KV excludes the latest emitted
    token. Every draft is verified before it is committed. Offline fixture only.
    """
    prompt = list(prompt)
    if not prompt or any(type(x) is not int or not 0 <= x < model.cfg.vocab for x in prompt):
        raise ValueError("prompt must contain valid token IDs")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a non-negative integer")
    if sizer is None:
        sizer = AdaptiveBlockSizer()
    if not isinstance(sizer, AdaptiveBlockSizer) or not callable(draft_fn):
        raise TypeError("invalid adaptive sizer or draft function")
    kvs = [{} for _ in range(model.cfg.layers)]
    if prefix_cache is not None and not isinstance(prefix_cache, PrefixKVCache):
        raise TypeError("prefix_cache must be PrefixKVCache")
    if prefix_cache is not None:
        if not isinstance(cache_identity, dict):
            raise ValueError("cache_identity is required with prefix_cache")
        if cache_identity.get("prompt_ids") != prompt:
            raise ValueError("prefix identity prompt does not match request")
        if cache_identity.get("attention") != model.attn:
            raise ValueError("prefix identity attention does not match model")
    cached_prefix = prefix_cache.get(cache_identity) if prefix_cache is not None else None
    if cached_prefix is not None:
        kvs = cached_prefix
    else:
        if len(prompt) > 1:
            model.forward(prompt[:-1], kvs, 0)
        if prefix_cache is not None:
            prefix_cache.put(cache_identity, kvs)
    history = list(prompt)
    pending = history[-1]
    generated = []
    eos = model.cfg.eos
    stops = set(eos if isinstance(eos, (list, tuple)) else ([] if eos is None else [eos]))
    if pending in stops or max_new_tokens == 0:
        return {"tokens": generated, "kvs": kvs, "pending": pending,
                "sizer": sizer.snapshot(), "history": history}
    while len(generated) < max_new_tokens:
        remaining = max_new_tokens - len(generated)
        guess_limit = min(sizer.limit(max(0, remaining - 1)), MAX_BLOCK - 1)
        guesses = list(draft_fn(history, limit=guess_limit)) if guess_limit else []
        if len(guesses) > guess_limit:
            raise ValueError("draft function exceeded requested limit")
        _token_ids(model, [pending] + guesses)
        result = verify_greedy(model, pending, guesses, kvs, len(history) - 1,
                               prefetch_lookahead=prefetch_lookahead, trace=trace)
        generated.extend(result["tokens"])
        history.extend(result["tokens"])
        kvs = result["kvs"]
        pending = result["tokens"][-1]
        sizer.observe(result["accepted"], result["proposed"], stopped=result["stopped"])
        if result["stopped"]:
            break
    return {"tokens": generated, "kvs": kvs, "pending": pending,
            "sizer": sizer.snapshot(), "history": history}

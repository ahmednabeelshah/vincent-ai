"""Native Qwen3-MoE forward pass (BF16) executed layer by layer from a TensorStore.

Numerical semantics mirror the official transformers Qwen3Moe implementation (eager attention):
RMSNorm in float32 with cast back before the weight multiply, float32 softmax for routing and
attention, top-k then renormalisation (norm_topk_prob), BF16 casts of routing weights, expert
outputs scaled and accumulated with index_add_ in ascending expert order.
"""
import json
import os
import resource
import time

import torch
import torch.nn.functional as F


class Cfg:
    def __init__(self, d):
        self.hidden = d["hidden_size"]
        self.layers = d["num_hidden_layers"]
        self.heads = d["num_attention_heads"]
        self.kv_heads = d["num_key_value_heads"]
        self.head_dim = d.get("head_dim") or self.hidden // self.heads
        self.experts = d["num_experts"]
        self.topk = d["num_experts_per_tok"]
        self.norm_topk = d["norm_topk_prob"]
        self.eps = d["rms_norm_eps"]
        self.rope_theta = d["rope_theta"]
        self.vocab = d["vocab_size"]
        self.eos = d.get("eos_token_id")
        assert d.get("hidden_act", "silu") == "silu"
        assert not d.get("rope_scaling")
        assert not d.get("use_sliding_window", False)
        assert d.get("mlp_only_layers", []) == [] and d.get("decoder_sparse_step", 1) == 1
        assert not d.get("attention_bias", False)


def rmsnorm(x, w, eps):
    dt = x.dtype
    x32 = x.to(torch.float32)
    var = x32.pow(2).mean(-1, keepdim=True)
    x32 = x32 * torch.rsqrt(var + eps)
    return w * x32.to(dt)


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def rope_cos_sin(cfg, positions, dtype):
    inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.int64).to(torch.float) / cfg.head_dim))
    inv_e = inv[None, :, None].float().expand(1, -1, 1)
    pos = positions[None, None, :].float()
    freqs = (inv_e @ pos).transpose(1, 2)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def repeat_kv(x, n):
    if n == 1:
        return x
    b, h, s, d = x.shape
    return x[:, :, None].expand(b, h, n, s, d).reshape(b, h * n, s, d)


def attention(cfg, h, w, kv, cos, sin, impl="eager", trace=None):
    b, t, _ = h.shape
    hd = cfg.head_dim
    if trace is not None:
        trace("attention.hidden_input", h)
    q = F.linear(h, w["q_proj"]).view(b, t, -1, hd)
    k = F.linear(h, w["k_proj"]).view(b, t, -1, hd)
    v = F.linear(h, w["v_proj"]).view(b, t, -1, hd).transpose(1, 2)
    if trace is not None:
        trace("attention.v_projection", v)
    q = rmsnorm(q, w["q_norm"], cfg.eps).transpose(1, 2)
    k = rmsnorm(k, w["k_norm"], cfg.eps).transpose(1, 2)
    c, s = cos.unsqueeze(1), sin.unsqueeze(1)
    q = q * c + rotate_half(q) * s
    k = k * c + rotate_half(k) * s
    if kv is not None:
        if kv.get("k") is not None:
            k = torch.cat([kv["k"], k], dim=2)
            v = torch.cat([kv["v"], v], dim=2)
        kv["k"], kv["v"] = k, v
    if trace is not None:
        trace("attention.v_cache", v)
    if impl == "sdpa":
        # mirrors transformers sdpa_attention_forward on CPU: no mask when prefilling from empty or decoding one
        # token (is_causal / enable_gqa path), boolean mask with repeated KV heads when prefilling with a past
        past = k.shape[-2] - t
        mask = None
        if t > 1 and past > 0:
            mask = torch.arange(k.shape[-2])[None, :] <= (torch.arange(t)[:, None] + past)
            mask = mask[None, None]
        if mask is None:
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, scale=hd ** -0.5,
                                               is_causal=t > 1, enable_gqa=True)
        else:
            o = F.scaled_dot_product_attention(q, repeat_kv(k, cfg.heads // cfg.kv_heads),
                                               repeat_kv(v, cfg.heads // cfg.kv_heads), attn_mask=mask,
                                               dropout_p=0.0, scale=hd ** -0.5, is_causal=False)
        if trace is not None:
            trace("attention.context", o)
        return F.linear(o.transpose(1, 2).contiguous().reshape(b, t, -1), w["o_proj"])
    kk = repeat_kv(k, cfg.heads // cfg.kv_heads)
    vv = repeat_kv(v, cfg.heads // cfg.kv_heads)
    scores = torch.matmul(q, kk.transpose(2, 3)) * (hd ** -0.5)
    total = kk.shape[-2]
    if t > 1:
        past = total - t
        mask = torch.zeros(t, total, dtype=scores.dtype)
        causal = torch.arange(total)[None, :] > (torch.arange(t)[:, None] + past)
        mask.masked_fill_(causal, torch.finfo(scores.dtype).min)
        scores = scores + mask[None, None]
    probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    out = torch.matmul(probs, vv).transpose(1, 2).contiguous().reshape(b, t, -1)
    if trace is not None:
        trace("attention.context", out)
    return F.linear(out, w["o_proj"])


def route(cfg, flat, gate_w):
    logits = F.linear(flat, gate_w)
    rw = F.softmax(logits, dim=1, dtype=torch.float)
    rw, sel = torch.topk(rw, cfg.topk, dim=-1)
    if cfg.norm_topk:
        rw = rw / rw.sum(dim=-1, keepdim=True)
    return logits, rw.to(flat.dtype), sel


def expert_forward(x, wg, wu, wd):
    return F.linear(F.silu(F.linear(x, wg)) * F.linear(x, wu), wd)


class StreamingModel:
    def __init__(self, cfg, store, window=4, log=None, attn="eager"):
        self.attn = attn
        self.cfg = cfg
        self.store = store
        self.window = window
        self.log = log or (lambda *a, **k: None)
        self.stats = {"layers": [], "experts_loaded": 0}

    def _p(self, layer, tail):
        return f"model.layers.{layer}.{tail}"

    def attn_names(self, layer):
        a = "self_attn."
        return [self._p(layer, a + n + ".weight") for n in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")] + [
            self._p(layer, "input_layernorm.weight"), self._p(layer, "post_attention_layernorm.weight"), self._p(layer, "mlp.gate.weight")]

    def expert_names(self, layer, e):
        return [self._p(layer, f"mlp.experts.{e}.{n}_proj.weight") for n in ("gate", "up", "down")]

    def load_attn(self, layer):
        ts = self.store.get_many(self.attn_names(layer))
        keys = ["q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm", "in_norm", "post_norm", "gate"]
        return dict(zip(keys, ts))

    def layer_forward(self, layer, hidden, kv, cos, sin, hook=None, trace=None):
        cfg = self.cfg
        t0 = time.time()
        w = self.load_attn(layer)
        if layer + 1 < cfg.layers:
            self.store.prefetch(self.attn_names(layer + 1))
        else:
            self.store.prefetch(["model.norm.weight", "lm_head.weight"])
        layer_in = hidden
        residual = hidden
        x = rmsnorm(hidden, w["in_norm"], cfg.eps)
        x = attention(cfg, x, w, kv, cos, sin, self.attn, trace=trace)
        hidden = residual + x
        attn_out = hidden
        residual = hidden
        x = rmsnorm(hidden, w["post_norm"], cfg.eps)
        flat = x.reshape(-1, cfg.hidden)
        logits, rw, sel = route(cfg, flat, w["gate"])
        mask = F.one_hot(sel, num_classes=cfg.experts).permute(2, 1, 0)
        hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero().flatten().tolist()
        final = torch.zeros_like(flat)
        self.store.prefetch([n for e in hit[: self.window] for n in self.expert_names(layer, e)])
        paired = hook is not None and getattr(hook, "paired", False)

        def consume_expert(e, i):
            nxt = hit[i + self.window: i + self.window + 1]
            if nxt:
                self.store.prefetch(self.expert_names(layer, nxt[0]))
            weights = self.store.get_many(self.expert_names(layer, e))
            wg, wu, wd = weights
            idx, top_x = torch.where(mask[e])
            cur = flat[top_x]
            out = expert_forward(cur, wg, wu, wd) * rw[top_x, idx, None]
            final.index_add_(0, top_x, out.to(flat.dtype))
            if hook is None or paired:
                self.store.drop(self.expert_names(layer, e))
            self.stats["experts_loaded"] += 1
            return weights

        if paired:
            out_h, comparison = hook.compare_paired(
                layer, layer_in, logits, hit, w, consume_expert,
                lambda: residual + final.reshape(hidden.shape))
        else:
            for i, e in enumerate(hit):
                consume_expert(e, i)
            out_h = residual + final.reshape(hidden.shape)
        if trace is not None:
            trace("layer.output", out_h)
        info = {"layer": layer, "seconds": round(time.time() - t0, 3), "experts_hit": len(hit)}
        if paired:
            info["compare"] = comparison
            info["timing_scope"] = "native_and_reference"
        elif hook is not None:
            info["compare"] = hook(layer, layer_in=layer_in, attn_out=attn_out, ours=out_h, sel=sel, rw=rw,
                                   logits=logits, hit=hit, weights=w)
            self.store.drop([n for e in hit for n in self.expert_names(layer, e)])
        self.store.drop(self.attn_names(layer))
        self.stats["layers"].append(info)
        return out_h, info

    def embed(self, ids):
        return self.store.get_rows("model.embed_tokens.weight", list(ids)).unsqueeze(0)

    def forward(self, ids, kvs, start_pos, ckpt=None, deadline=None, hook=None, trace=None, progress=None):
        cfg = self.cfg
        t = len(ids)
        positions = torch.arange(start_pos, start_pos + t)
        hidden = self.embed(ids)
        cos, sin = rope_cos_sin(cfg, positions, hidden.dtype)
        first = 0
        if ckpt is not None:
            ckpt.load_kv(kvs)
            st = ckpt.load(start_pos, t)
            if st is not None:
                hidden, first = st
            if not 0 <= first <= cfg.layers or tuple(hidden.shape) != (1, t, cfg.hidden) or hidden.dtype != torch.bfloat16:
                raise ValueError("checkpoint hidden state inconsistent with current step")
            # If a crash advanced a KV file before its state pointer was committed,
            # refuse to append tokens to the inconsistent cache.
            ckpt.validate_kv(kvs, start_pos, t, first)
        for layer in range(first, cfg.layers):
            hidden, info = self.layer_forward(layer, hidden, kvs[layer], cos, sin, hook=hook, trace=trace)
            if ckpt is not None:
                ckpt.save(start_pos, t, layer + 1, hidden, kvs)
            self.log(f"layer {layer} {info}")
            if progress is not None:
                progress(layer + 1)
            if deadline is not None and time.time() > deadline and layer + 1 < cfg.layers:
                return None, layer + 1
        hidden = rmsnorm(hidden, self.store.get("model.norm.weight"), cfg.eps)
        head = self.store.get("lm_head.weight")
        logits = F.linear(hidden[:, -1:, :], head)
        self.store.drop(["lm_head.weight", "model.norm.weight"])
        return logits, cfg.layers


def peak_rss_mb():
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class Checkpoint:
    """Per-layer resumable state: hidden activations plus per-layer KV after each completed layer."""

    def __init__(self, path):
        self.path = path
        os.makedirs(path, exist_ok=True)

    def _f(self, name):
        return os.path.join(self.path, name)

    def bind_identity(self, identity):
        """Bind a stage checkpoint to the exact prompt, weights and attention mode."""
        p = self._f("identity.json")
        if os.path.exists(p):
            with open(p) as f:
                if json.load(f) != identity:
                    raise ValueError("checkpoint identity mismatch")
            return
        if os.listdir(self.path):
            raise ValueError("legacy checkpoint lacks identities; preserve it and start in a new work directory")
        with open(p + ".tmp", "w") as f:
            json.dump(identity, f, sort_keys=True)
        os.replace(p + ".tmp", p)

    @staticmethod
    def validate_kv(kvs, start_pos, t, first):
        for layer, kv in enumerate(kvs):
            k, v = kv.get("k"), kv.get("v")
            expected = start_pos + (t if layer < first else 0)
            if k is None and v is None and expected == 0:
                continue
            if (k is None or v is None or k.ndim != 4 or v.shape != k.shape
                    or k.shape[-2] != expected or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16):
                raise ValueError(f"checkpoint KV inconsistent at layer {layer}")

    def save(self, start_pos, t, next_layer, hidden, kvs):
        layer = next_layer - 1
        kv = kvs[layer]
        torch.save({"k": kv["k"], "v": kv["v"]}, self._f(f"kv_{layer}.pt.tmp"))
        os.replace(self._f(f"kv_{layer}.pt.tmp"), self._f(f"kv_{layer}.pt"))
        torch.save(hidden, self._f("hidden.pt.tmp"))
        os.replace(self._f("hidden.pt.tmp"), self._f("hidden.pt"))
        json.dump({"start_pos": start_pos, "t": t, "next_layer": next_layer}, open(self._f("state.json.tmp"), "w"))
        os.replace(self._f("state.json.tmp"), self._f("state.json"))

    def load(self, start_pos, t):
        if not os.path.exists(self._f("state.json")):
            return None
        s = json.load(open(self._f("state.json")))
        if s["start_pos"] != start_pos or s["t"] != t:
            return None
        return torch.load(self._f("hidden.pt"), map_location="cpu", weights_only=True), s["next_layer"]

    def load_kv(self, kvs):
        """Latest per-layer KV files: layers finished in the current step hold the new state,
        later layers still hold the state after the previous step."""
        for l in range(len(kvs)):
            p = self._f(f"kv_{l}.pt")
            if kvs[l].get("k") is None and os.path.exists(p):
                d = torch.load(p, map_location="cpu", weights_only=True)
                kvs[l]["k"], kvs[l]["v"] = d["k"], d["v"]

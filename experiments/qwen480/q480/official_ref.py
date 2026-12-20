"""Official transformers Qwen3Moe modules driven with streamed weights (layer-level reference).

Official classes are built on the meta device (no memory), real tensors are attached with
load_state_dict(assign=True) so no weight copy is made. Experts are attached lazily from the
same TensorStore, so the 480B model never has to be instantiated.
"""
import torch
from transformers import DynamicCache, Qwen3MoeConfig
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3_moe import modeling_qwen3_moe as M


def make_config(cfg_dict, impl="eager"):
    c = Qwen3MoeConfig.from_dict(dict(cfg_dict))
    c._attn_implementation = impl
    return c


class LazyExperts(torch.nn.ModuleList):
    def __init__(self, cfg, loader):
        super().__init__()
        self._cfg = cfg
        self._loader = loader
        self.record = []

    def __getitem__(self, i):
        e = int(i)
        self.record.append(e)
        wg, wu, wd = self._loader(e)
        with torch.device("meta"):
            mlp = M.Qwen3MoeMLP(self._cfg, intermediate_size=self._cfg.moe_intermediate_size)
        mlp.load_state_dict({"gate_proj.weight": wg, "up_proj.weight": wu, "down_proj.weight": wd}, assign=True)
        return mlp


class _Rec(torch.nn.Module):
    """Expert stand-in for router parity: emits a one-hot column so output[:, e] equals the routing weight."""

    def __init__(self, e, hidden):
        super().__init__()
        self.e, self.hidden = e, hidden

    def forward(self, x):
        out = torch.zeros(x.shape[0], self.hidden, dtype=x.dtype)
        out[:, self.e] = 1
        return out


class RecExperts(torch.nn.ModuleList):
    def __init__(self, n, hidden):
        super().__init__()
        self._n, self._h = n, hidden

    def __getitem__(self, i):
        return _Rec(int(i), self._h)


def official_router(cfg_dict, gate_w, x):
    """Run the official Qwen3MoeSparseMoeBlock routing; returns (router_logits, dense_routing_weights[T,E])."""
    c = make_config(cfg_dict)
    with torch.device("meta"):
        block = M.Qwen3MoeSparseMoeBlock(c)
    block.gate.load_state_dict({"weight": gate_w}, assign=True)
    block.experts = RecExperts(c.num_experts, c.hidden_size)
    with torch.no_grad():
        out, logits = block(x.unsqueeze(0) if x.dim() == 2 else x)
    return logits, out.reshape(-1, c.hidden_size)[:, : c.num_experts]


def official_rmsnorm(w, eps, x):
    with torch.device("meta"):
        n = M.Qwen3MoeRMSNorm(w.shape[0], eps=eps)
    n.load_state_dict({"weight": w}, assign=True)
    with torch.no_grad():
        return n(x)


def official_expert(cfg_dict, wg, wu, wd, x):
    c = make_config(cfg_dict)
    with torch.device("meta"):
        mlp = M.Qwen3MoeMLP(c, intermediate_size=c.moe_intermediate_size)
    mlp.load_state_dict({"gate_proj.weight": wg, "up_proj.weight": wu, "down_proj.weight": wd}, assign=True)
    with torch.no_grad():
        return mlp(x)


def diff_stats(a, b):
    d = (a.float() - b.float()).abs()
    return {"max_abs": float(d.max()), "n_diff": int((a != b).sum()), "numel": a.numel(),
            "bit_identical": bool(torch.equal(a, b))}


class LayerComparator:
    """Compare independent layer arithmetic; paired mode shares exact fetched tensor bytes."""

    def __init__(self, cfg_dict, model, impls=("eager",), paired=False):
        self.cfg_dict = cfg_dict
        self.model = model
        self.impls = tuple(impls)
        self.paired = paired
        if paired and self.impls != (model.attn,):
            raise ValueError("paired comparison requires exactly the native attention implementation")
        self.cfgs = {i: make_config(cfg_dict, i) for i in self.impls}
        self.rot = {i: M.Qwen3MoeRotaryEmbedding(self.cfgs[i]) for i in self.impls}
        self.caches = {i: DynamicCache(config=self.cfgs[i]) for i in self.impls}
        self.start_pos = 0
        self.t = 0

    def set_step(self, start_pos, t):
        self.start_pos, self.t = start_pos, t

    def _official_layer(self, impl, layer, layer_in, w, loader):
        c = self.cfgs[impl]
        with torch.device("meta"):
            lay = M.Qwen3MoeDecoderLayer(c, layer)
        lazy = LazyExperts(c, loader)
        lay.mlp.experts = lazy
        sd = {}
        for k in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"):
            sd[f"self_attn.{k}.weight"] = w[k]
        sd["input_layernorm.weight"] = w["in_norm"]
        sd["post_attention_layernorm.weight"] = w["post_norm"]
        sd["mlp.gate.weight"] = w["gate"]
        lay.load_state_dict(sd, strict=False, assign=True)
        cap = {}
        lay.mlp.register_forward_hook(lambda mod, i, o: cap.__setitem__("logits", o[1]))
        pos = torch.arange(self.start_pos, self.start_pos + self.t)[None]
        cache = self.caches[impl]
        mask = create_causal_mask(config=c, input_embeds=layer_in, attention_mask=None,
                                  cache_position=pos[0], past_key_values=cache, position_ids=pos)
        pe = self.rot[impl](layer_in, pos)
        with torch.no_grad():
            out = lay(layer_in, position_embeddings=pe, attention_mask=mask, position_ids=pos,
                      past_key_values=cache, cache_position=pos[0])
        return out, cap["logits"], lazy.record

    @staticmethod
    def _compare(ours, out, logits, official_logits, hit, record):
        r = diff_stats(ours, out)
        r["router_logits_identical"] = bool(torch.equal(logits, official_logits))
        r["expert_order_identical"] = record == hit
        return r

    def __call__(self, layer, layer_in, attn_out, ours, sel, rw, logits, hit, weights):
        res = {}
        m = self.model
        for impl in self.impls:
            out, official_logits, record = self._official_layer(
                impl, layer, layer_in, weights,
                lambda e: m.store.get_many(m.expert_names(layer, e)))
            res[impl] = self._compare(ours, out, logits, official_logits, hit, record)
        return res

    def compare_paired(self, layer, layer_in, logits, hit, weights, native_load, native_output):
        """Follow the independent official expert order, consuming each tensor triple once.

        Native routing, token masks, BF16 accumulation and residual are computed by
        StreamingModel. The official decoder separately computes its own attention,
        KV, routing, MLP and residual. It shares only the immutable expert weights
        and traversal scheduling, not native activations or arithmetic. Mismatched
        experts fail before fetching any out-of-plan weight. Never return official
        activations in place of the native result.
        """
        if not self.paired:
            raise ValueError("paired comparison was not enabled")
        index = 0

        def loader(expert):
            nonlocal index
            if index >= len(hit) or expert != hit[index]:
                raise RuntimeError("paired official expert traversal differs from native plan")
            result = native_load(expert, index)
            index += 1
            return result

        impl = self.impls[0]
        out, official_logits, record = self._official_layer(impl, layer, layer_in, weights, loader)
        if index != len(hit):
            raise RuntimeError("paired official expert traversal ended before native plan")
        ours = native_output()
        comparison = self._compare(ours, out, logits, official_logits, hit, record)
        if not all(comparison[k] for k in ("bit_identical", "router_logits_identical", "expert_order_identical")):
            raise RuntimeError("paired full-layer numerical parity failed")
        return ours, {impl: comparison}

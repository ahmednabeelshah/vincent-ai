"""Compatibility analysis: which integration methods are valid for a pair of models.

Weight-space methods (averaging, task arithmetic, permutation-aligned merging) need a
one-to-one correspondence between parameters with identical meaning. That only exists
when both models share the architecture, every tensor shape, the tokenizer (so
embedding row ``k`` means the same token) and the normalization / positional scheme
(so hidden coordinates are produced and consumed the same way). Across a dense
Qwen3-family model and the GPT-OSS mixture-of-experts model none of these hold, so the
analyzer rejects weight-space merging and allows only methods that learn explicit
projections between the two hidden spaces (bridges, expert transplantation, layer
interleaving).

Permutation alignment (``align_moe_experts``, ``align_dense_mlp_neurons``) is offered
only for compatible pairs; it removes the expert-order and hidden-unit permutation
symmetries before averaging.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from vincent.fusion.adapters import FusionMember, config_dict, get_adapter, shape_signature

WEIGHT_SPACE_METHODS = ("weight_averaging", "task_arithmetic", "permutation_aligned_merge")
LEARNED_METHODS = ("hidden_state_bridge", "expert_transplant", "layer_interleave")


class IncompatibleMergeError(ValueError):
    """Weight-space merging was requested for models that are not weight-compatible."""


@dataclass
class Check:
    name: str
    ok: bool
    detail: str


@dataclass
class MethodVerdict:
    method: str
    allowed: bool
    reasons: List[str]
    requirements: List[str] = field(default_factory=list)


@dataclass
class CompatReport:
    a: str
    b: str
    checks: List[Check]
    methods: Dict[str, MethodVerdict]

    def allowed(self, method: str) -> bool:
        return method in self.methods and self.methods[method].allowed

    def reasons(self, method: str) -> List[str]:
        return self.methods[method].reasons

    def to_dict(self) -> Dict[str, Any]:
        return {"a": self.a, "b": self.b, "checks": [asdict(c) for c in self.checks],
                "methods": {k: asdict(v) for k, v in self.methods.items()}}


def describe_any(x: Any, tokenizer_fingerprint: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Architecture descriptor from a FusionMember, an HF model, an HF config or a config dict."""
    if isinstance(x, FusionMember):
        return x.describe()
    model_like = hasattr(x, "config") and isinstance(x, nn.Module)
    cfg = x.config if model_like else x
    adapter = get_adapter(cfg if not isinstance(cfg, dict) else cfg.get("model_type"))
    d = adapter.describe(cfg)
    d["tokenizer"] = tokenizer_fingerprint
    return d


def _eq(name: str, a: Any, b: Any) -> Check:
    return Check(name, a == b, f"{a!r} vs {b!r}")


def analyze_compatibility(a: Any, b: Any, shapes_a: Optional[Dict[str, List[int]]] = None,
                          shapes_b: Optional[Dict[str, List[int]]] = None,
                          tokenizer_a: Optional[Dict[str, Any]] = None, tokenizer_b: Optional[Dict[str, Any]] = None,
                          common_base: Optional[bool] = None) -> CompatReport:
    """Classify integration methods for models ``a`` and ``b``.

    ``a``/``b`` may be FusionMembers, HF models, configs or descriptor dicts (as produced by
    ``ModelAdapter.describe``). Shapes default to the models' state dicts when models are
    given. ``common_base`` says whether both are fine-tunes of one base checkpoint (needed
    for task arithmetic); ``None`` means unknown.
    """
    da = a if (isinstance(a, dict) and "hidden_size" in a and "family" in a) else describe_any(a, tokenizer_a)
    db = b if (isinstance(b, dict) and "hidden_size" in b and "family" in b) else describe_any(b, tokenizer_b)
    if tokenizer_a is not None:
        da = dict(da, tokenizer=tokenizer_a)
    if tokenizer_b is not None:
        db = dict(db, tokenizer=tokenizer_b)
    if shapes_a is None and isinstance(a, (nn.Module, FusionMember)):
        shapes_a = shape_signature(a.model if isinstance(a, FusionMember) else a)
    if shapes_b is None and isinstance(b, (nn.Module, FusionMember)):
        shapes_b = shape_signature(b.model if isinstance(b, FusionMember) else b)

    checks = [
        _eq("family", da["family"], db["family"]),
        _eq("hidden_size", da["hidden_size"], db["hidden_size"]),
        _eq("num_layers", da["num_layers"], db["num_layers"]),
        _eq("attention_heads", (da["num_attention_heads"], da["num_key_value_heads"], da["head_dim"]),
            (db["num_attention_heads"], db["num_key_value_heads"], db["head_dim"])),
        _eq("intermediate_size", da["intermediate_size"], db["intermediate_size"]),
        _eq("vocab_size", da["vocab_size"], db["vocab_size"]),
        _eq("norm_scheme", (da["norm"], da["qk_norm"]), (db["norm"], db["qk_norm"])),
        _eq("positional_scheme", da["positional"], db["positional"]),
        _eq("attention_features", da["attention"], db["attention"]),
        _eq("mlp_structure", da["mlp"], db["mlp"]),
    ]
    ta, tb = da.get("tokenizer"), db.get("tokenizer")
    if ta and tb and ta.get("vocab_size") is not None and ta.get("vocab_size") != tb.get("vocab_size"):
        checks.append(Check("tokenizer", False, f"different vocabularies: {ta.get('kind')}/{ta.get('vocab_size')} vs "
                                                f"{tb.get('kind')}/{tb.get('vocab_size')}"))
    elif not ta or not tb or not ta.get("sha256") or not tb.get("sha256"):
        checks.append(Check("tokenizer", False, "tokenizer identity unverified (no content hash on one or both sides)"))
    else:
        checks.append(Check("tokenizer", ta["sha256"] == tb["sha256"],
                            f"{ta.get('kind')}/{ta.get('vocab_size')} sha {ta['sha256'][:12]} vs "
                            f"{tb.get('kind')}/{tb.get('vocab_size')} sha {tb['sha256'][:12]}"))
    if shapes_a is None or shapes_b is None:
        checks.append(Check("state_dict_shapes", False, "state-dict shapes not supplied; cannot verify one-to-one tensors"))
    else:
        ka, kb = set(shapes_a), set(shapes_b)
        diff = sorted(ka ^ kb)
        mism = sorted(k for k in ka & kb if list(shapes_a[k]) != list(shapes_b[k]))
        ok = not diff and not mism
        detail = "identical keys and shapes" if ok else (
            f"{len(diff)} keys only on one side (e.g. {diff[:3]}); {len(mism)} shape mismatches (e.g. "
            + ", ".join(f"{k}: {shapes_a[k]} vs {shapes_b[k]}" for k in mism[:3]) + ")")
        checks.append(Check("state_dict_shapes", ok, detail))

    failed = [c for c in checks if not c.ok]
    weight_reasons = [f"{c.name} differs: {c.detail}" for c in failed]
    methods: Dict[str, MethodVerdict] = {}
    ws_ok = not failed
    methods["weight_averaging"] = MethodVerdict(
        "weight_averaging", ws_ok,
        ["same architecture, shapes, tokenizer, norm and positional scheme"] if ws_ok else weight_reasons,
        ["identical parameter semantics (shared lineage or permutation alignment)"])
    ta_reasons = list(weight_reasons)
    if ws_ok and common_base is False:
        ta_reasons.append("models are not fine-tunes of a common base; task vectors are undefined")
    elif ws_ok and common_base is None:
        ta_reasons.append("common base checkpoint not established; supply common_base=True with the base")
    methods["task_arithmetic"] = MethodVerdict("task_arithmetic", ws_ok and common_base is True,
                                               ta_reasons if ta_reasons else ["shared base; task vectors defined"],
                                               ["base checkpoint", "per-task scaling coefficients"])
    sym = []
    if ws_ok:
        sym = (["expert order (with router rows)", "hidden units inside each expert (gate/up pairs + down rows)"]
               if da["mlp"]["kind"].startswith("moe") else ["MLP hidden units (gate/up rows + down columns)"])
    methods["permutation_aligned_merge"] = MethodVerdict(
        "permutation_aligned_merge", ws_ok,
        ([f"permutation symmetries removable: {', '.join(sym)}"] if ws_ok else weight_reasons),
        ["Hungarian matching of experts / units on weight correlation"])

    tok_note = ("tokenizers differ: align by character offsets (causal: receiver token reads donor tokens ending "
                "at or before it)") if not next(c for c in checks if c.name == "tokenizer").ok else "shared tokenizer"
    proj = f"learned projections {da['hidden_size']} <-> {db['hidden_size']}"
    methods["hidden_state_bridge"] = MethodVerdict(
        "hidden_state_bridge", True, ["decoder hidden states are accessible on both sides", tok_note],
        [proj, "gated adapters or gated cross-attention initialised at zero gate", "both models resident at runtime"])
    moe_a, moe_b = da["mlp"]["kind"].startswith("moe"), db["mlp"]["kind"].startswith("moe")
    methods["expert_transplant"] = MethodVerdict(
        "expert_transplant", moe_a or moe_b,
        ([f"MoE receiver available ({'a' if moe_a else 'b'})", "donor MLP blocks become extra experts behind projections"]
         if (moe_a or moe_b) else ["neither model has a mixture-of-experts layer to extend"]),
        [proj, "router extension that leaves routing unchanged at initialisation"])
    methods["layer_interleave"] = MethodVerdict(
        "layer_interleave", True,
        ["donor blocks run in their own positional scheme on receiver positions behind projections", tok_note],
        [proj, "residual gate initialised at zero"])
    methods["output_ensemble"] = MethodVerdict(
        "output_ensemble", True, ["reference baseline only; not a neural integration"], [])
    return CompatReport(a=f"{da['family']}:{da['hidden_size']}x{da['num_layers']}",
                        b=f"{db['family']}:{db['hidden_size']}x{db['num_layers']}", checks=checks, methods=methods)


# ---------------------------------------------------------------------------
# Weight-space operations (refuse unless the analyzer allows them)
# ---------------------------------------------------------------------------

def _require(report: CompatReport, method: str) -> None:
    if not report.allowed(method):
        raise IncompatibleMergeError(f"{method} refused for {report.a} vs {report.b}: " + "; ".join(report.reasons(method)))


def average_state_dicts(sd_a: Dict[str, torch.Tensor], sd_b: Dict[str, torch.Tensor], report: CompatReport,
                        alpha: float = 0.5) -> Dict[str, torch.Tensor]:
    """``alpha * a + (1 - alpha) * b``; raises IncompatibleMergeError when not allowed."""
    _require(report, "weight_averaging")
    if set(sd_a) != set(sd_b) or any(sd_a[k].shape != sd_b[k].shape for k in sd_a):
        raise IncompatibleMergeError("state dicts do not match the analysed shapes")
    return {k: (alpha * sd_a[k].float() + (1 - alpha) * sd_b[k].float()).to(sd_a[k].dtype) for k in sd_a}


def task_arithmetic(base: Dict[str, torch.Tensor], finetuned: Sequence[Dict[str, torch.Tensor]],
                    reports: Sequence[CompatReport], scales: Sequence[float]) -> Dict[str, torch.Tensor]:
    """``base + sum_i s_i (ft_i - base)``; every report must allow task arithmetic."""
    for r in reports:
        _require(r, "task_arithmetic")
    out = {k: v.clone().float() for k, v in base.items()}
    for sd, s in zip(finetuned, scales):
        if set(sd) != set(base):
            raise IncompatibleMergeError("fine-tuned state dict keys differ from base")
        for k in out:
            out[k] += s * (sd[k].float() - base[k].float())
    return {k: v.to(base[k].dtype) for k, v in out.items()}


def merge_members(a: Any, b: Any, alpha: float = 0.5, align: bool = True, **analyze_kw) -> Tuple[Dict[str, torch.Tensor], CompatReport, Dict[str, Any]]:
    """Analyze, optionally permutation-align ``b`` to ``a``, then average. Refuses incompatible pairs."""
    report = analyze_compatibility(a, b, **analyze_kw)
    _require(report, "weight_averaging")
    ma = a.model if isinstance(a, FusionMember) else a
    mb = b.model if isinstance(b, FusionMember) else b
    sd_a, sd_b = ma.state_dict(), mb.state_dict()
    info: Dict[str, Any] = {"aligned": False}
    if align:
        _require(report, "permutation_aligned_merge")
        sd_b, info = permutation_align(ma, sd_a, sd_b)
        info["aligned"] = True
    return average_state_dicts(sd_a, sd_b, report, alpha), report, info


# ---------------------------------------------------------------------------
# Permutation alignment
# ---------------------------------------------------------------------------

def _hungarian_max(sim: np.ndarray) -> np.ndarray:
    from scipy.optimize import linear_sum_assignment
    rows, cols = linear_sum_assignment(-sim)
    perm = np.empty(sim.shape[0], dtype=np.int64)
    perm[rows] = cols
    return perm


def _corr(x: torch.Tensor, y: torch.Tensor) -> np.ndarray:
    x = x.float() - x.float().mean(1, keepdim=True)
    y = y.float() - y.float().mean(1, keepdim=True)
    x = x / x.norm(dim=1, keepdim=True).clamp(min=1e-12)
    y = y / y.norm(dim=1, keepdim=True).clamp(min=1e-12)
    return (x @ y.T).numpy()


def permutation_align(model_a: nn.Module, sd_a: Dict[str, torch.Tensor], sd_b: Dict[str, torch.Tensor]):
    adapter = get_adapter(model_a)
    n = adapter.num_layers(model_a)
    if adapter.is_moe(model_a):
        return align_moe_experts(sd_a, sd_b, n)
    return align_dense_mlp_neurons(sd_a, sd_b, n)


def align_moe_experts(sd_a: Dict[str, torch.Tensor], sd_b: Dict[str, torch.Tensor], num_layers: int,
                      prefix: str = "model.layers", align_units: bool = True):
    """Permute ``sd_b``'s experts (and their router rows) per layer to best match ``sd_a``.

    Experts are matched on concatenated (router row, gate_up, down) weights; then hidden
    units inside matched experts are matched on (gate col, up col, biases, down row).
    The result computes the same function as ``sd_b`` (up to float summation order).
    """
    out = {k: v.clone() for k, v in sd_b.items()}
    perms: Dict[str, Any] = {"expert_perms": [], "unit_perms": []}
    for l in range(num_layers):
        p = f"{prefix}.{l}.mlp"
        gu_a, gu_b = sd_a[f"{p}.experts.gate_up_proj"], out[f"{p}.experts.gate_up_proj"]
        dn_a, dn_b = sd_a[f"{p}.experts.down_proj"], out[f"{p}.experts.down_proj"]
        ra, rb = sd_a[f"{p}.router.weight"], out[f"{p}.router.weight"]
        E = gu_a.shape[0]
        fa = torch.cat([ra, gu_a.reshape(E, -1), dn_a.reshape(E, -1)], 1)
        fb = torch.cat([rb, gu_b.reshape(E, -1), dn_b.reshape(E, -1)], 1)
        perm = torch.as_tensor(_hungarian_max(_corr(fa, fb)))
        for name in ("experts.gate_up_proj", "experts.gate_up_proj_bias", "experts.down_proj",
                     "experts.down_proj_bias", "router.weight", "router.bias"):
            out[f"{p}.{name}"] = out[f"{p}.{name}"][perm].clone()
        perms["expert_perms"].append(perm.tolist())
        if align_units:
            layer_units = []
            for e in range(E):
                gua, gub = sd_a[f"{p}.experts.gate_up_proj"][e], out[f"{p}.experts.gate_up_proj"][e]   # (H, 2I)
                ba, bb = sd_a[f"{p}.experts.gate_up_proj_bias"][e], out[f"{p}.experts.gate_up_proj_bias"][e]
                da_, db_ = sd_a[f"{p}.experts.down_proj"][e], out[f"{p}.experts.down_proj"][e]          # (I, H)
                ua = torch.cat([gua[:, 0::2].T, gua[:, 1::2].T, ba[0::2, None], ba[1::2, None], da_], 1)
                ub = torch.cat([gub[:, 0::2].T, gub[:, 1::2].T, bb[0::2, None], bb[1::2, None], db_], 1)
                up = torch.as_tensor(_hungarian_max(_corr(ua, ub)))
                cols = torch.stack([2 * up, 2 * up + 1], 1).reshape(-1)
                out[f"{p}.experts.gate_up_proj"][e] = gub[:, cols].clone()
                out[f"{p}.experts.gate_up_proj_bias"][e] = bb[cols].clone()
                out[f"{p}.experts.down_proj"][e] = db_[up].clone()
                layer_units.append(up.tolist())
            perms["unit_perms"].append(layer_units)
    return out, perms


def align_dense_mlp_neurons(sd_a: Dict[str, torch.Tensor], sd_b: Dict[str, torch.Tensor], num_layers: int,
                            prefix: str = "model.layers"):
    """Permute dense SwiGLU MLP hidden units of ``sd_b`` to match ``sd_a`` (function-preserving)."""
    out = {k: v.clone() for k, v in sd_b.items()}
    perms = []
    for l in range(num_layers):
        p = f"{prefix}.{l}.mlp"
        fa = torch.cat([sd_a[f"{p}.gate_proj.weight"], sd_a[f"{p}.up_proj.weight"], sd_a[f"{p}.down_proj.weight"].T], 1)
        fb = torch.cat([out[f"{p}.gate_proj.weight"], out[f"{p}.up_proj.weight"], out[f"{p}.down_proj.weight"].T], 1)
        perm = torch.as_tensor(_hungarian_max(_corr(fa, fb)))
        out[f"{p}.gate_proj.weight"] = out[f"{p}.gate_proj.weight"][perm].clone()
        out[f"{p}.up_proj.weight"] = out[f"{p}.up_proj.weight"][perm].clone()
        out[f"{p}.down_proj.weight"] = out[f"{p}.down_proj.weight"][:, perm].clone()
        perms.append(perm.tolist())
    return out, {"unit_perms": perms}


def permute_moe_experts(sd: Dict[str, torch.Tensor], num_layers: int, generator: torch.Generator,
                        prefix: str = "model.layers") -> Dict[str, torch.Tensor]:
    """Randomly re-index experts (and router rows): same function, different parameter order."""
    out = {k: v.clone() for k, v in sd.items()}
    for l in range(num_layers):
        p = f"{prefix}.{l}.mlp"
        E = out[f"{p}.router.weight"].shape[0]
        perm = torch.randperm(E, generator=generator)
        for name in ("experts.gate_up_proj", "experts.gate_up_proj_bias", "experts.down_proj",
                     "experts.down_proj_bias", "router.weight", "router.bias"):
            out[f"{p}.{name}"] = out[f"{p}.{name}"][perm].clone()
    return out


# ---------------------------------------------------------------------------
# Full-scale descriptors (analytic; built from configs, never from weights)
# ---------------------------------------------------------------------------

def full_scale_configs() -> Dict[str, Dict[str, Any]]:
    """Config dicts of the two full-scale models: the MoE side from the vendored, pinned
    config; the dense side from its published architecture hyper-parameters."""
    import json
    from vincent.gptoss.spec import SPEC_DIR
    moe = json.loads((SPEC_DIR / "config.json").read_text())
    dense = {"model_type": "qwen3", "hidden_size": 5120, "num_hidden_layers": 64, "num_attention_heads": 64,
             "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 25600, "vocab_size": 151936,
             "rope_theta": 1000000.0, "rms_norm_eps": 1e-6, "tie_word_embeddings": False, "attention_bias": False,
             "max_position_embeddings": 40960, "hidden_act": "silu"}
    return {"dense_qwen3_32b_class": dense, "moe_gpt_oss_20b_class": moe}


def full_scale_tokenizers() -> Dict[str, Dict[str, Any]]:
    """Tokenizer identities at full scale. Content hashes are not available offline for the
    dense side, so equality cannot be proven; vocab sizes already differ."""
    return {"dense_qwen3_32b_class": {"kind": "byte_bpe", "vocab_size": 151936, "sha256": None},
            "moe_gpt_oss_20b_class": {"kind": "byte_bpe", "vocab_size": 201088, "sha256": None}}


def meta_shapes(config: Dict[str, Any]) -> Dict[str, List[int]]:
    """Exact state-dict shapes by instantiating the HF model on the meta device (no memory)."""
    import transformers
    cfg = dict(config)
    mt = cfg.pop("model_type")
    cfg.pop("quantization_config", None)
    hf_cfg = transformers.AutoConfig.for_model(mt, **cfg)
    with torch.device("meta"):
        model = transformers.AutoModelForCausalLM.from_config(hf_cfg)
    return shape_signature(model)


def analyze_full_scale() -> Dict[str, Any]:
    cfgs, toks = full_scale_configs(), full_scale_tokenizers()
    (na, ca), (nb, cb) = list(cfgs.items())
    sa, sb = meta_shapes(ca), meta_shapes(cb)
    rep = analyze_compatibility(get_adapter(ca["model_type"]).describe(ca), get_adapter(cb["model_type"]).describe(cb),
                                shapes_a=sa, shapes_b=sb, tokenizer_a=toks[na], tokenizer_b=toks[nb])
    params_a = int(sum(int(np.prod(s)) for s in sa.values()))
    params_b = int(sum(int(np.prod(s)) for s in sb.values()))
    shared_keys = sorted(set(sa) & set(sb))
    same_shape = [k for k in shared_keys if sa[k] == sb[k]]
    return {"a": na, "b": nb, "report": rep.to_dict(), "params_a": params_a, "params_b": params_b,
            "num_tensors_a": len(sa), "num_tensors_b": len(sb), "shared_tensor_names": len(shared_keys),
            "shared_names_with_identical_shape": len(same_shape),
            "identical_shape_examples": same_shape[:6]}

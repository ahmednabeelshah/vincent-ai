"""GPT-OSS-20B adapter-training pipeline: prerequisites, loading, data, training, export (G06/G12/G14).

Used by ``notebooks/vincent_gptoss_20b_v1.ipynb``. Every step that needs something this
repository cannot provide (weights, real tokenizer, GPU, receipts) checks for it first and
returns a blocker instead of improvising.

Loading:
  expert_storage="bf16"   transformers loads the official MXFP4 checkpoint with
                          ``Mxfp4Config(dequantize=True)``: experts become BF16 once.
  expert_storage="mxfp4"  meta-device model; non-expert tensors loaded from safetensors;
                          experts stay packed as ``MXFP4Experts`` (never materialized in BF16).
Both paths are checked on CPU against each other with a checkpoint in the official layout.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import torch

from vincent.gptoss import PINNED_REVISION
from vincent.gptoss import harmony as HM
from vincent.gptoss.adapters import (AdapterConfig, adapter_state_dict, apply_adapters, merge_adapters,
                                     to_hf_experts)
from vincent.gptoss.mxfp4 import MXFP4Experts, quantize
from vincent.gptoss.spec import SPEC_DIR, load_provenance

QUANT_CONFIG = {"quant_method": "mxfp4", "modules_to_not_convert": [
    "model.layers.*.self_attn", "model.layers.*.mlp.router", "model.embed_tokens", "lm_head"]}


# ------------------------------------------------------------------ prerequisites
def check_model_dir(model_dir, spec_dir: Path = SPEC_DIR) -> List[str]:
    """Blockers for using ``model_dir`` as the pinned GPT-OSS-20B checkpoint."""
    d = Path(model_dir)
    if not d.is_dir():
        return [f"model directory {d} does not exist (weights are downloaded only on the GPU host)"]
    prov = load_provenance(spec_dir)
    out = []
    for f in ("config.json", "generation_config.json", "model.safetensors.index.json", "tokenizer_config.json",
              "chat_template.jinja"):
        p = d / f
        if not p.exists():
            out.append(f"{f} missing")
        elif hashlib.sha256(p.read_bytes()).hexdigest() != prov["vendored_files_sha256"].get(f):
            out.append(f"{f} differs from the pinned revision {PINNED_REVISION[:12]}")
    if not (d / "tokenizer.json").exists():
        out.append("tokenizer.json missing")
    if not (d / "LICENSE").exists():
        out.append("LICENSE missing")
    idx = d / "model.safetensors.index.json"
    if idx.exists():
        shards = set(json.loads(idx.read_text())["weight_map"].values())
        missing = [s for s in shards if not (d / s).exists()]
        if missing:
            out.append(f"weight shards missing: {sorted(missing)}")
    return out


def contamination_passed(man: Dict[str, Any]) -> bool:
    """True only if the manifest records frozen-set checks and every contamination report passed."""
    c = man.get("contamination") or {}
    if "passed" in c:
        return bool(c["passed"])
    reports = [r for grp in ("frozen", "internal_ood") for r in (c.get(grp) or {}).values()]
    return bool(c.get("frozen_checked")) and bool(reports) and all(r.get("passed") for r in reports)


def check_dataset(manifest_path) -> List[str]:
    p = Path(manifest_path)
    if not p.exists():
        return [f"dataset manifest {p} missing"]
    man = json.loads(p.read_text())
    out = []
    files = man.get("files") or {}
    if not files:
        out.append("dataset manifest lists no files")
    for name, info in files.items():
        rel = info.get("path", name) if isinstance(info, dict) else name
        want = info.get("sha256") if isinstance(info, dict) else info
        f = p.parent / rel
        if not f.exists():
            out.append(f"{rel} missing")
        elif hashlib.sha256(f.read_bytes()).hexdigest() != want:
            out.append(f"{rel} sha256 mismatch")
    if not contamination_passed(man):
        out.append("dataset manifest does not record a passing contamination check")
    return out


def dataset_binding(manifest_path) -> Dict[str, Any]:
    """The dataset part of a training config (bound into receipts and checkpoints)."""
    man = json.loads(Path(manifest_path).read_text())
    f = man["files"]
    return {"manifest_sha256": hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
            "train_sha256": f["train"]["sha256"], "validation_sha256": f["validation"]["sha256"],
            "rows": {k: v.get("rows") for k, v in f.items()}}


# ------------------------------------------------------------------ official-layout checkpoints
def save_official_layout(model, out_dir, extra_config: Optional[Dict] = None) -> Path:
    """Write a model in the official checkpoint layout (MXFP4 blocks/scales for experts, BF16 rest).
    Used to build tiny CPU fixtures that exercise the real loading code paths."""
    from safetensors.torch import save_file
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sd = {}
    for n, p in model.state_dict().items():
        if n.endswith(("experts.gate_up_proj", "experts.down_proj")):
            b, s = quantize(p)
            sd[n + "_blocks"], sd[n + "_scales"] = b, s
        else:
            sd[n] = p.detach().to(torch.bfloat16).contiguous()
    save_file(sd, str(out / "model.safetensors"))
    cfg = model.config.to_dict()
    cfg.update({"quantization_config": QUANT_CONFIG, "architectures": ["GptOssForCausalLM"]})
    cfg.update(extra_config or {})
    (out / "config.json").write_text(json.dumps(cfg, indent=1, default=str))
    return out


def _tensor_sources(model_dir: Path) -> Dict[str, Path]:
    idx = model_dir / "model.safetensors.index.json"
    if idx.exists():
        return {k: model_dir / v for k, v in json.loads(idx.read_text())["weight_map"].items()}
    from safetensors import safe_open
    f = model_dir / "model.safetensors"
    with safe_open(str(f), "pt") as h:
        return {k: f for k in h.keys()}


def load_model(model_dir, expert_storage: str = "bf16", device: str = "cpu", dtype=torch.bfloat16,
               compute_dtype=None):
    from transformers import GptOssConfig, GptOssForCausalLM, Mxfp4Config
    model_dir = Path(model_dir)
    if expert_storage == "bf16":
        m = GptOssForCausalLM.from_pretrained(model_dir, quantization_config=Mxfp4Config(dequantize=True),
                                              dtype=dtype, attn_implementation="eager", device_map=device)
        # Some transformers releases (e.g. 5.8) dequantize experts to BF16 whatever dtype was requested. Every MXFP4
        # value (E2M1 x 2^k) is exact in BF16, so upcasting is lossless; downcasting follows the caller's request.
        casts = []
        for n, p in m.named_parameters():
            if p.is_floating_point() and p.dtype != dtype:
                casts.append((n, str(p.dtype)))
                p.data = p.data.to(dtype)
        m._vincent_load_casts = casts
        return m
    if expert_storage != "mxfp4":
        raise ValueError(expert_storage)
    from safetensors import safe_open
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssRotaryEmbedding
    cfg = GptOssConfig.from_pretrained(model_dir)
    cfg._attn_implementation = "eager"
    if hasattr(cfg, "quantization_config"):
        delattr(cfg, "quantization_config")
    with torch.device("meta"):
        m = GptOssForCausalLM(cfg)
    src = _tensor_sources(model_dir)
    handles: Dict[Path, Any] = {}

    def get(name):
        f = src[name]
        if f not in handles:
            handles[f] = safe_open(str(f), "pt", device=device)
        return handles[f].get_tensor(name)

    for i, layer in enumerate(m.model.layers):
        pre = f"model.layers.{i}.mlp.experts."
        stock = layer.mlp.experts  # swiglu constants live on the stock module in every supported transformers version
        layer.mlp.experts = MXFP4Experts(
            get(pre + "gate_up_proj_blocks"), get(pre + "gate_up_proj_scales"), get(pre + "gate_up_proj_bias").to(dtype),
            get(pre + "down_proj_blocks"), get(pre + "down_proj_scales"), get(pre + "down_proj_bias").to(dtype),
            alpha=float(stock.alpha), limit=float(stock.limit), compute_dtype=compute_dtype or dtype)
    state = {}
    for n, p in m.named_parameters():
        if ".mlp.experts." in n:
            continue
        state[n] = get(n).to(dtype)
    m.load_state_dict(state, strict=False, assign=True)
    m.model.rotary_emb = GptOssRotaryEmbedding(cfg, device=device) if "device" in GptOssRotaryEmbedding.__init__.__code__.co_varnames else GptOssRotaryEmbedding(cfg).to(device)
    left = [n for n, t in list(m.named_parameters()) + list(m.named_buffers()) if t.is_meta]
    if left:
        raise RuntimeError(f"tensors left on meta after packed load: {left[:5]}")
    keep_fp32 = getattr(m, "_keep_in_fp32_modules", None) or []
    for n, mod in m.named_modules():
        if any(n.endswith(k) for k in keep_fp32):
            mod.to(torch.float32)
    return m.eval()


# ------------------------------------------------------------------ data
def read_jsonl(path) -> List[Dict[str, Any]]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def encode_rows(rows: Sequence[Dict[str, Any]], tokenizer, seq_len: int, special_ids=None, *, workers=1) -> Dict[str, Any]:
    """Encode in deterministic order; parallel fast tokenizers are worker-local copies.

    Slow or custom tokenizers use the original single-worker path. All examples
    retain the same rejection and assistant-only supervision rules.
    """
    import copy
    import threading
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    from vincent.gptoss.cpu_accel import worker_count

    nworkers = worker_count(workers)
    local = threading.local()

    def one(r):
        tok = tokenizer
        if nworkers > 1 and getattr(tokenizer, "is_fast", False):
            if not hasattr(local, "tokenizer"):
                local.tokenizer = copy.deepcopy(tokenizer)
            tok = local.tokenizer
        try:
            return HM.encode_example(r, tok, special_ids)
        except ValueError:
            return None

    def serial_or_parallel():
        if nworkers == 1 or not getattr(tokenizer, "is_fast", False):
            yield from map(one, rows)
            return
        with ThreadPoolExecutor(max_workers=nworkers) as pool:
            for start in range(0, len(rows), 128):
                yield from pool.map(one, rows[start:start+128])

    kept, too_long, no_sup = [], [], 0
    for i, ex in enumerate(serial_or_parallel()):
        if ex is None:
            no_sup += 1
        elif len(ex["input_ids"]) > seq_len:
            too_long.append(i)
        else:
            kept.append(ex)
    lens = np.fromiter((len(e["input_ids"]) for e in kept), dtype=np.int64, count=len(kept))
    supervised = sum(int(np.count_nonzero(np.asarray(e["labels"], dtype=np.int64) != -100)) for e in kept)
    return {"examples": kept, "excluded_too_long": too_long, "excluded_unsupervised": no_sup,
            "stats": {"n": len(kept), "max_len": int(lens.max()) if lens.size else 0,
                      "mean_len": float(lens.sum()) / max(len(lens), 1), "supervised_tokens": supervised}}


# ------------------------------------------------------------------ export / merge
@torch.no_grad()
def export_adapters(model, out_dir, adapter_cfg: AdapterConfig, meta: Dict[str, Any]) -> Dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sd = adapter_state_dict(model)
    torch.save(sd, out / "adapters.pt")
    digest = hashlib.sha256((out / "adapters.pt").read_bytes()).hexdigest()
    man = {"schema": "vincent.gptoss.adapters/v1", "adapter_config": adapter_cfg.to_json(), "sha256": digest,
           "tensors": {k: list(v.shape) for k, v in sd.items()}, "base": {"revision": PINNED_REVISION}, **meta}
    (out / "adapter_manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True, default=str))
    return man


@torch.no_grad()
def save_dense(model, out_dir) -> Dict[str, Any]:
    """Save a model whose experts are dense (BF16/FP32) in the stock layout and check every tensor was written.

    Some transformers releases (e.g. 5.8) keep the MXFP4 load converters (blocks+scales -> gate_up_proj/down_proj)
    on the model and run them in reverse on save, which silently drops the dense expert weights. They are
    suspended here because the experts are no longer MXFP4."""
    out_dir = Path(out_dir)
    convs = getattr(model, "_weight_conversions", None)
    suspended = []
    if convs:
        keep = []
        for c in convs:
            src = " ".join(map(str, getattr(c, "source_patterns", []) or []))
            (suspended if ("_blocks" in src or "_scales" in src) else keep).append(c)
        model._weight_conversions = keep
    try:
        model.save_pretrained(out_dir)
    finally:
        if convs is not None:
            model._weight_conversions = convs
    written = set(_tensor_sources(out_dir))
    tied = set()
    if getattr(model.config, "tie_word_embeddings", False):
        tied.add("lm_head.weight")
    missing = sorted(k for k in model.state_dict() if k not in written and k not in tied)
    if missing:
        raise RuntimeError(f"save dropped {len(missing)} tensors, e.g. {missing[:4]}")
    return {"dir": str(out_dir), "tensors": len(written), "suspended_converters": len(suspended)}


def _merge_targets(model) -> set:
    """Normalized names of the tensors a merge is allowed to change (adapted attention weights and the expert
    weights of adapted expert blocks)."""
    from vincent.gptoss.adapters import LoRALinear
    out = set()
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            out.add(f"{name}.weight")
        elif getattr(mod, "adapter", None) is not None and hasattr(mod, "gate_up_proj"):
            out.update({f"{name}.gate_up_proj", f"{name}.down_proj"})
    return out


def _untouched_digests(model, targets: set) -> Dict[str, str]:
    """SHA-256 of every parameter and buffer outside ``targets`` and outside the adapters, keyed by its name with
    the LoRA wrapper (``.base.``) removed, so names line up before and after a merge."""
    out = {}
    for name, t in list(model.named_parameters()) + list(model.named_buffers()):
        n = name.replace(".base.", ".")
        if n in targets or ".lora_" in n or ".adapter." in n:
            continue
        a = t.detach().contiguous().cpu()
        h = hashlib.sha256(f"{tuple(a.shape)}|{a.dtype}|".encode())
        if a.numel():
            h.update(a.reshape(-1).view(torch.uint8).numpy().tobytes())
        out[n] = h.hexdigest()
    return out


@torch.no_grad()
def verify_merge(model, batches: Iterable[Dict[str, torch.Tensor]], atol: float, out_dir=None,
                 reload: bool = True) -> Dict[str, Any]:
    """Merge adapters in place and verify the merged model against the adapted one.

    Gated (all must hold; ``atol`` is applied as given):
    1. ``max_abs_diff_merge``: logits of the merged model, run with the adapted model's expert routing replayed,
       against the adapted model's logits. Replay isolates the merge. In BF16, two runs of equivalent models can
       send a near-tied token to different experts, a discrete jump that says nothing about the merge; it is
       measured (``max_abs_diff_natural_routing``, ``routing_flips``) and reported, not gated.
    2. Every tensor the merge must not change (router, norms, embeddings, head, sinks, biases, unadapted weights)
       is bitwise identical before and after (SHA-256).
    3. With ``out_dir`` and ``reload``: the reloaded model holds bitwise the same tensors and its logits agree with
       the merged model within ``atol``.
    ``merge.delta_lost`` reports how much of each delta the BF16 rounding of the merged weights removed."""
    from vincent.gptoss import routing as RT
    model.eval()
    batches = list(batches)
    targets = _merge_targets(model)
    before_digests = _untouched_digests(model, targets)
    with RT.RoutingReplay(model) as rec_adapted:
        before = [model(input_ids=b["input_ids"]).logits.float() for b in batches]
    stats = merge_adapters(model)
    to_hf_experts(model)
    after_digests = _untouched_digests(model, targets)
    changed = sorted(n for n in set(before_digests) | set(after_digests)
                     if before_digests.get(n) != after_digests.get(n))
    with RT.RoutingReplay(model, rec_adapted.recording):
        forced = [model(input_ids=b["input_ids"]).logits.float() for b in batches]
    with RT.RoutingReplay(model) as rec_merged:
        natural = [model(input_ids=b["input_ids"]).logits.float() for b in batches]
    d_merge = max(float((a - b).abs().max()) for a, b in zip(before, forced))
    d_nat = max(float((a - b).abs().max()) for a, b in zip(before, natural))
    res: Dict[str, Any] = {
        "max_abs_diff_merge": d_merge, "atol": atol, "routing": "replayed from the adapted model",
        "max_abs_diff_natural_routing": d_nat,
        "routing_flips": RT.routing_flips(rec_adapted.recording, rec_merged.recording),
        "untouched_tensors": len(before_digests), "untouched_changed": changed, "merge": stats}
    if out_dir is not None:
        res["save"] = save_dense(model, out_dir)
        res["saved"] = str(out_dir)
    if out_dir is not None and reload:
        from transformers import GptOssForCausalLM
        re = GptOssForCausalLM.from_pretrained(out_dir, attn_implementation="eager", dtype=model.dtype).eval()
        theirs = re.state_dict()
        res["reload_tensor_mismatches"] = sorted(
            k for k, v in model.state_dict().items() if k not in theirs or not torch.equal(v.cpu(), theirs[k].cpu()))
        dev = next(re.parameters()).device
        again = [re(input_ids=b["input_ids"].to(dev)).logits.float() for b in batches]
        res["max_abs_diff_reload"] = max(float((a.cpu() - b.cpu()).abs().max()) for a, b in zip(natural, again))
    res["reload_checked"] = "max_abs_diff_reload" in res
    res["passed"] = (d_merge <= atol and not changed and not res.get("reload_tensor_mismatches")
                     and res.get("max_abs_diff_reload", 0.0) <= atol)
    return res

"""Checkpoints for Vincent's own weights, pinned by a hash manifest.

A checkpoint is a directory with ``manifest.json``:
  {"format": "vincent-tinylm" | "hf", "files": {relpath: sha256}, "config": {...}, "training": {...}, "created": ...}
The registry pins a version by ``manifest_sha256`` (SHA-256 of the manifest bytes); loading re-hashes every listed file
and refuses on any mismatch, missing or unlisted weight file (`CheckpointError`).

  save_tinylm / load_tinylm        TinyLM (CPU) checkpoints: weights.safetensors (no pickle). Legacy weights.pt is
                                   refused unless allow_pickle=True (never from the serving path)
  write_manifest / verify          any directory (e.g. an HF save_pretrained output)
  merge_lora_hf                    PEFT LoRA adapter + HF base -> merged HF checkpoint with manifest (CPU-capable)
  vllm_serving                     vLLM command + registry entry to serve a merged checkpoint or base+adapter (no GPU here)
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

MANIFEST = "manifest.json"
WEIGHT_SUFFIXES = (".pt", ".bin", ".safetensors", ".pth", ".gguf")


class CheckpointError(RuntimeError):
    pass


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(directory: Path, fmt: str, config: Optional[Dict[str, Any]] = None,
                   training: Optional[Dict[str, Any]] = None) -> str:
    """Hash every file in the directory (except the manifest); returns the manifest's own SHA-256."""
    d = Path(directory)
    files = {str(p.relative_to(d)): _sha(p) for p in sorted(d.rglob("*")) if p.is_file() and p.name != MANIFEST}
    manifest = {"format": fmt, "files": files, "config": config or {}, "training": training or {},
                "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    raw = json.dumps(manifest, indent=2, sort_keys=True).encode()
    (d / MANIFEST).write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def verify(directory: Path, manifest_sha256: Optional[str] = None, fmt: Optional[str] = None) -> Dict[str, Any]:
    d = Path(directory)
    try:
        raw = (d / MANIFEST).read_bytes()
    except OSError:
        raise CheckpointError(f"{d}: no {MANIFEST}") from None
    if manifest_sha256 is not None and hashlib.sha256(raw).hexdigest() != manifest_sha256:
        raise CheckpointError(f"{d}: manifest hash does not match the registry pin")
    m = json.loads(raw)
    if fmt is not None and m.get("format") != fmt:
        raise CheckpointError(f"{d}: expected format {fmt}, found {m.get('format')}")
    for rel, digest in m["files"].items():
        p = (d / rel).resolve()
        if d.resolve() not in p.parents or not p.is_file() or _sha(p) != digest:
            raise CheckpointError(f"{d}: file {rel} is missing or modified")
    extra = [str(p.relative_to(d)) for p in d.rglob("*")
             if p.is_file() and p.suffix in WEIGHT_SUFFIXES and str(p.relative_to(d)) not in m["files"]]
    if extra:
        raise CheckpointError(f"{d}: unlisted weight files {extra}")
    return m


# ------------------------------------------------------------------------------------------------ TinyLM
def save_tinylm(model, directory: Path, training: Optional[Dict[str, Any]] = None) -> str:
    import dataclasses

    import torch
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    from safetensors.torch import save_file
    sd = {k: v.detach().contiguous().clone() for k, v in model.state_dict().items()}   # no shared storage
    save_file(sd, str(d / "weights.safetensors"))
    cfg = {k: v for k, v in dataclasses.asdict(model.c).items()}
    return write_manifest(d, "vincent-tinylm", {**cfg, "n_params": model.n_params()}, training)


def load_tinylm(directory: Path, manifest_sha256: Optional[str] = None, allow_pickle: bool = False):
    from .tinylm import TinyConfig, TinyLM
    m = verify(directory, manifest_sha256, "vincent-tinylm")
    cfg = {k: v for k, v in m["config"].items() if k in TinyConfig.__dataclass_fields__}
    model = TinyLM(TinyConfig(**cfg))
    d = Path(directory)
    if "weights.safetensors" in m["files"]:
        from safetensors.torch import load_file
        sd = load_file(str(d / "weights.safetensors"), device="cpu")
    elif allow_pickle and "weights.pt" in m["files"]:
        import torch
        sd = torch.load(d / "weights.pt", map_location="cpu", weights_only=True)["model"]
    else:
        raise CheckpointError(f"{d}: no safetensors weights (pickle-based checkpoints are refused)")
    model.load_state_dict(sd, strict=True)
    return model.eval(), m


# ------------------------------------------------------------------------------------------------ HF / LoRA / vLLM
def merge_lora_hf(base_dir: Path, adapter_dir: Path, out_dir: Path, training: Optional[Dict[str, Any]] = None,
                  dtype: str = "float32") -> str:
    """Merge a PEFT LoRA adapter into its HF base (CPU is fine for small models; a 32B merge needs ~70 GB RAM in bf16)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base = AutoModelForCausalLM.from_pretrained(str(base_dir), torch_dtype=getattr(torch, dtype))
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    out = Path(out_dir)
    merged.save_pretrained(str(out), safe_serialization=True)
    AutoTokenizer.from_pretrained(str(base_dir)).save_pretrained(str(out))
    adapter_cfg = json.loads((Path(adapter_dir) / "adapter_config.json").read_text())
    return write_manifest(out, "hf", {"base": str(base_dir), "lora": {k: adapter_cfg.get(k) for k in ("r", "lora_alpha", "target_modules")}},
                          {**(training or {}), "adapter_files": {p.name: _sha(p) for p in sorted(Path(adapter_dir).iterdir()) if p.is_file()}})


def vllm_serving(model_dir: str, served_name: str, *, adapter_dir: Optional[str] = None, port: int = 8000,
                 tensor_parallel: int = 1, max_model_len: int = 32768, api_key_env: str = "VLLM_API_KEY",
                 lora_rank: Optional[int] = None) -> Dict[str, Any]:
    """Command + registry version entry for serving through vLLM (UpstreamBackend). Nothing is launched here.
    With an adapter, `--max-lora-rank` is set from the adapter's rank (read from adapter_config.json when lora_rank is
    None): vLLM's default max is 16, so an r=64 adapter would otherwise be rejected at load time."""
    cmd = ["vllm", "serve", model_dir, "--port", str(port), "--tensor-parallel-size", str(tensor_parallel),
           "--max-model-len", str(max_model_len), "--api-key", f"${api_key_env}"]
    served = served_name
    if adapter_dir:
        if lora_rank is None:
            cfg_path = Path(adapter_dir) / "adapter_config.json"
            if not cfg_path.is_file():
                raise CheckpointError(f"{adapter_dir}: no adapter_config.json; pass lora_rank explicitly")
            lora_rank = int(json.loads(cfg_path.read_text())["r"])
        allowed = (1, 8, 16, 32, 64, 128, 256, 320, 512)
        if lora_rank > allowed[-1]:
            raise CheckpointError(f"LoRA rank {lora_rank} exceeds vLLM's maximum {allowed[-1]}")
        max_rank = next(a for a in allowed if a >= lora_rank)
        cmd += ["--enable-lora", "--max-lora-rank", str(max_rank), "--lora-modules", f"{served_name}-lora={adapter_dir}"]
        served = f"{served_name}-lora"
    else:
        cmd += ["--served-model-name", served_name]
    return {"command": cmd, "registry_version": {"backend": "upstream", "base_url": f"http://127.0.0.1:{port}/v1",
                                                 "served_model": served, "api_key_env": api_key_env}}

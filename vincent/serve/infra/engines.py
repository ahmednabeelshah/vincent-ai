"""vLLM / SGLang integration: OpenAI-compatible client backends, capability detection, launch-command builders,
KV-capacity planning and YAML serving profiles (configs/serve/*.yaml).

Nothing here imports vllm or sglang: detection uses importlib.util.find_spec, and the backends only speak HTTP to the
servers' OpenAI-compatible endpoints (vLLM: `vllm serve`, default port 8000; SGLang: `python -m sglang.launch_server`,
default port 30000), reusing `UpstreamBackend` for /v1/chat/completions SSE streaming.

KV-cache memory per token (bytes) = 2 (K,V) * n_layers * n_kv_heads * head_dim * bytes(kv_dtype).
  Qwen3-32B: 2*64*8*128*2 = 262,144 B (256 KiB) in bf16, 128 KiB in fp8.   Qwen3-8B: 2*36*8*128*2 = 147,456 B (144 KiB).
Token capacity ~= (gpu_mem * utilisation - weights - activation/cuda-graph reserve) / kv_bytes_per_token.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from ..backends import UpstreamBackend

GiB = 1024 ** 3


def detect_engines() -> Dict[str, Dict[str, Any]]:
    """Which serving engines are importable / on PATH (without importing them)."""
    out = {}
    for name, cli in (("vllm", "vllm"), ("sglang", None)):
        spec = importlib.util.find_spec(name)
        out[name] = {"python_package": spec is not None, "cli": bool(cli and shutil.which(cli))}
    try:
        import torch
        out["cuda"] = {"available": bool(torch.cuda.is_available()), "devices": torch.cuda.device_count()}
    except ImportError:
        out["cuda"] = {"available": False, "devices": 0}
    return out


# ---------------------------------------------------------------------- model / GPU specs
@dataclass(frozen=True)
class ArchSpec:
    hf_id: str
    params_b: float
    layers: int
    kv_heads: int
    head_dim: int
    native_ctx: int = 32768

    def kv_bytes_per_token(self, kv_dtype_bytes: float = 2) -> float:
        return 2 * self.layers * self.kv_heads * self.head_dim * kv_dtype_bytes


ARCH = {
    "Qwen/Qwen3-32B": ArchSpec("Qwen/Qwen3-32B", 32.8, 64, 8, 128),
    "Qwen/Qwen3-32B-FP8": ArchSpec("Qwen/Qwen3-32B-FP8", 32.8, 64, 8, 128),
    "Qwen/Qwen3-32B-AWQ": ArchSpec("Qwen/Qwen3-32B-AWQ", 32.8, 64, 8, 128),
    "Qwen/Qwen3-8B": ArchSpec("Qwen/Qwen3-8B", 8.2, 36, 8, 128),
    "Qwen/Qwen3-8B-AWQ": ArchSpec("Qwen/Qwen3-8B-AWQ", 8.2, 36, 8, 128),
    "Qwen/Qwen3-1.7B": ArchSpec("Qwen/Qwen3-1.7B", 2.0, 28, 8, 128),
    "Qwen/Qwen3-0.6B": ArchSpec("Qwen/Qwen3-0.6B", 0.6, 28, 8, 128),
}
WEIGHT_BYTES = {None: 2.0, "fp8": 1.0, "awq": 0.56, "awq_marlin": 0.56, "gptq": 0.56, "bitsandbytes": 0.56}  # incl. scales/fp16 embeddings approx.


def plan_kv_capacity(model: str, gpu_gb: float, utilisation: float, quantization: Optional[str], kv_dtype: str = "auto",
                     reserve_gb: float = 3.0, max_model_len: int = 32768) -> Dict[str, float]:
    a = ARCH[model]
    wq = "fp8" if model.endswith("-FP8") else ("awq" if model.endswith("-AWQ") else quantization)
    weights = a.params_b * 1e9 * WEIGHT_BYTES.get(wq, 2.0)
    kvb = a.kv_bytes_per_token(1 if kv_dtype.startswith("fp8") else 2)
    free = gpu_gb * GiB * utilisation - weights - reserve_gb * GiB
    tokens = max(0.0, free / kvb)
    return {"weights_gib": round(weights / GiB, 2), "kv_bytes_per_token": kvb, "kv_pool_gib": round(max(0.0, free) / GiB, 2),
            "kv_token_capacity": int(tokens), "full_context_sequences": round(tokens / max_model_len, 2)}


@dataclass
class ServeProfile:
    name: str
    engine: str                         # vllm | sglang
    model: str
    gpu: str
    gpu_gb: float
    served_model_name: str = "vincent-1"
    tensor_parallel: int = 1
    max_model_len: int = 32768
    gpu_memory_utilization: float = 0.92
    quantization: Optional[str] = None
    kv_cache_dtype: str = "auto"
    dtype: str = "auto"
    enable_prefix_caching: bool = True
    enable_chunked_prefill: bool = True
    max_num_seqs: int = 64
    max_num_batched_tokens: int = 8192
    reasoning_parser: Optional[str] = "qwen3"
    speculative: Optional[Dict[str, Any]] = None
    port: int = 8000
    extra: List[str] = field(default_factory=list)
    notes: str = ""

    def command(self) -> List[str]:
        return vllm_command(self) if self.engine == "vllm" else sglang_command(self)

    def to_yaml(self) -> str:
        d = asdict(self)
        d["launch"] = " ".join(self.command())
        d["kv_plan"] = plan_kv_capacity(self.model, self.gpu_gb, self.gpu_memory_utilization, self.quantization,
                                        self.kv_cache_dtype, max_model_len=self.max_model_len)
        d["client"] = {"backend": "vllm" if self.engine == "vllm" else "sglang",
                       "base_url": f"http://localhost:{self.port}/v1", "served_model": self.served_model_name}
        return yaml.safe_dump(d, sort_keys=False, width=200)


def vllm_command(p: ServeProfile) -> List[str]:
    c = ["vllm", "serve", p.model, "--served-model-name", p.served_model_name, "--port", str(p.port),
         "--tensor-parallel-size", str(p.tensor_parallel), "--max-model-len", str(p.max_model_len),
         "--gpu-memory-utilization", str(p.gpu_memory_utilization), "--max-num-seqs", str(p.max_num_seqs),
         "--max-num-batched-tokens", str(p.max_num_batched_tokens), "--dtype", p.dtype]
    if p.quantization:
        c += ["--quantization", p.quantization]
    if p.kv_cache_dtype != "auto":
        c += ["--kv-cache-dtype", p.kv_cache_dtype]
    c += ["--enable-prefix-caching"] if p.enable_prefix_caching else ["--no-enable-prefix-caching"]
    if p.enable_chunked_prefill:
        c += ["--enable-chunked-prefill"]
    if p.reasoning_parser:
        c += ["--reasoning-parser", p.reasoning_parser]
    if p.speculative:
        c += ["--speculative-config", json.dumps(p.speculative, separators=(",", ":"))]
    return c + list(p.extra)


def sglang_command(p: ServeProfile) -> List[str]:
    c = ["python", "-m", "sglang.launch_server", "--model-path", p.model, "--served-model-name", p.served_model_name,
         "--port", str(p.port), "--tp", str(p.tensor_parallel), "--context-length", str(p.max_model_len),
         "--mem-fraction-static", str(p.gpu_memory_utilization), "--max-running-requests", str(p.max_num_seqs),
         "--chunked-prefill-size", str(p.max_num_batched_tokens if p.enable_chunked_prefill else -1), "--dtype", p.dtype]
    if p.quantization:
        c += ["--quantization", p.quantization]
    if p.kv_cache_dtype != "auto":
        c += ["--kv-cache-dtype", p.kv_cache_dtype]
    if not p.enable_prefix_caching:
        c += ["--disable-radix-cache"]                 # RadixAttention prefix caching is on by default
    if p.reasoning_parser:
        c += ["--reasoning-parser", p.reasoning_parser]
    if p.speculative:
        s = p.speculative
        c += ["--speculative-algorithm", s["algorithm"], "--speculative-draft-model-path", s["draft_model"],
              "--speculative-num-steps", str(s.get("num_steps", 3)), "--speculative-eagle-topk", str(s.get("topk", 1)),
              "--speculative-num-draft-tokens", str(s.get("num_draft_tokens", 4))]
    return c + list(p.extra)


def default_profiles() -> List[ServeProfile]:
    """Recommended starting points (flags valid for vLLM >= 0.10 / SGLang >= 0.4.x; re-check on upgrade)."""
    return [
        ServeProfile("qwen3_32b_fp8_rtxpro6000_vllm", "vllm", "Qwen/Qwen3-32B-FP8", "RTX PRO 6000 Blackwell 96GB", 96,
                     max_model_len=32768, gpu_memory_utilization=0.92, kv_cache_dtype="fp8", max_num_seqs=64,
                     speculative={"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4},
                     notes="FP8 weights (~31 GiB) leave ~55 GiB for KV: ~450k fp8 tokens = ~13 full 32k contexts. "
                           "ngram (prompt-lookup) speculation needs no extra weights; swap for an EAGLE-3 head for chat. "
                           "Use --max-model-len 131072 plus rope-scaling (YaRN factor 4) only if long context is needed."),
        ServeProfile("qwen3_32b_bf16_rtxpro6000_vllm", "vllm", "Qwen/Qwen3-32B", "RTX PRO 6000 Blackwell 96GB", 96,
                     max_model_len=16384, gpu_memory_utilization=0.94, kv_cache_dtype="fp8", max_num_seqs=32,
                     notes="BF16 weights (~61 GiB) fit but leave ~26 GiB KV (fp8 KV); prefer the FP8 profile for throughput."),
        ServeProfile("qwen3_32b_fp8_rtxpro6000_sglang", "sglang", "Qwen/Qwen3-32B-FP8", "RTX PRO 6000 Blackwell 96GB", 96,
                     max_model_len=32768, gpu_memory_utilization=0.88, kv_cache_dtype="fp8_e5m2", port=30000,
                     notes="RadixAttention prefix cache on by default. Add EAGLE-3 via speculative={algorithm: EAGLE3, ...}."),
        ServeProfile("qwen3_8b_awq_a10g_vllm", "vllm", "Qwen/Qwen3-8B-AWQ", "A10G 24GB", 24, quantization="awq_marlin",
                     dtype="float16", max_model_len=16384, gpu_memory_utilization=0.90, max_num_seqs=32,
                     max_num_batched_tokens=4096,
                     notes="Ampere (sm86): AWQ via Marlin kernels, fp16 activations; fp16 KV (~14 GiB => ~100k tokens)."),
        ServeProfile("qwen3_8b_awq_a10g_sglang", "sglang", "Qwen/Qwen3-8B-AWQ", "A10G 24GB", 24, quantization="awq_marlin",
                     dtype="float16", max_model_len=16384, gpu_memory_utilization=0.85, max_num_seqs=32,
                     max_num_batched_tokens=4096, port=30000, notes="Use for Databricks single-A10G nodes."),
    ]


def write_profiles(out_dir: Path) -> List[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for p in default_profiles():
        f = out_dir / f"{p.name}.yaml"
        f.write_text(f"# Generated by vincent.serve.infra.engines.write_profiles - edit the profile, not this file.\n{p.to_yaml()}")
        paths.append(f)
    return paths


# ---------------------------------------------------------------------- client backends
class _EngineBackend(UpstreamBackend):
    """UpstreamBackend + engine-specific request extras, health and Prometheus metrics."""
    name = "engine"
    health_path = "/health"

    def __init__(self, base_url: str, model: str, api_key: str = "", timeout: float = 120.0, enable_thinking: Optional[bool] = None,
                 extra_body: Optional[Dict[str, Any]] = None):
        super().__init__(base_url, model, api_key, timeout)
        self.enable_thinking, self.extra_body = enable_thinking, dict(extra_body or {})

    def _root(self) -> str:
        return self.base[:-3] if self.base.endswith("/v1") else self.base

    def _req(self, payload):
        if self.enable_thinking is not None:
            payload.setdefault("chat_template_kwargs", {})["enable_thinking"] = self.enable_thinking
        payload.update(self.extra_body)
        return super()._req(payload)

    def _get(self, path: str) -> str:
        req = urllib.request.Request(self._root() + path, headers={"Authorization": f"Bearer {self.key}"} if self.key else {})
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.read().decode()

    def healthy(self) -> bool:
        try:
            self._get(self.health_path)
            return True
        except Exception:
            return False

    def models(self) -> List[str]:
        return [m["id"] for m in json.loads(self._get("/v1/models"))["data"]]

    def metrics(self) -> Dict[str, float]:
        """Parse the Prometheus text exposition at /metrics into {name{labels}: value} (summed over labels by name)."""
        out: Dict[str, float] = {}
        for line in self._get("/metrics").splitlines():
            if not line or line.startswith("#"):
                continue
            key, _, val = line.rpartition(" ")
            name = key.split("{", 1)[0]
            try:
                out[name] = out.get(name, 0.0) + float(val)
            except ValueError:
                continue
        return out


class VLLMBackend(_EngineBackend):
    """vLLM OpenAI server. Useful metrics: vllm:num_requests_running, vllm:num_requests_waiting,
    vllm:gpu_cache_usage_perc (kv_cache_usage_perc in V1), vllm:prefix_cache_hits/queries."""
    name = "vllm"


class SGLangBackend(_EngineBackend):
    """SGLang server (start with --enable-metrics for /metrics). `separate_reasoning` returns thinking separately."""
    name = "sglang"


def register_engine_factories(registry) -> None:
    """Add `vllm` / `sglang` backend types to a ModelRegistry (models.yaml: backend: vllm, base_url, served_model)."""
    registry.factories["vllm"] = lambda **kw: VLLMBackend(kw["base_url"], kw["served_model"], kw.get("api_key", ""),
                                                          enable_thinking=kw.get("enable_thinking"))
    registry.factories["sglang"] = lambda **kw: SGLangBackend(kw["base_url"], kw["served_model"], kw.get("api_key", ""),
                                                              enable_thinking=kw.get("enable_thinking"))

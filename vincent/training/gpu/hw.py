"""GPU hardware presets and per-architecture feature support. ALL numbers are spec-sheet recollections / assumptions, not measurements.

Confidence tags: high = published spec, med = typical field value, low = assumption that MUST be calibrated on the real card.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


@dataclass(frozen=True)
class GPU:
    name: str
    arch: str                 # "blackwell_sm120" | "ampere_sm86"
    vram_gib: float           # usable-ish capacity as nvidia-smi would show
    bf16_tflops: float        # dense tensor-core peak
    fp8_tflops: float         # 0 = no FP8 tensor cores
    mem_bw_gbs: float
    pcie_gbs: float           # effective host<->device GB/s per direction (pinned memory)
    link_gbs: float           # effective GPU<->GPU GB/s (no NVLink on either card: PCIe P2P)
    mfu: float                # assumed end-to-end training MFU for large matmul-dominated steps
    fp8_speedup: float        # realised end-to-end training speedup of FP8 compute over BF16 (assumption)
    confidence: Dict[str, str] = field(default_factory=dict, compare=False, hash=False)


GPUS: Dict[str, GPU] = {g.name: g for g in [
    GPU("rtx_pro_6000_blackwell", "blackwell_sm120", 96.0, 500.0, 1000.0, 1792.0, 50.0, 40.0, 0.35, 1.3,
        {"vram": "high", "bf16_tflops": "med (dense peak recalled ~500; verify)", "fp8_tflops": "med (2x bf16)", "mfu": "low",
         "pcie_gbs": "med (Gen5 x16 ~55 raw)", "link_gbs": "low"}),
    GPU("a10g", "ampere_sm86", 22.5, 70.0, 0.0, 600.0, 22.0, 12.0, 0.30, 1.0,
        {"vram": "high (24 GB card, ~22.5 GiB usable)", "bf16_tflops": "med (dense ~70; 125 is sparse)", "fp8_tflops": "high (none)",
         "mfu": "low", "pcie_gbs": "med (Gen4, cloud VMs often ~20)", "link_gbs": "low"}),
]}

# throughput multipliers relative to BF16 compute (assumptions, low confidence): bitsandbytes LLM.int8 is slow; NF4 pays dequant
PREC_SPEED = {"bf16": 1.0, "int8": 0.6, "nf4": 0.85}
PREC_WBYTES = {"bf16": 2.0, "fp8": 1.0, "int8": 1.02, "nf4": 0.5625}


def supports_dtype(gpu: GPU, dtype: str) -> bool:
    return not (dtype == "fp8" and gpu.fp8_tflops <= 0)


def flash_attention_support(arch: str) -> Dict[str, Dict[str, str]]:
    """Which attention backends are expected to work, with honest confidence."""
    if arch == "ampere_sm86":
        return {"torch_sdpa_flash": {"works": "yes", "confidence": "high"}, "flash_attn_2": {"works": "yes", "confidence": "high"},
                "flash_attn_3": {"works": "no (Hopper sm90 only)", "confidence": "high"}, "mem_efficient_sdpa": {"works": "yes", "confidence": "high"}}
    if arch == "blackwell_sm120":
        return {"torch_sdpa_flash": {"works": "likely, needs PyTorch built for CUDA>=12.8 with sm_120", "confidence": "medium-low"},
                "flash_attn_2": {"works": "uncertain: pip wheels may lack sm_120 kernels; source build may be needed", "confidence": "low"},
                "flash_attn_3": {"works": "no (Hopper only)", "confidence": "medium"},
                "flash_attn_4_cute": {"works": "targets sm_100 datacenter Blackwell; sm_120 workstation support unverified", "confidence": "low"},
                "mem_efficient_sdpa": {"works": "yes (fallback, also O(S) memory)", "confidence": "medium"}}
    raise ValueError(arch)

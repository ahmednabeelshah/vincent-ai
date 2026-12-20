"""Vincent autonomous-coder CPU host preflight.

This file is intentionally weight-free: it inventories the host and checks
capacity metadata only. It does not download models, create compute, or access
GitHub credentials.
"""
from __future__ import annotations
import json, os, platform, shutil, subprocess, sys
from pathlib import Path

CANDIDATES = {
    "qwen3_coder_30b_q4": 17_665_334_432,
    "davidau_fable_cold_fusion_27b_q4_k_m": 18_000_000_000,
    "qwen3_coder_next_80b_q4_k_m": 48_400_000_000,
    "qwen3_coder_next_80b_q5_k_m": 56_700_000_000,
}
RAM_MARGIN = 0.20
DISK_RESERVE = 10_000_000_000

def read_meminfo():
    values = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, raw = line.split(":", 1)
            fields = raw.strip().split()
            if fields and fields[0].isdigit():
                values[key] = int(fields[0]) * (1024 if len(fields) > 1 and fields[1] == "kB" else 1)
    except (OSError, ValueError):
        pass
    return values

def cpu_inventory():
    info = {}
    try:
        text = Path("/proc/cpuinfo").read_text()
        first = text.split("\n\n", 1)[0]
        for line in first.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                if k.strip() in {"model name", "vendor_id", "cpu family", "model", "stepping", "flags", "Features"}:
                    info[k.strip()] = v.strip()
    except OSError:
        pass
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=5, check=False)
        info["lscpu"] = out.stdout[:12000]
    except (OSError, subprocess.TimeoutExpired):
        info["lscpu"] = "unavailable"
    return info

def assess_candidate(weight_bytes, ram_available_bytes, disk_free_bytes):
    ram_required = int(weight_bytes * (1 + RAM_MARGIN))
    disk_required = weight_bytes + DISK_RESERVE
    ram_gate = "PASS" if ram_available_bytes is not None and ram_available_bytes >= ram_required else "HOLD"
    disk_gate = "PASS" if disk_free_bytes is not None and disk_free_bytes >= disk_required else "HOLD"
    return {
        "weight_bytes": weight_bytes,
        "initial_ram_required_bytes": ram_required,
        "disk_required_bytes": disk_required,
        "ram_gate": ram_gate,
        "disk_gate": disk_gate,
        "overall": "PASS" if ram_gate == "PASS" and disk_gate == "PASS" else "HOLD",
    }

def inventory():
    mem = read_meminfo()
    disk = shutil.disk_usage(os.getcwd())
    result = {
        "platform": platform.platform(),
        "python": sys.version,
        "cpu_count_logical": os.cpu_count() or 0,
        "cpu": cpu_inventory(),
        "ram_total_bytes": mem.get("MemTotal"),
        "ram_available_bytes": mem.get("MemAvailable"),
        "disk_total_bytes": disk.total,
        "disk_free_bytes": disk.free,
        "candidate_capacity": {},
        "weight_downloads_performed": False,
        "gpu_used": False,
        "paid_resources_used": False,
    }
    available = mem.get("MemAvailable")
    for name, weight_bytes in CANDIDATES.items():
        result["candidate_capacity"][name] = assess_candidate(weight_bytes, available, disk.free)
    return result

if __name__ == "__main__":
    print(json.dumps(inventory(), indent=2, sort_keys=True))

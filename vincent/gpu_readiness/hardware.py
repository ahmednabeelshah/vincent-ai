"""GPU detection and classification from runtime facts.

Nothing is assumed about the card: the class is decided from the reported name, compute capability and total memory,
and the three must agree. Facts come from `nvidia-smi --query-gpu` (driver view) and torch (runtime view); both are
injectable so every decision is testable on CPU.

Classes:
  a10g                     NVIDIA A10G, sm_86, ~22-24 GiB   (the owner-validated platform)
  rtx_pro_6000_blackwell   "RTX PRO 6000 Blackwell" (Workstation / Max-Q / Server), sm_120, ~94-98 GiB
  rtx_6000_ada             "RTX 6000 Ada Generation", sm_89, 48 GiB: a different card with a similar name. Refused.
  unknown                  anything else (refused: no validated or planned profile)
A name that matches a class whose capability or memory disagree is `inconsistent` and refused.
"""
from __future__ import annotations

import csv
import io
import re
import subprocess
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

GiB = 2 ** 30
NVIDIA_SMI_FIELDS = ("index", "name", "uuid", "memory.total", "driver_version", "compute_cap", "pci.bus_id")

# class -> (name regex, compute capability, [min, max] total GiB as torch reports it)
CLASSES: Dict[str, Dict[str, Any]] = {
    "a10g": {"name": re.compile(r"\bA10G\b", re.I), "cc": (8, 6), "gib": (21.0, 24.5)},
    "rtx_pro_6000_blackwell": {"name": re.compile(r"RTX\s*PRO\s*6000.*Blackwell|RTX\s*PRO\s*6000", re.I),
                               "cc": (12, 0), "gib": (90.0, 100.0)},
    "rtx_6000_ada": {"name": re.compile(r"RTX\s*6000\s*Ada", re.I), "cc": (8, 9), "gib": (44.0, 50.0)},
}
SUPPORTED = ("a10g", "rtx_pro_6000_blackwell")


@dataclass
class GPUFacts:
    index: int
    name: str
    total_bytes: int
    capability: tuple
    uuid: str = ""
    driver: str = ""
    pci_bus: str = ""
    bf16: Optional[bool] = None


@dataclass
class HostFacts:
    cuda_available: bool
    torch_version: str = ""
    torch_cuda: Optional[str] = None
    arch_list: List[str] = field(default_factory=list)
    gpus: List[GPUFacts] = field(default_factory=list)
    smi: List[Dict[str, str]] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for g in d["gpus"]:
            g["capability"] = list(g["capability"])
            g["total_gib"] = round(g["total_bytes"] / GiB, 3)
        return d


def parse_nvidia_smi(text: str) -> List[Dict[str, str]]:
    """Rows of `nvidia-smi --query-gpu=<NVIDIA_SMI_FIELDS> --format=csv,noheader,nounits`."""
    rows = []
    for rec in csv.reader(io.StringIO(text)):
        if not rec or not "".join(rec).strip():
            continue
        if len(rec) != len(NVIDIA_SMI_FIELDS):
            raise ValueError(f"unexpected nvidia-smi row: {rec!r}")
        rows.append({k: v.strip() for k, v in zip(NVIDIA_SMI_FIELDS, rec)})
    return rows


def run_nvidia_smi(runner: Callable[..., Any] = subprocess.run) -> List[Dict[str, str]]:
    p = runner(["nvidia-smi", "--query-gpu=" + ",".join(NVIDIA_SMI_FIELDS), "--format=csv,noheader,nounits"],
               capture_output=True, text=True, timeout=60)
    if p.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed: {(p.stderr or p.stdout).strip()[:300]}")
    return parse_nvidia_smi(p.stdout)


def torch_facts(torch_mod: Any = None) -> HostFacts:
    if torch_mod is None:
        import torch as torch_mod
    cuda = bool(torch_mod.cuda.is_available())
    facts = HostFacts(cuda_available=cuda, torch_version=str(torch_mod.__version__),
                      torch_cuda=getattr(torch_mod.version, "cuda", None))
    if not cuda:
        return facts
    try:
        facts.arch_list = list(torch_mod.cuda.get_arch_list())
    except Exception as e:  # noqa: BLE001
        facts.errors.append(f"get_arch_list: {e}")
    for i in range(torch_mod.cuda.device_count()):
        p = torch_mod.cuda.get_device_properties(i)
        bf16 = None
        try:
            bf16 = bool(torch_mod.cuda.is_bf16_supported()) if i == 0 else None
        except Exception as e:  # noqa: BLE001
            facts.errors.append(f"is_bf16_supported: {e}")
        facts.gpus.append(GPUFacts(i, p.name, int(p.total_memory), (int(p.major), int(p.minor)),
                                   uuid=str(getattr(p, "uuid", "")), bf16=bf16))
    return facts


def detect(torch_mod: Any = None, smi_runner: Optional[Callable[..., Any]] = subprocess.run) -> HostFacts:
    """Runtime facts. nvidia-smi supplies the driver version, UUID and bus id; torch supplies what the training
    process will actually see. Disagreement between the two (count or names) is recorded as an error."""
    facts = torch_facts(torch_mod)
    if smi_runner is None or not facts.cuda_available:
        return facts
    try:
        facts.smi = run_nvidia_smi(smi_runner)
    except Exception as e:  # noqa: BLE001
        facts.errors.append(f"nvidia-smi: {type(e).__name__}: {e}")
        return facts
    if len(facts.smi) != len(facts.gpus):
        facts.errors.append(f"nvidia-smi reports {len(facts.smi)} GPUs, torch {len(facts.gpus)} "
                            "(CUDA_VISIBLE_DEVICES may hide devices)")
    for g, row in zip(facts.gpus, facts.smi):
        g.driver, g.pci_bus = row["driver_version"], row["pci.bus_id"]
        g.uuid = g.uuid or row["uuid"]
        if row["name"] and row["name"] != g.name:
            facts.errors.append(f"device {g.index}: torch name {g.name!r} != nvidia-smi name {row['name']!r}")
        cc = row.get("compute_cap", "")
        if cc and cc != f"{g.capability[0]}.{g.capability[1]}":
            facts.errors.append(f"device {g.index}: compute capability torch {g.capability} != nvidia-smi {cc}")
    return facts


def classify_gpu(g: GPUFacts) -> Dict[str, Any]:
    gib = g.total_bytes / GiB
    for cls, rule in CLASSES.items():
        if not rule["name"].search(g.name):
            continue
        problems = []
        if tuple(g.capability) != rule["cc"]:
            problems.append(f"compute capability {tuple(g.capability)} != {rule['cc']}")
        lo, hi = rule["gib"]
        if not lo <= gib <= hi:
            problems.append(f"total memory {gib:.2f} GiB outside [{lo}, {hi}]")
        if cls == "rtx_pro_6000_blackwell" and CLASSES["rtx_6000_ada"]["name"].search(g.name):
            continue
        if problems:
            return {"class": "inconsistent", "claimed": cls, "problems": problems, "total_gib": round(gib, 3)}
        return {"class": cls, "problems": [], "total_gib": round(gib, 3), "supported": cls in SUPPORTED}
    return {"class": "unknown", "problems": [f"no profile for {g.name!r} (sm_{g.capability[0]}{g.capability[1]}, "
                                             f"{gib:.1f} GiB)"], "total_gib": round(gib, 3), "supported": False}


def classify(facts: HostFacts, device: int = 0) -> Dict[str, Any]:
    """Platform decision for the training device (default device 0; the recipe is single-GPU)."""
    if not facts.cuda_available or not facts.gpus:
        return {"class": "none", "supported": False, "problems": ["no CUDA device visible"], "device": None}
    if device >= len(facts.gpus):
        return {"class": "none", "supported": False, "problems": [f"device {device} not visible"], "device": None}
    g = facts.gpus[device]
    out = classify_gpu(g)
    out.update(device=device, name=g.name, capability=list(g.capability), driver=g.driver, uuid=g.uuid,
               gpu_count=len(facts.gpus))
    out.setdefault("supported", False)
    if facts.errors:
        out["problems"] = list(out["problems"]) + [f"detection: {e}" for e in facts.errors]
        out["supported"] = False
    others = {classify_gpu(x)["class"] for x in facts.gpus}
    if len(others) > 1:
        out["note"] = f"heterogeneous GPUs visible: {sorted(others)}; only device {device} is used"
    return out


def fingerprint(facts: HostFacts, device: int = 0) -> Dict[str, Any]:
    """What a stress receipt is bound to: device class + capability + memory + driver + torch/CUDA build.
    Deliberately not the UUID: Databricks job clusters get a new physical card per run."""
    c = classify(facts, device)
    g = facts.gpus[device] if facts.gpus and device < len(facts.gpus) else None
    return {"class": c["class"], "capability": c.get("capability"),
            "total_gib": round(g.total_bytes / GiB, 1) if g else None,
            "driver_major": (g.driver.split(".")[0] if g and g.driver else None),
            "torch": facts.torch_version, "torch_cuda": facts.torch_cuda}


def facts_from_dict(d: Dict[str, Any]) -> HostFacts:
    gpus = [GPUFacts(int(g["index"]), g["name"], int(g["total_bytes"]), tuple(g["capability"]), g.get("uuid", ""),
                     g.get("driver", ""), g.get("pci_bus", ""), g.get("bf16")) for g in d.get("gpus", [])]
    return HostFacts(bool(d["cuda_available"]), d.get("torch_version", ""), d.get("torch_cuda"),
                     list(d.get("arch_list", [])), gpus, list(d.get("smi", [])), list(d.get("errors", [])))


def fake_facts(name: str, gib: float, cc: Sequence[int], *, driver: str = "570.86.15", torch_version: str = "2.8.0",
               torch_cuda: str = "12.8", arch_list: Sequence[str] = ("sm_80", "sm_86", "sm_90", "sm_100", "sm_120"),
               count: int = 1) -> HostFacts:
    """Synthetic facts for CPU tests and rehearsals (never used to claim anything about real hardware)."""
    gpus = [GPUFacts(i, name, int(gib * GiB), tuple(cc), f"GPU-fake-{i}", driver, f"0000:{i:02x}:00.0", True)
            for i in range(count)]
    return HostFacts(True, torch_version, torch_cuda, list(arch_list), gpus)

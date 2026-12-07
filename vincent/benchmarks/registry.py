"""Name -> adapter registry. Mirrors ``benchmarks.yaml`` at the repo root (a test asserts they agree)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple, Type

import yaml

from .adapters.bbh import BBH
from .adapters.code import MBPP, HumanEval, LiveCodeBench
from .adapters.ifeval import IFEval
from .adapters.longbench import LongBench
from .adapters.math import AIME, GSM8K, MATH500
from .adapters.mc import ARCChallenge, GPQADiamond, HellaSwag, MMLUPro, TruthfulQA
from .adapters.swebench import SWEBench
from .base import BenchmarkAdapter

REGISTRY_YAML = Path(__file__).resolve().parents[2] / "benchmarks.yaml"

# name -> (adapter class, constructor kwargs)
REGISTRY: Dict[str, Tuple[Type[BenchmarkAdapter], Dict[str, Any]]] = {
    "mmlu_pro": (MMLUPro, {}),
    "gpqa_diamond": (GPQADiamond, {}),
    "gsm8k": (GSM8K, {}),
    "math500": (MATH500, {}),
    "aime_2024": (AIME, {"years": (2024,)}),
    "aime_2025": (AIME, {"years": (2025,)}),
    "humaneval": (HumanEval, {}),
    "mbpp": (MBPP, {}),
    "livecodebench": (LiveCodeBench, {}),
    "arc_challenge": (ARCChallenge, {}),
    "ifeval": (IFEval, {}),
    "bbh": (BBH, {}),
    "longbench": (LongBench, {}),
    "swebench_lite": (SWEBench, {"variant": "lite"}),
    "swebench_verified": (SWEBench, {"variant": "verified"}),
    "hellaswag": (HellaSwag, {}),
    "truthfulqa": (TruthfulQA, {}),
}


def list_benchmarks() -> List[str]:
    return list(REGISTRY)


def get_adapter(name: str, **kwargs: Any) -> BenchmarkAdapter:
    """Instantiate an adapter; ``kwargs`` override the registry defaults (e.g. fewshot_path, n_shot, start_date)."""
    if name not in REGISTRY:
        raise KeyError(f"unknown benchmark {name!r}; known: {', '.join(REGISTRY)}")
    cls, defaults = REGISTRY[name]
    return cls(**{**defaults, **kwargs})


def load_registry_yaml(path: Path = REGISTRY_YAML) -> Dict[str, Dict[str, Any]]:
    return yaml.safe_load(Path(path).read_text())["benchmarks"]


def adapter_from_yaml(name: str, path: Path = REGISTRY_YAML, **kwargs: Any) -> BenchmarkAdapter:
    """Resolve ``adapter: module:Class`` + ``kwargs`` from benchmarks.yaml (the yaml is the operator-facing registry)."""
    import importlib
    e = load_registry_yaml(path)[name]
    mod, cls = e["adapter"].split(":")
    klass: Callable[..., BenchmarkAdapter] = getattr(importlib.import_module(mod), cls)
    return klass(**{**(e.get("kwargs") or {}), **kwargs})

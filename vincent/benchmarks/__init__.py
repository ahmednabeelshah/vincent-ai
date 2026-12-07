"""Public-benchmark adapters (local files only; this package never downloads benchmark data).

    from vincent.benchmarks import get_adapter, run_benchmark
    ad = get_adapter("gsm8k", fewshot_path="/Volumes/main/eval/bench/gsm8k/train.jsonl")
    items = ad.load("/Volumes/main/eval/bench/gsm8k/test.jsonl")
    res = run_benchmark(ad, my_model, items, out_path="runs/gsm8k.jsonl", data_label="gsm8k test (official)")

Files in ``vincent/benchmarks/fixtures`` are HAND-WRITTEN FAKE items in the official schemas, used only to test the
pipelines. Scores on them are smoke tests, never benchmark results.
"""
from pathlib import Path

from .base import BenchmarkAdapter, BenchmarkItem, BenchmarkMeta, Capability, CapabilityError, Request  # noqa: F401
from .metrics import pass_at_k, mean_pass_at_k  # noqa: F401
from .registry import REGISTRY, adapter_from_yaml, get_adapter, list_benchmarks, load_registry_yaml  # noqa: F401
from .runner import ConstantModel, OracleModel, run_benchmark, to_tasks  # noqa: F401

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"

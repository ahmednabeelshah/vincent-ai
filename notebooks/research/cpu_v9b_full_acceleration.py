# Databricks notebook source
# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0

# COMMAND ----------

# MAGIC %uv pip install numpy==2.2.6 numba==0.61.2 llvmlite==0.44.0 safetensors==0.7.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

"""Self-contained actual V9B CPU research, fail closed and report stage."""
import json, os, sys, time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
stage = "SOURCE_ROOT"
started = time.monotonic()
stage_started = started
timings = {}

def progress(name):
    global stage, stage_started
    now = time.monotonic()
    timings[stage] = round(now-stage_started, 3)
    stage, stage_started = name, now
    print("V9B_CPU_STAGE", name, flush=True)

try:
    root = next((p for p in (Path.cwd(), *Path.cwd().parents) if (p / "experiments/v9b_r3/cpu_runtime.py").is_file() and (p / "vincent/neural_fusion/expanded_fusion.py").is_file()), None)
    if root is None:
        raise FileNotFoundError("Pinned repository root missing")
    sys.path.insert(0, str(root))
    progress("DEPENDENCY_PREFLIGHT")
    from experiments.v9b_r3.cpu_runtime import preflight
    threads = preflight()
    import torch
    import safetensors, numpy, numba, llvmlite
    if (torch.__version__.split("+")[0], safetensors.__version__, numpy.__version__, numba.__version__, llvmlite.__version__) != ("2.11.0", "0.7.0", "2.2.6", "0.61.2", "0.44.0"):
        raise RuntimeError("Pinned dependency drift")
    progress("TOKENIZER_CONTRACT")
    from experiments.v9b_r3.frozen_parent_diagnostic import run, answer_span
    from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
    tok = VincentNeutralTokenizer([])
    ids, prefix = answer_span(tok, "Boundary check", "ANSWER: -1.25", 512)
    if ids[-2:] != [tok.special_to_id["<|vincent_end|>"], tok.eos_token_id] or tok.decode(ids[prefix:-2]) != "ANSWER: -1.25":
        raise RuntimeError("Tokenizer contract")
    progress("CPU_KERNEL_PREFLIGHT")
    from experiments.v9b_r3.cpu_acceleration import rank_kernels
    # Compile a bounded smoke probe; the scientific run benchmarks actual logits.
    probe_logits = torch.tensor([[0., 1., 1., -2.], [4., 3., 2., 1.]])
    probe_target = torch.tensor([2, 3], dtype=torch.long)
    expected = torch.tensor([1, 4], dtype=torch.long)
    for method in rank_kernels(threads).values():
        if not torch.equal(method(probe_logits, probe_target), expected):
            raise RuntimeError("CPU rank kernel parity")
    result = run(device="cpu", threads=threads, max_seconds=14400, progress=progress)
    progress("RESULT_VALIDATION")
    if result.get("execution_device") != "cpu" or result.get("optimizer_steps") != 0 or result.get("checkpoint_readback") is not True:
        raise RuntimeError("Invalid diagnostic evidence")
    result["cpu_threads"] = threads
    result["stage_seconds"] = timings
    result["wall_seconds"] = round(time.monotonic()-started, 3)
    payload = json.dumps(result, sort_keys=True, allow_nan=False)
except Exception as exc:
    allowed = {"ModuleNotFoundError", "ImportError", "FileNotFoundError", "PermissionError", "MemoryError", "OSError", "RuntimeError", "ValueError", "TypeError", "AttributeError", "NameError", "AssertionError", "KeyError", "IndexError", "StopIteration"}
    kind = type(exc).__name__
    kind = kind if kind in allowed else "OtherError"
    payload = json.dumps({"status": "V9B_CPU_FAILED_" + stage + "_" + kind, "execution_device": "cpu", "promotion_allowed": False, "quality_claim_allowed": False}, sort_keys=True)
dbutils.notebook.exit(payload)

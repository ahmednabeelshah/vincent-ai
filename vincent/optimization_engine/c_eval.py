"""C-resident screening kernels, Python parity references, and persistent worker pool.

All C-resident screening experiments are explicitly marked:
    actual_model: False
    workload_class: "c_resident_screening_kernel"

They NEVER substitute for native 617,426,443-coefficient PyTorch evaluation.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

KERNEL_SRC = Path(__file__).resolve().parent / "c_kernels" / "frontier_eval.c"
MODE_BASELINE = 0
MODE_NULLSPACE = 1
MODE_SYMMETRY_SSL = 2
MODE_NULL_BYPASS = 4
MODE_NAMES = {
    "baseline": MODE_BASELINE,
    "nullspace": MODE_NULLSPACE,
    "symmetry_ssl": MODE_SYMMETRY_SSL,
    "null_bypass": MODE_NULL_BYPASS,
    "nullspace_ssl": MODE_NULLSPACE | MODE_SYMMETRY_SSL,
    "nullspace_bypass": MODE_NULLSPACE | MODE_NULL_BYPASS,
    "combo": MODE_NULLSPACE | MODE_SYMMETRY_SSL | MODE_NULL_BYPASS,
}


class _FrontierResult(ctypes.Structure):
    _fields_ = [
        ("dev_ce_before", ctypes.c_double),
        ("dev_ce_after", ctypes.c_double),
        ("ret_ce_before", ctypes.c_double),
        ("ret_ce_after", ctypes.c_double),
        ("ctrl_dev_ce_after", ctypes.c_double),
        ("ctrl_ret_ce_after", ctypes.c_double),
        ("dev_acc_delta", ctypes.c_double),
        ("null_leakage", ctypes.c_double),
        ("skip_ratio", ctypes.c_double),
        ("ssl_loss", ctypes.c_double),
        ("grad_norm", ctypes.c_double),
        ("max_parity_err", ctypes.c_double),
        ("forgetting_count", ctypes.c_int32),
        ("completed_updates", ctypes.c_int32),
        ("skipped_ops", ctypes.c_int32),
        ("total_ops", ctypes.c_int32),
        ("passed", ctypes.c_int32),
        ("elapsed_ns", ctypes.c_int64),
    ]


_LIB_CACHE: Optional[ctypes.CDLL] = None
_LIB_PATH: Optional[Path] = None


def _source_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def build_c_library(cache_dir: Optional[Path] = None, force: bool = False) -> Path:
    """Compile frontier_eval.c into a shared library cached by source SHA-256."""
    if not KERNEL_SRC.is_file():
        raise FileNotFoundError(f"Missing C kernel source: {KERNEL_SRC}")
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc:
        raise RuntimeError("No C compiler (gcc/cc) found in PATH")
    src_hash = _source_sha256(KERNEL_SRC)
    out_dir = Path(cache_dir) if cache_dir else Path(KERNEL_SRC).parent / ".build"
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / f"libfrontier_eval_{src_hash}.so"
    if so_path.is_file() and not force:
        return so_path
    tmp_path = out_dir / f".libfrontier_eval_{src_hash}_{os.getpid()}.so"
    cmd = [
        cc, "-O3", "-march=native", "-shared", "-fPIC",
        "-Wall", "-Wextra", "-Wno-unused-parameter",
        str(KERNEL_SRC), "-o", str(tmp_path), "-lm",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        # Retry without -march=native for heterogeneous CPUs
        cmd_portable = [c for c in cmd if c != "-march=native"]
        res = subprocess.run(cmd_portable, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"C kernel compilation failed:\n{res.stderr}")
    os.replace(tmp_path, so_path)
    return so_path


def load_c_library(cache_dir: Optional[Path] = None) -> ctypes.CDLL:
    """Load and bind the compiled C-resident kernel library once per process."""
    global _LIB_CACHE, _LIB_PATH
    so_path = build_c_library(cache_dir=cache_dir)
    if _LIB_CACHE is not None and _LIB_PATH == so_path:
        return _LIB_CACHE
    lib = ctypes.CDLL(str(so_path))
    lib.c_nullspace_project.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.c_nullspace_project.restype = ctypes.c_double

    lib.c_null_bypass_dot.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.c_null_bypass_dot.restype = ctypes.c_double

    lib.c_symmetry_ssl_loss_grad.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.c_symmetry_ssl_loss_grad.restype = ctypes.c_double

    lib.c_run_frontier_experiment.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.POINTER(_FrontierResult),
    ]
    lib.c_run_frontier_experiment.restype = ctypes.c_int

    _LIB_CACHE = lib
    _LIB_PATH = so_path
    return lib


# --- Pure-Python reference implementations for parity verification ---

def py_nullspace_project(U: Sequence[Sequence[float]], g_in: Sequence[float]) -> Tuple[List[float], float]:
    g = list(g_in)
    for ui in U:
        dot = sum(a * b for a, b in zip(ui, g))
        g = [gj - dot * uj for gj, uj in zip(g, ui)]
    leak = max((abs(sum(a * b for a, b in zip(ui, g))) for ui in U), default=0.0)
    return g, leak


def py_null_bypass_dot(
    w: Sequence[float],
    x: Sequence[float],
    gate: Sequence[float],
    eps: float = 0.0,
) -> Tuple[float, int]:
    acc = 0.0
    skipped = 0
    for wi, xi, gi in zip(w, x, gate):
        if abs(gi) <= eps:
            skipped += 1
            continue
        acc += (wi * gi) * xi
    return acc, skipped


def py_symmetry_ssl_loss_grad(
    w: Sequence[float],
    x1: Sequence[float],
    x2: Sequence[float],
) -> Tuple[float, List[float]]:
    s1 = sum(a * b for a, b in zip(w, x1))
    s2 = sum(a * b for a, b in zip(w, x2))
    diff = s1 - s2
    grad = [diff * (a - b) for a, b in zip(x1, x2)]
    return 0.5 * diff * diff, grad


# --- C-backed wrappers ---

def c_nullspace_project(U: Sequence[Sequence[float]], g_in: Sequence[float]) -> Tuple[List[float], float]:
    r = len(U)
    d = len(g_in)
    lib = load_c_library()
    flat_u = (ctypes.c_double * (r * d))(*[v for row in U for v in row])
    g_arr = (ctypes.c_double * d)(*g_in)
    g_out = (ctypes.c_double * d)()
    leak = float(lib.c_nullspace_project(flat_u, r, d, g_arr, g_out))
    return [g_out[i] for i in range(d)], leak


def c_null_bypass_dot(
    w: Sequence[float],
    x: Sequence[float],
    gate: Sequence[float],
    eps: float = 0.0,
) -> Tuple[float, int]:
    d = len(w)
    lib = load_c_library()
    w_arr = (ctypes.c_double * d)(*w)
    x_arr = (ctypes.c_double * d)(*x)
    g_arr = (ctypes.c_double * d)(*gate)
    skipped = ctypes.c_int(0)
    val = float(lib.c_null_bypass_dot(w_arr, x_arr, g_arr, d, eps, ctypes.byref(skipped)))
    return val, int(skipped.value)


def c_symmetry_ssl_loss_grad(
    w: Sequence[float],
    x1: Sequence[float],
    x2: Sequence[float],
) -> Tuple[float, List[float]]:
    d = len(w)
    lib = load_c_library()
    w_arr = (ctypes.c_double * d)(*w)
    x1_arr = (ctypes.c_double * d)(*x1)
    x2_arr = (ctypes.c_double * d)(*x2)
    g_out = (ctypes.c_double * d)()
    loss = float(lib.c_symmetry_ssl_loss_grad(w_arr, x1_arr, x2_arr, d, g_out))
    return loss, [g_out[i] for i in range(d)]


def run_c_experiment(
    *,
    d: int = 32,
    n_train: int = 16,
    n_dev: int = 16,
    n_ret: int = 8,
    steps: int = 16,
    lr: float = 0.01,
    ssl_weight: float = 0.05,
    bypass_eps: float = 0.0,
    mode: str | int = "combo",
    seed: int = 0,
) -> Dict[str, Any]:
    mode_int = MODE_NAMES[mode] if isinstance(mode, str) else int(mode)
    lib = load_c_library()
    res = _FrontierResult()
    rc = lib.c_run_frontier_experiment(
        d, n_train, n_dev, n_ret, steps, lr, ssl_weight, bypass_eps, mode_int, seed, ctypes.byref(res)
    )
    if rc != 0:
        raise ValueError(f"c_run_frontier_experiment returned error code {rc}")
    return {
        "status": "PASS" if res.passed else "REJECTED",
        "mode": mode if isinstance(mode, str) else mode_int,
        "seed": seed,
        "actual_model": False,
        "workload_class": "c_resident_screening_kernel",
        "dev_ce_before": res.dev_ce_before,
        "dev_ce_after": res.dev_ce_after,
        "ret_ce_before": res.ret_ce_before,
        "ret_ce_after": res.ret_ce_after,
        "ctrl_dev_ce_after": res.ctrl_dev_ce_after,
        "ctrl_ret_ce_after": res.ctrl_ret_ce_after,
        "dev_acc_delta": res.dev_acc_delta,
        "null_leakage": res.null_leakage,
        "skip_ratio": res.skip_ratio,
        "ssl_loss": res.ssl_loss,
        "grad_norm": res.grad_norm,
        "max_parity_err": res.max_parity_err,
        "forgetting_count": int(res.forgetting_count),
        "completed_updates": int(res.completed_updates),
        "skipped_ops": int(res.skipped_ops),
        "total_ops": int(res.total_ops),
        "elapsed_ns": int(res.elapsed_ns),
        "promotion_allowed": False,
    }


def _worker_init() -> None:
    load_c_library()


def _worker_run_batch(specs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    lib = load_c_library()
    fn = lib.c_run_frontier_experiment
    res = _FrontierResult()
    byref = ctypes.byref
    out: List[Dict[str, Any]] = []
    for sp in specs:
        mode = sp.get("mode", "combo")
        mode_int = MODE_NAMES[mode] if isinstance(mode, str) else int(mode)
        rc = fn(
            sp.get("d", 32),
            sp.get("n_train", 16),
            sp.get("n_dev", 16),
            sp.get("n_ret", 8),
            sp.get("steps", 16),
            sp.get("lr", 0.01),
            sp.get("ssl_weight", 0.05),
            sp.get("bypass_eps", 0.0),
            mode_int,
            sp.get("seed", 0),
            byref(res),
        )
        if rc != 0:
            out.append({"status": "HOLD", "error_code": rc, "seed": sp.get("seed", 0), "actual_model": False})
        else:
            out.append({
                "status": "PASS" if res.passed else "REJECTED",
                "mode": mode,
                "seed": sp.get("seed", 0),
                "dev_ce_before": res.dev_ce_before,
                "dev_ce_after": res.dev_ce_after,
                "ret_ce_before": res.ret_ce_before,
                "ret_ce_after": res.ret_ce_after,
                "dev_acc_delta": res.dev_acc_delta,
                "null_leakage": res.null_leakage,
                "skip_ratio": res.skip_ratio,
                "forgetting_count": int(res.forgetting_count),
                "completed_updates": int(res.completed_updates),
                "elapsed_ns": int(res.elapsed_ns),
                "actual_model": False,
                "workload_class": "c_resident_screening_kernel",
                "promotion_allowed": False,
            })
    return out


class PersistentFrontierPool:
    """Reusable multiprocessing worker pool with pre-loaded C-resident kernels."""

    def __init__(self, workers: Optional[int] = None) -> None:
        self.workers = max(1, workers if workers is not None else (os.cpu_count() or 1))
        load_c_library()
        self._executor: Optional[ProcessPoolExecutor] = None

    def __enter__(self) -> "PersistentFrontierPool":
        if self.workers > 1:
            self._executor = ProcessPoolExecutor(max_workers=self.workers, initializer=_worker_init)
        return self

    def __exit__(self, *_: Any) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def map_batches(self, specs: Sequence[Dict[str, Any]], chunk_size: int = 128) -> List[Dict[str, Any]]:
        if not specs:
            return []
        chunks = [list(specs[i : i + chunk_size]) for i in range(0, len(specs), chunk_size)]
        if self._executor is None or len(chunks) == 1:
            results: List[Dict[str, Any]] = []
            for ch in chunks:
                results.extend(_worker_run_batch(ch))
            return results
        results = []
        for batch_out in self._executor.map(_worker_run_batch, chunks):
            results.extend(batch_out)
        return results


def benchmark_c_resident_throughput(
    *,
    num_experiments: int = 4000,
    workers: Optional[int] = None,
    chunk_size: int = 250,
    d: int = 32,
    steps: int = 16,
) -> Dict[str, Any]:
    """Measure genuine C-resident screening experiment throughput.

    Explicitly separates C-resident screening throughput from native 617M-weight
    throughput (actual_model: False).
    """
    modes = ["baseline", "nullspace", "symmetry_ssl", "null_bypass", "combo"]
    specs = [
        {
            "d": d,
            "n_train": 16,
            "n_dev": 16,
            "n_ret": 8,
            "steps": steps,
            "lr": 0.005 + (i % 20) * 0.001,
            "ssl_weight": 0.05,
            "bypass_eps": 0.0,
            "mode": modes[i % len(modes)],
            "seed": i,
        }
        for i in range(num_experiments)
    ]
    w = max(1, workers if workers is not None else (os.cpu_count() or 1))
    with PersistentFrontierPool(workers=w) as pool:
        # Warmup outside timed window
        pool.map_batches(specs[: min(16, len(specs))], chunk_size=16)
        t0 = time.perf_counter()
        results = pool.map_batches(specs, chunk_size=chunk_size)
        elapsed = time.perf_counter() - t0
    passed = sum(1 for r in results if r.get("status") == "PASS")
    rejected = sum(1 for r in results if r.get("status") == "REJECTED")
    held = sum(1 for r in results if r.get("status") == "HOLD")
    exp_per_sec = num_experiments / elapsed if elapsed > 0 else 0.0
    projected_15m = exp_per_sec * 900.0
    return {
        "workload_class": "c_resident_screening_kernel",
        "actual_model": False,
        "native_617m_throughput": "UNMEASURED_NO_LOCAL_TORCH_CHECKPOINT",
        "workers": w,
        "d": d,
        "steps": steps,
        "num_experiments": num_experiments,
        "passed": passed,
        "rejected": rejected,
        "held": held,
        "elapsed_seconds": round(elapsed, 6),
        "experiments_per_second": round(exp_per_sec, 2),
        "projected_per_15m_cycle": round(projected_15m, 1),
        "target_per_15m_cycle": 2000,
        "baseline_pr148_per_15m_cycle": 732.5,
        "meets_2000_target": projected_15m >= 2000.0,
        "promotion_allowed": False,
    }

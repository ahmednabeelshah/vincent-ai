"""Opt-in tensor-stage digests and CPU execution metadata for reproducibility audits."""
import hashlib
import os
import platform

import torch


def tensor_sha256(tensor):
    """Hash exact tensor bytes, including BF16, after a stable CPU copy."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("tensor_sha256 expects a torch.Tensor")
    value = tensor.detach().to(device="cpu").contiguous()
    return hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()


def runtime_metadata():
    """Capture numerical/backend settings that can affect reproducibility."""
    try:
        interop_threads = torch.get_num_interop_threads()
    except RuntimeError:
        interop_threads = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch_version": str(torch.__version__),
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": interop_threads,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "mkldnn_enabled": bool(torch.backends.mkldnn.enabled),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
    }


class ActivationDigestTrace:
    """Opt-in trace sink; digesting copies tensors and is not benchmark-neutral."""
    def __init__(self):
        self.records = []
        self._counts = {}

    def __call__(self, name, tensor):
        if not isinstance(name, str) or not name:
            raise ValueError("activation name must be non-empty")
        count = self._counts.get(name, 0)
        self._counts[name] = count + 1
        self.records.append({
            "name": name,
            "occurrence": count,
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "sha256": tensor_sha256(tensor),
        })

    def receipt(self):
        return {"runtime": runtime_metadata(), "activations": list(self.records)}

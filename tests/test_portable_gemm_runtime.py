import copy
import subprocess
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from experiments.v9b_r3.cpu_inference_acceleration import load_portable_gemm
from vincent.neural_fusion.bridge_fold import BridgeFolder
from vincent.neural_fusion.vincent_native.architecture import HeterogeneousPeerBranch


class LinearSliceBranch(HeterogeneousPeerBranch):
    def forward(self, x):
        projected = self.out_bridge(F.linear(self.in_bridge(x), self._get_weight("weight", x.dtype)))
        return self.branch_scale * self.branch_norm(projected)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        spec = {"repo": "fixture/slice", "revision": "b" * 40,
                "kind": "matrix_proj", "in_dim": 3, "out_dim": 4}
        self.branch = LinearSliceBranch(spec, d_model=2, use_int8=False)
        with torch.no_grad():
            self.branch.weight.copy_(torch.arange(12, dtype=torch.float32).reshape(4, 3) / 13)
            self.branch.in_bridge.weight.copy_(torch.tensor([[0.2, 0.4], [0.3, -0.1], [0.5, 0.7]]))
            self.branch.out_bridge.weight.copy_(torch.tensor([[0.2, 0.1, 0.3, 0.4], [-0.1, 0.3, 0.2, 0.5]]))

    def forward(self, x):
        return self.branch(x)


def test_portable_gemm_is_used_by_actual_bridgefolder_slice_path(tmp_path):
    root = Path(__file__).resolve().parents[1]
    source = root / "experiments/v9b_r3/prototype/vfold_gemm.c"
    library = tmp_path / "libvfold_gemm.so"
    subprocess.run([
        "cc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror",
        "-fno-fast-math", "-fno-strict-aliasing", "-fPIC", "-shared",
        str(source), "-o", str(library),
    ], check=True, timeout=30)
    gemm = load_portable_gemm(library)
    assert gemm.backend in ("avx2", "scalar")

    torch.manual_seed(13)
    reference = TinyModel().eval()
    accelerated = copy.deepcopy(reference)
    x = torch.tensor([[0.2, -0.3], [0.7, 0.4]], dtype=torch.float32)
    with torch.no_grad():
        expected = reference(x)

    folder = BridgeFolder(accelerated, gemm_backend=gemm)
    with torch.no_grad():
        actual = accelerated(x)
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)
    assert folder.portable_gemm_calls == 1
    assert folder.portable_gemm_failures == 0
    folder.close()

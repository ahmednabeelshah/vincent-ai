import copy
from unittest.mock import patch

import torch
from torch import nn

from vincent.neural_fusion.bridge_fold import BridgeFolder
from vincent.neural_fusion.compiled_artifact_store import CompiledArtifactStore
from vincent.neural_fusion.vincent_native.architecture import HeterogeneousPeerBranch


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        spec = {"repo": "fixture/matrix", "revision": "a" * 40,
                "kind": "matrix_proj", "in_dim": 3, "out_dim": 4}
        self.branch = HeterogeneousPeerBranch(spec, d_model=2, use_int8=False)
        with torch.no_grad():
            self.branch.weight.copy_(torch.arange(12, dtype=torch.float32).reshape(4, 3) / 10)
            self.branch.in_bridge.weight.copy_(torch.tensor([[0.2, 0.4], [0.3, -0.1], [0.5, 0.7]]))
            self.branch.out_bridge.weight.copy_(torch.tensor([[0.2, 0.1, 0.3, 0.4], [-0.1, 0.3, 0.2, 0.5]]))

    def forward(self, x):
        return self.branch(x)


def test_persistent_bridge_fold_cache_is_opt_in_and_warm_reused(tmp_path):
    torch.manual_seed(7)
    model = TinyModel().eval()
    reference = copy.deepcopy(model)
    x = torch.tensor([[0.2, -0.3], [0.7, 0.4]], dtype=torch.float32)
    with torch.no_grad():
        expected = reference(x)

    store = CompiledArtifactStore(tmp_path / "fold-cache")
    cold = BridgeFolder(model, artifact_store=store)
    with torch.no_grad():
        actual = model(x)
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)
    cold.close()
    entries = list((tmp_path / "fold-cache").glob("*.vca"))
    assert len(entries) == 1

    warm = BridgeFolder(model, artifact_store=store)
    with patch.object(warm, "_fold", side_effect=AssertionError("warm cache unexpectedly missed")):
        with torch.no_grad():
            cached = model(x)
    torch.testing.assert_close(cached, expected, rtol=2e-6, atol=2e-7)
    warm.close()
    store.close()


def test_default_bridge_folder_does_not_write_persistent_artifacts(tmp_path):
    model = TinyModel().eval()
    folder = BridgeFolder(model)
    with torch.no_grad():
        model(torch.ones(1, 2))
    folder.close()
    assert not (tmp_path / "fold-cache").exists()

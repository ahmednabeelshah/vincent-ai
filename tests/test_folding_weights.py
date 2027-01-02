import torch
from torch import nn

from vincent.optimization_engine.weights_persistence import (
    resume_weights_if_present, save_weights_sharded, upload_weights)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(8, 8)
        self.b = nn.Parameter(torch.randn(4, 4))

    def forward(self, x):
        return self.a(x)


def test_weights_shard_roundtrip(tmp_path):
    m = Tiny()
    man = save_weights_sharded(m, tmp_path / "w")
    assert man["promotion_allowed"] is False
    assert man["tensor_count"] == len(m.state_dict())
    assert man["total_params"] == sum(p.numel() for p in m.parameters())


def test_trainable_peer_gradients_match_dense():
    """Promoted FP32 peers must receive exact gradients through folding."""
    from experiments.v9b_r3.cpu_inference_bench import build_bench_model
    from vincent.neural_fusion import bridge_fold as BF
    from vincent.optimization_engine.v7_one_billion import (
        promote_peer_buffers_to_trainable_parameters)

    torch.set_num_threads(2)
    results = []
    for folded in (False, True):
        m, _ = build_bench_model(scale=0.03, seed=5, vocab_size=64, max_seq_len=64)
        promote_peer_buffers_to_trainable_parameters(m)
        m.train().requires_grad_(True)
        folder = BF.BridgeFolder(m) if folded else None
        g = torch.Generator().manual_seed(0)
        x = torch.randint(1, 64, (2, 16), generator=g)
        out = m(x, labels=x)
        out["loss"].backward()
        if folder is not None:
            folder.unfold()
        results.append((float(out["loss"].detach()),
                        {n: (None if p.grad is None else p.grad.clone())
                         for n, p in m.named_parameters()}))
        if folder is not None:
            folder.close()
    (loss_d, grads_d), (loss_f, grads_f) = results
    assert abs(loss_d - loss_f) <= 1e-4 * max(1.0, abs(loss_d))
    for n, g in grads_d.items():
        h = grads_f[n]
        assert (g is None) == (h is None), f"grad presence mismatch: {n}"
        if g is not None and float(g.norm()) > 0:
            assert float((g - h).norm()) / float(g.norm()) <= 1e-3, n

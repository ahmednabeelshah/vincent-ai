"""Bounded CPU-only HTTP fixture: parity, actual response-body bytes and order rejection."""
import json
import os
import sys
from collections import Counter

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
pytest.importorskip("transformers")
from q480 import tinyfix
from q480.engine import Cfg, StreamingModel
from q480.official_ref import LayerComparator
from q480.rangeio import Accounting, RangeClient, TensorStore


class CountStore(TensorStore):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.expert_gets = Counter()

    def get_many(self, names):
        names = list(names)
        self.expert_gets.update(n for n in names if ".mlp.experts." in n)
        return super().get_many(names)


@pytest.mark.parametrize("attention", ["eager", "sdpa"])
def test_paired_parity_and_transport_bytes(tmp_path, attention):
    tinyfix.build_tiny(str(tmp_path), seed=3)
    srv, base, _ = tinyfix.serve(str(tmp_path))
    cfgd = json.loads((tmp_path / "config.json").read_text())
    idx = json.loads((tmp_path / "model.safetensors.index.json").read_text())
    cfg = Cfg(cfgd)

    def run(paired):
        acct = Accounting(max_bytes=64 << 20)
        client = RangeClient(base, "o/m", "tinyrev", acct, timeout=20, max_retries=1)
        store = CountStore(client, idx["weight_map"], cache_bytes=0, workers=1, prefetch_window=0)
        try:
            sm = StreamingModel(cfg, store, window=0, attn=attention)
            cmpr = LayerComparator(cfgd, sm, impls=(attention,), paired=paired)
            kvs = [{} for _ in range(cfg.layers)]
            outputs, pos = [], 0
            with torch.no_grad():
                for ids in ([4, 9, 30, 2, 5, 6, 7], [3], [8, 9]):
                    cmpr.set_step(pos, len(ids))
                    logits, next_layer = sm.forward(ids, kvs, pos, hook=cmpr)
                    assert next_layer == cfg.layers
                    outputs.append(logits.clone())
                    pos += len(ids)
            for row in sm.stats["layers"]:
                result = row["compare"][attention]
                assert all(result[k] for k in ("bit_identical", "router_logits_identical", "expert_order_identical")), row
            assert acct.snapshot()["reserved_response_body_bytes"] == 0
            return outputs, kvs, store.expert_gets, acct.snapshot()["response_body_bytes"]
        finally:
            store.pool.shutdown(wait=True)

    try:
        old, new = run(False), run(True)
        assert all(torch.equal(a, b) for a, b in zip(old[0], new[0]))
        assert all(torch.equal(a[k], b[k]) for a, b in zip(old[1], new[1]) for k in ("k", "v"))
        assert old[2] == Counter({k: v * 2 for k, v in new[2].items()})
        assert 0 < new[3] < old[3]
        print(f"attention={attention} legacy_bytes={old[3]} paired_bytes={new[3]} "
              f"legacy_expert_tensor_gets={sum(old[2].values())} paired_expert_tensor_gets={sum(new[2].values())}")
    finally:
        srv.shutdown()
        srv.server_close()


def test_paired_refuses_wrong_order_before_unplanned_read(tmp_path, monkeypatch):
    tinyfix.build_tiny(str(tmp_path), seed=3)
    cfgd = json.loads((tmp_path / "config.json").read_text())
    model = StreamingModel(Cfg(cfgd), None, attn="eager")
    with pytest.raises(ValueError, match="exactly the native"):
        LayerComparator(cfgd, model, impls=("eager", "sdpa"), paired=True)
    cmp = LayerComparator(cfgd, model, paired=True)
    calls = []
    def wrong_order(impl, layer, layer_in, weights, loader):
        loader(2)
    monkeypatch.setattr(cmp, "_official_layer", wrong_order)
    with pytest.raises(RuntimeError, match="traversal differs"):
        cmp.compare_paired(0, None, None, [1, 2], None, lambda e, i: calls.append(e), lambda: None)
    assert calls == []

import json
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
pytest.importorskip("transformers")
from q480 import tinyfix  # noqa: E402
from q480.engine import Cfg, StreamingModel, route, rmsnorm  # noqa: E402
from q480.official_ref import LayerComparator, official_expert, official_router, official_rmsnorm  # noqa: E402
from q480.rangeio import Accounting, RangeClient, TensorStore  # noqa: E402
from q480.engine import expert_forward  # noqa: E402


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("tiny2"))
    tinyfix.build_tiny(d, seed=3)
    srv, base, _ = tinyfix.serve(d)
    idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))
    cfgd = json.load(open(os.path.join(d, "config.json")))
    client = RangeClient(base, "o/m", "tinyrev", Accounting(), timeout=20)
    store = TensorStore(client, idx["weight_map"], cache_bytes=1 << 22)
    yield cfgd, store
    srv.shutdown()


def test_router_parity_recorder(fx):
    cfgd, store = fx
    cfg = Cfg(cfgd)
    torch.manual_seed(1)
    x = (torch.randn(37, cfg.hidden) * 2).to(torch.bfloat16)
    for layer in range(cfg.layers):
        gate = store.get(f"model.layers.{layer}.mlp.gate.weight")
        logits, rw, sel = route(cfg, x, gate)
        o_logits, dense = official_router(cfgd, gate, x)
        mine = torch.zeros(37, cfg.experts, dtype=torch.bfloat16).scatter_(1, sel, rw)
        assert torch.equal(logits, o_logits.reshape(logits.shape))
        assert torch.equal(mine, dense)


def test_expert_and_norm_parity(fx):
    cfgd, store = fx
    cfg = Cfg(cfgd)
    x = torch.randn(5, cfg.hidden).to(torch.bfloat16)
    ws = store.get_many([f"model.layers.1.mlp.experts.2.{n}_proj.weight" for n in ("gate", "up", "down")])
    assert torch.equal(expert_forward(x, *ws), official_expert(cfgd, *ws, x))
    nw = store.get("model.layers.1.input_layernorm.weight")
    assert torch.equal(rmsnorm(x, nw, cfg.eps), official_rmsnorm(nw, cfg.eps, x))


def test_layer_comparator_all_layers_prefill_and_decode(fx):
    cfgd, store = fx
    cfg = Cfg(cfgd)
    sm = StreamingModel(cfg, store, window=2)
    cmpr = LayerComparator(cfgd, sm, impls=("eager", "sdpa"))
    kvs = [{} for _ in range(cfg.layers)]
    ids = [4, 9, 30, 2]
    pos = 0
    cur = ids
    for step in range(3):
        cmpr.set_step(pos, len(cur))
        logits, _ = sm.forward(cur, kvs, pos, hook=cmpr)
        pos += len(cur)
        for info in sm.stats["layers"][-cfg.layers:]:
            e = info["compare"]["eager"]
            assert e["bit_identical"] and e["router_logits_identical"] and e["expert_order_identical"], info
            assert info["compare"]["sdpa"]["max_abs"] < 0.05
        cur = [int(logits[0, -1].float().argmax())]


def test_sdpa_mode_bit_identical_to_official_sdpa(fx):
    cfgd, store = fx
    cfg = Cfg(cfgd)
    sm = StreamingModel(cfg, store, window=2, attn="sdpa")
    cmpr = LayerComparator(cfgd, sm, impls=("sdpa",))
    kvs = [{} for _ in range(cfg.layers)]
    pos = 0
    cur = [4, 9, 30, 2]
    for step in range(4):
        cmpr.set_step(pos, len(cur))
        logits, _ = sm.forward(cur, kvs, pos, hook=cmpr)
        pos += len(cur)
        for info in sm.stats["layers"][-cfg.layers:]:
            e = info["compare"]["sdpa"]
            assert e["bit_identical"] and e["router_logits_identical"] and e["expert_order_identical"], info
        cur = [int(logits[0, -1].float().argmax())] if step != 1 else [5, 6, 7]

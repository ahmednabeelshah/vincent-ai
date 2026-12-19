import json
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
transformers = pytest.importorskip("transformers")

from q480 import tinyfix  # noqa: E402
from q480.engine import Cfg, Checkpoint, StreamingModel  # noqa: E402
from q480.rangeio import Accounting, RangeClient, TensorStore, parse_header  # noqa: E402


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("tiny"))
    model = tinyfix.build_tiny(d)
    srv, base, handler = tinyfix.serve(d)
    idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))
    yield model, d, base, handler, idx
    srv.shutdown()


def make_store(base, idx, **kw):
    client = RangeClient(base, "o/m", "tinyrev", Accounting(), timeout=20, max_retries=3)
    return client, TensorStore(client, idx["weight_map"], **kw)


def test_header_integrity_and_index_match(fixture):
    _, d, base, _, idx = fixture
    client, store = make_store(base, idx)
    names = set()
    total = 0
    for shard in sorted(set(idx["weight_map"].values())):
        h = store.header(shard)
        for n, t in h["tensors"].items():
            names.add(n)
            total += t["data_offsets"][1] - t["data_offsets"][0]
    assert names == set(idx["weight_map"])
    assert total == idx["metadata"]["total_size"]


def test_range_reads_match_file_bytes(fixture):
    _, d, base, handler, idx = fixture
    from safetensors import safe_open
    client, store = make_store(base, idx, verify_double=True)
    name = "model.layers.1.mlp.experts.3.up_proj.weight"
    got = store.get(name)
    with safe_open(os.path.join(d, idx["weight_map"][name]), "pt") as f:
        ref = f.get_tensor(name)
    assert got.dtype == torch.bfloat16 and torch.equal(got, ref)
    assert client.acct.bytes < sum(os.path.getsize(os.path.join(d, s)) for s in set(idx["weight_map"].values()))


def test_corruption_detected_by_double_fetch(fixture):
    _, d, base, handler, idx = fixture
    client, store = make_store(base, idx, verify_double=True)
    state = {"n": 0}

    def corrupt(fname, a, b):
        if b - a < 100:
            return False
        state["n"] += 1
        return state["n"] == 1

    store.header(idx["weight_map"]["lm_head.weight"])
    handler.corrupt = corrupt
    try:
        with pytest.raises(IOError):
            store.get("lm_head.weight")
    finally:
        handler.corrupt = None


def test_full_model_bit_exact_vs_official(fixture):
    model, d, base, _, idx = fixture
    cfgd = json.load(open(os.path.join(d, "config.json")))
    cfg = Cfg(cfgd)
    client, store = make_store(base, idx, cache_bytes=1 << 20)
    sm = StreamingModel(cfg, store, window=2)
    ids = [5, 17, 99, 3, 42]
    kvs = [{} for _ in range(cfg.layers)]
    logits, _ = sm.forward(ids, kvs, 0)
    with torch.no_grad():
        ref = model(torch.tensor([ids]), use_cache=False).logits[:, -1:, :]
    assert torch.equal(logits, ref), (logits.float() - ref.float()).abs().max()


def test_greedy_generation_with_kv_cache_matches_official(fixture):
    model, d, base, _, idx = fixture
    cfg = Cfg(json.load(open(os.path.join(d, "config.json"))))
    client, store = make_store(base, idx, cache_bytes=1 << 20)
    sm = StreamingModel(cfg, store, window=2)
    ids = [7, 8, 9]
    kvs = [{} for _ in range(cfg.layers)]
    out = []
    pos = 0
    cur = list(ids)
    for _ in range(6):
        logits, _ = sm.forward(cur, kvs, pos)
        pos += len(cur)
        nxt = int(logits[0, -1].float().argmax())
        out.append(nxt)
        cur = [nxt]
    with torch.no_grad():
        ref = model.generate(torch.tensor([ids]), max_new_tokens=6, do_sample=False, use_cache=True,
                             pad_token_id=0, eos_token_id=None)[0, len(ids):].tolist()
    assert out == ref


def test_checkpoint_resume_matches_uninterrupted(fixture, tmp_path):
    model, d, base, _, idx = fixture
    cfg = Cfg(json.load(open(os.path.join(d, "config.json"))))
    ids = [11, 12, 13, 14]
    _, store = make_store(base, idx, cache_bytes=1 << 20)
    full, _ = StreamingModel(cfg, store).forward(ids, [{} for _ in range(cfg.layers)], 0)
    ck = Checkpoint(str(tmp_path / "ck"))
    _, store2 = make_store(base, idx, cache_bytes=1 << 20)
    kvs = [{} for _ in range(cfg.layers)]
    r, nxt = StreamingModel(cfg, store2).forward(ids, kvs, 0, ckpt=ck, deadline=0.0)
    assert r is None and nxt == 1
    _, store3 = make_store(base, idx, cache_bytes=1 << 20)
    kvs2 = [{} for _ in range(cfg.layers)]
    res, _ = StreamingModel(cfg, store3).forward(ids, kvs2, 0, ckpt=ck)
    assert torch.equal(res, full)

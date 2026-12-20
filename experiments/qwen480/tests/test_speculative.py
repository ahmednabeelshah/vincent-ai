"""Compare layer-major verification with single-token streaming on synthetic BF16."""
import copy
import pytest
import torch

from q480.engine import Cfg, StreamingModel
from q480.speculative import (AdaptiveBlockSizer, MAX_BLOCK, decode_block,
                              prompt_lookup, verify_greedy)
from q480.tinyfix import TINY, build_tiny


class CountingStore:
    """No cache; count logical tensor bytes, NOT HTTP traffic or latency."""
    def __init__(self, tensors):
        self.tensors = tensors
        self.bytes = 0
        self.names = []
        self.prefetches = []

    def get(self, name):
        t = self.tensors[name]
        self.bytes += t.numel() * t.element_size()
        self.names.append(name)
        return t

    def get_many(self, names):
        return [self.get(n) for n in names]

    def get_rows(self, name, ids):
        t = self.tensors[name][ids]
        self.bytes += t.numel() * t.element_size()
        return t

    def prefetch(self, names):
        self.prefetches.append(list(names))

    def drop(self, names):
        pass


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    # Actual Transformers tiny random checkpoint; never downloads remote weights.
    model = build_tiny(str(tmp_path_factory.mktemp("spec")), seed=456, shard="2MB")
    return model.state_dict()


def setup(weights, impl):
    store = CountingStore(weights)
    cfg = Cfg(TINY)
    # Avoid EOS in oracle fixtures; test EOS separately below.
    cfg.eos = None
    return StreamingModel(cfg, store, attn=impl), store


def empty(model):
    return [{} for _ in range(model.cfg.layers)]


def equal_kv(a, b):
    for l, r in zip(a, b):
        assert torch.equal(l["k"], r["k"])
        assert torch.equal(l["v"], r["v"])


@torch.inference_mode()
def prefix(model):
    kv = empty(model)
    model.forward([3, 17, 23], kv, 0)
    return kv


@torch.inference_mode()
def sequential(model, ids, kv, start):
    return [model.forward([token], kv, start + i)[0] for i, token in enumerate(ids)]


@torch.inference_mode()
def greedy(model, pending, kv, start, count):
    out = []
    for i in range(count):
        pending = int(model.forward([pending], kv, start + i)[0].argmax(-1).item())
        out.append(pending)
    return out


@pytest.mark.parametrize("impl", ["eager", "sdpa"])
@pytest.mark.parametrize("block_size", range(1, 9))
def test_exact_logits_kv_and_tensor_reuse(weights, impl, block_size):
    model, store = setup(weights, impl)
    kv = prefix(model)
    before = copy.deepcopy(kv)
    ids = [4, 9, 27, 38, 4, 9, 27, 38][:block_size]
    store.bytes = 0
    seq_kv = copy.deepcopy(kv)
    seq = sequential(model, ids, seq_kv, 3)
    seq_bytes = store.bytes
    store.bytes = 0
    block, block_kv = decode_block(model, ids, kv, 3)
    block_bytes = store.bytes
    assert len(block) == block_size
    assert all(torch.equal(a, b) for a, b in zip(seq, block))
    equal_kv(seq_kv, block_kv)
    equal_kv(kv, before)
    assert block_bytes <= seq_bytes
    if block_size > 1:
        assert block_bytes < seq_bytes
    print(f"synthetic {impl} block={block_size} logical tensor bytes: serial={seq_bytes} block={block_bytes}; exact logits and KV")


@pytest.mark.parametrize("impl", ["eager", "sdpa"])
def test_acceptance_rejection_and_resume(weights, impl):
    model, _ = setup(weights, impl)
    kv = prefix(model)
    before = copy.deepcopy(kv)
    oracle_kv = copy.deepcopy(kv)
    oracle = greedy(model, 4, oracle_kv, 3, 8)
    # Match all guesses, mismatch immediately, mismatch after two matches.
    for match in (0, 2, 7):
        guesses = oracle[:7]
        if match < 7:
            guesses[match] = (guesses[match] + 1) % model.cfg.vocab
        result = verify_greedy(model, 4, guesses, kv, 3)
        assert result["accepted"] == match
        assert result["tokens"] == oracle[:match + 1]
        ref_kv = copy.deepcopy(kv)
        assert greedy(model, 4, ref_kv, 3, match + 1) == result["tokens"]
        equal_kv(result["kvs"], ref_kv)
        equal_kv(kv, before)
        # Continue from corrected pending token, not a rejected guess.
        if match < 7:
            next_out = verify_greedy(model, result["tokens"][-1], [],
                                     result["kvs"], 3 + match + 1)
            assert next_out["tokens"] == oracle[match + 1:match + 2]
    print(f"synthetic {impl}: verified all-accept, first-rejection and later-rejection; prefix/resume exact")


def test_eos_and_guard(weights):
    model, _ = setup(weights, "eager")
    kv = prefix(model)
    for pending in range(2, 12):
        target = greedy(model, pending, copy.deepcopy(kv), 3, 1)[0]
        if target != pending:
            break
    else:
        pytest.fail("fixture did not produce an EOS distinct from pending")
    model.cfg.eos = [target]
    result = verify_greedy(model, pending, [target, 6], kv, 3)
    assert result["stopped"] and result["tokens"] == [target]
    assert result["kvs"][0]["k"].shape[-2] == 4
    with pytest.raises(ValueError):
        verify_greedy(model, target, [], kv, 3)
    with pytest.raises(ValueError):
        decode_block(model, [pending] * 9, kv, 3)
    with pytest.raises(ValueError):
        decode_block(model, [pending], kv, 4)
    with pytest.raises(ValueError):
        decode_block(model, [-1], kv, 3)
    model.cfg.hidden = 4096
    with pytest.raises(ValueError, match="bounded synthetic"):
        decode_block(model, [pending], kv, 3)


def test_prompt_lookup():
    assert prompt_lookup([4, 5, 9, 8, 4, 5], limit=2) == [9, 8]
    assert prompt_lookup([1, 2, 3]) == []
    assert prompt_lookup([1, 1, 1], limit=0) == []
    with pytest.raises(ValueError):
        prompt_lookup([1, 2], limit=8)


def test_adaptive_block_size_uses_only_verified_acceptance(weights):
    model, _ = setup(weights, "eager")
    kv = prefix(model)
    before = copy.deepcopy(kv)
    oracle = greedy(model, 4, copy.deepcopy(kv), 3, 8)
    sizer = AdaptiveBlockSizer(initial=3)

    guesses = oracle[:sizer.limit()]
    all_match = verify_greedy(model, 4, guesses, kv, 3)
    assert all_match["accepted"] == len(guesses)
    assert sizer.observe(all_match["accepted"], all_match["proposed"],
                         stopped=all_match["stopped"]) == 4

    guesses = oracle[:sizer.limit()]
    guesses[0] = (guesses[0] + 1) % model.cfg.vocab
    early_rejection = verify_greedy(model, 4, guesses, kv, 3)
    assert early_rejection["accepted"] == 0
    assert sizer.observe(early_rejection["accepted"], early_rejection["proposed"],
                         stopped=early_rejection["stopped"]) == 1
    assert sizer.limit(0) == 0
    assert sizer.limit(2) == 1
    before_terminal = sizer.current
    assert sizer.observe(0, 1, stopped=True) == before_terminal
    assert sizer.snapshot() == {
        "minimum": 1, "maximum": MAX_BLOCK - 1, "current": 1,
        "blocks": 3, "total_accepted": 3, "total_proposed": 8,
        "full_acceptance_blocks": 1, "rejected_blocks": 1,
        "terminal_blocks": 1,
    }
    equal_kv(kv, before)


def test_adaptive_block_size_guards():
    for kwargs in (
        {"initial": 0}, {"initial": MAX_BLOCK}, {"minimum": 0},
        {"minimum": 4, "initial": 3}, {"maximum": MAX_BLOCK},
        {"initial": True},
    ):
        with pytest.raises(ValueError):
            AdaptiveBlockSizer(**kwargs)
    sizer = AdaptiveBlockSizer()
    for args in ((-1, 1), (2, 1), (0, MAX_BLOCK), (True, 1)):
        with pytest.raises(ValueError):
            sizer.observe(*args)
    with pytest.raises(ValueError):
        sizer.limit(-1)
    with pytest.raises(ValueError):
        sizer.limit(1.5)
    with pytest.raises(ValueError):
        sizer.observe(0, 1, stopped=1)


@pytest.mark.parametrize("impl", ["eager", "sdpa"])
def test_diverse_tokens_reuse_exact_selected_expert_union(weights, impl):
    model, store = setup(weights, impl)
    kv = prefix(model)
    before = copy.deepcopy(kv)
    # Distinct IDs avoid the intentionally repeated-token pattern in the
    # block-size sweep; routing still comes from the model, not a hand-written
    # expert list.
    ids = [4, 9, 27, 38, 13, 21, 32, 48]

    serial_kv = copy.deepcopy(kv)
    store.bytes = 0
    store.names.clear()
    serial = sequential(model, ids, serial_kv, 3)
    serial_bytes = store.bytes
    serial_expert_reads = sum(".mlp.experts." in name for name in store.names)

    store.bytes = 0
    store.names.clear()
    block, block_kv = decode_block(model, ids, kv, 3)
    block_bytes = store.bytes
    block_expert_names = [name for name in store.names if ".mlp.experts." in name]
    block_experts = {
        (parts[2], parts[5])
        for name in block_expert_names
        for parts in [name.split(".")]
    }

    assert all(torch.equal(a, b) for a, b in zip(serial, block))
    equal_kv(serial_kv, block_kv)
    equal_kv(kv, before)
    assert block_bytes <= serial_bytes
    assert len(block_expert_names) == 3 * len(block_experts)
    assert block_experts
    print(
        f"synthetic {impl} diverse block=8 logical bytes: serial={serial_bytes} "
        f"block={block_bytes}; expert tensor reads serial={serial_expert_reads} "
        f"block={len(block_expert_names)} unique_experts={len(block_experts)}; exact logits/KV"
    )


def test_adaptive_sizer_partial_acceptance_and_recovery():
    sizer = AdaptiveBlockSizer(initial=4)
    assert sizer.observe(2, 4) == 3
    assert sizer.observe(3, 3) == 4
    assert sizer.observe(1, 3) == 2
    assert sizer.snapshot()["total_accepted"] == 6
    assert sizer.snapshot()["total_proposed"] == 10
    assert sizer.snapshot()["full_acceptance_blocks"] == 1
    assert sizer.snapshot()["rejected_blocks"] == 2


def test_block_prefetches_next_attention_and_expert_union(weights):
    model, store = setup(weights, "eager")
    kv = prefix(model)
    before = copy.deepcopy(kv)
    ids = [4, 9, 27, 38, 13, 21, 32, 48]
    logits, block_kv = decode_block(model, ids, kv, 3)

    scheduled = {name for group in store.prefetches for name in group}
    assert "model.layers.1.self_attn.q_proj.weight" in scheduled
    assert "model.norm.weight" in scheduled
    assert "lm_head.weight" in scheduled
    assert any(".mlp.experts." in name for name in scheduled)
    assert len(logits) == len(ids)
    equal_kv(kv, before)
    assert block_kv is not kv

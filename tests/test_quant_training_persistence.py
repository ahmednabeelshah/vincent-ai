"""32B training readiness on CPU (tiny Qwen3, the REAL V5OffloadRuntime): memory-efficient supervised-token loss,
boolean block-diagonal attention under sdpa, and interruption-safe candidate training whose resume is bit-for-bit
identical to an uninterrupted run. No GPU, no downloads."""
import json
import shutil
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("peft")
from helpers import make_tiny_hf  # noqa: E402

from vincent.quant.training import a10g_offload_spec as S  # noqa: E402
from vincent.quant.training import adapter_store as AS  # noqa: E402
from vincent.quant.training import data as D  # noqa: E402
from vincent.quant.training import persistence as P  # noqa: E402
from vincent.quant.training import quality as Q  # noqa: E402
from vincent.quant.training import v5_offload as V  # noqa: E402

torch.set_num_threads(2)
RANK, ALPHA = 4, 8
QWEN3_32B_VOCAB, QWEN3_32B_HIDDEN = 151_936, 5_120


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return make_tiny_hf(tmp_path_factory.mktemp("tiny_persist"))


def _runtime(tiny, scratch, dropout=0.0, attn="eager", **kw):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tiny)
    base = AutoModelForCausalLM.from_pretrained(tiny, attn_implementation=attn)
    base.is_loaded_in_4bit = True
    expected = {n: tuple(p.shape) for n, p in base.named_parameters()}
    ep = base.get_input_embeddings().weight.numel() + base.get_output_embeddings().weight.numel()
    Path(scratch).mkdir(parents=True, exist_ok=True)
    rt = V.V5OffloadRuntime(S.LOCKED, device="cpu", max_seq=256, step_timeout_s=600, **kw)
    model, tok = rt.prepare(base, tok, dropout, expected=expected, rank=RANK, alpha=ALPHA,
                            endpoint_dtype=torch.float32, endpoint_parameters=ep, compute_dtype=torch.float32,
                            scratch=str(scratch))
    return rt, model, tok


def _encoded(tok, n=12, start=1):
    rows = [{"messages": [{"role": "user", "content": f"{a}+{a + 3}=?"},
                          {"role": "assistant", "content": f"{a + a + 3}"}]} for a in range(start, start + n)]
    return [D.encode_chat(tok, r["messages"], 128) for r in rows]


# ================================================================== 1a. supervised-token loss
def _random_case(L=37, V_=53, H=11, seed=0, spans=((3, 9), (15, 16), (20, 36))):
    g = torch.Generator().manual_seed(seed)
    hidden = torch.randn(1, L, H, generator=g, dtype=torch.float64).float()
    weight = torch.randn(V_, H, generator=g).float()
    labels = torch.full((1, L), -100, dtype=torch.long)
    for a, b in spans:
        labels[0, a:b] = torch.randint(0, V_, (b - a,), generator=g)
    return hidden, weight, labels


@pytest.mark.parametrize("chunk", [1, 3, 7, 128])
def test_chunked_loss_equals_full_logit_reference_value_and_gradient(chunk):
    hidden, weight, labels = _random_case()
    h1 = hidden.clone().requires_grad_(True)
    ref = V.assistant_causal_loss(torch.nn.functional.linear(h1, weight), labels)      # V5 verbatim reference
    ref.backward()
    h2 = hidden.clone().requires_grad_(True)
    out = V.supervised_head_loss(h2, labels, weight, chunk)
    out.backward()
    assert out.dtype == torch.float32 and out.shape == ()
    assert torch.allclose(out, ref, rtol=1e-6, atol=1e-7), (float(out), float(ref))
    assert torch.allclose(h2.grad, h1.grad, rtol=1e-5, atol=1e-6)
    # unsupervised positions get exactly zero gradient (no loss term reaches them through the head)
    sup = (labels[0, 1:] != -100).nonzero().squeeze(1)
    mask = torch.ones(hidden.shape[1], dtype=torch.bool)
    mask[sup] = False
    assert torch.count_nonzero(h2.grad[0, mask]) == 0
    with torch.no_grad():                                          # evaluation path builds no gradient buffer
        assert torch.allclose(V.supervised_head_loss(hidden, labels, weight, chunk), ref, rtol=1e-6, atol=1e-7)
    with pytest.raises(RuntimeError, match="no supervised"):
        V.supervised_head_loss(hidden, torch.full_like(labels, -100), weight, chunk)


def test_chunked_loss_scales_with_upstream_gradient():
    hidden, weight, labels = _random_case(seed=3)
    h1 = hidden.clone().requires_grad_(True)
    (3.5 * V.assistant_causal_loss(torch.nn.functional.linear(h1, weight), labels)).backward()
    h2 = hidden.clone().requires_grad_(True)
    (3.5 * V.supervised_head_loss(h2, labels, weight, 4)).backward()
    assert torch.allclose(h2.grad, h1.grad, rtol=1e-5, atol=1e-6)


def test_runtime_chunked_and_full_losses_train_identically(tiny, tmp_path):
    enc = _encoded_cached(tiny)
    results = {}
    for impl in ("full", "chunked"):
        rt, model, tok = _runtime(tiny, tmp_path / impl, loss_impl=impl, loss_chunk_tokens=3)
        opt = rt.v5_make_optimizer(model, 5e-3, 0.01)
        packs = V.pack_sequential(enc[:6], 128)
        losses = [rt.v5_train_step(model, opt, *p) for p in packs] + [rt.v5_train_step(model, opt, *enc[0])]
        evals = [rt.v5_eval_loss(model, *p) for p in packs]
        results[impl] = (losses, evals, {n: p.detach().clone() for n, p in rt.named_params}, rt.last_step["loss_impl"])
        rt.close()
    (lf, ef, wf, kf), (lc, ec, wc, kc) = results["full"], results["chunked"]
    assert (kf, kc) == ("full", "chunked")
    assert lc == pytest.approx(lf, rel=1e-5, abs=1e-6) and ec == pytest.approx(ef, rel=1e-5, abs=1e-6)
    for n in wf:
        assert torch.allclose(wc[n], wf[n], atol=1e-6), n
    with pytest.raises(ValueError):
        V.V5OffloadRuntime(S.LOCKED, device="cpu", loss_impl="sparse")


_ENC = {}


def _encoded_cached(tiny):
    if tiny not in _ENC:
        from transformers import AutoTokenizer
        _ENC[tiny] = _encoded(AutoTokenizer.from_pretrained(tiny), 12)
    return _ENC[tiny]


class _LargestTensor(torch.utils._python_dispatch.TorchDispatchMode):
    """Records the largest tensor any aten op produces (forward and backward)."""

    def __init__(self):
        super().__init__()
        self.max_numel = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in (out if isinstance(out, (tuple, list)) else (out,)):
            if isinstance(t, torch.Tensor):
                self.max_numel = max(self.max_numel, t.numel())
        return out


def test_peak_tensor_sizes_measured_at_qwen3_32b_vocab_and_analytic_1024():
    """Real Qwen3-32B vocabulary (151,936); a small hidden size keeps the CPU matmuls cheap (tensor sizes of the
    V-wide buffers do not depend on H). Measured: largest tensor any op creates, forward + backward."""
    L, H, chunk = 192, 8, 32
    g = torch.Generator().manual_seed(1)
    hidden = torch.randn(1, L, H, generator=g)
    weight = torch.randn(QWEN3_32B_VOCAB, H, generator=g) * 0.1
    labels = torch.full((1, L), -100, dtype=torch.long)
    labels[0, 100:180] = torch.randint(0, QWEN3_32B_VOCAB, (80,), generator=g)    # 80 supervised of 192 tokens
    with _LargestTensor() as full:
        h = hidden.clone().requires_grad_(True)
        V.assistant_causal_loss(torch.nn.functional.linear(h, weight), labels).backward()
    with _LargestTensor() as ch:
        h2 = hidden.clone().requires_grad_(True)
        V.supervised_head_loss(h2, labels, weight, chunk).backward()
    assert torch.allclose(h2.grad, h.grad, rtol=1e-4, atol=1e-9)
    assert full.max_numel >= (L - 1) * QWEN3_32B_VOCAB          # full-vocabulary logits for every position
    assert ch.max_numel <= chunk * QWEN3_32B_VOCAB              # never more than one chunk of logits
    # analytic figures for the locked run: Qwen3-32B, 1,024 tokens, FP32 CPU head
    est = V.loss_memory_estimate(1024, QWEN3_32B_VOCAB, QWEN3_32B_HIDDEN)
    assert est["full"]["largest_tensor_bytes"] == 1024 * 151_936 * 4 == 622_329_856
    assert est["chunked"]["largest_tensor_bytes"] == 128 * 151_936 * 4 == 77_791_232
    assert est["full"]["backward_working_set_bytes"] == 2 * 622_329_856 + 3 * 1023 * 151_936 * 4
    assert est["chunked"]["working_set_bytes"] == 2 * 77_791_232 + 2 * 1023 * 5_120 * 4
    assert est["reduction_factor_working_set"] > 15
    assert "estimate" in est["note"]


# ================================================================== 1b. boolean block-diagonal attention (sdpa)
def test_block_inputs_boolean_mask_and_position_reset():
    bi = V.block_inputs([0, 0, 0, 1, 1, 2], "cpu", torch.bool)
    m = bi["attention_mask"]
    assert m.dtype == torch.bool and m.shape == (1, 1, 6, 6) and m.element_size() == 1
    assert bi["position_ids"].tolist() == [[0, 1, 2, 0, 1, 0]]
    expect = torch.tensor([[1, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0],
                           [0, 0, 0, 1, 0, 0], [0, 0, 0, 1, 1, 0], [0, 0, 0, 0, 0, 1]], dtype=torch.bool)
    assert torch.equal(m[0, 0], expect)
    add = V.block_inputs([0, 0, 0, 1, 1, 2], "cpu", torch.float32)["attention_mask"]
    assert torch.equal(add[0, 0] == 0, expect)                     # eager form: same pattern, additive


def test_sdpa_bool_mask_isolates_documents_and_runtime_uses_it(tiny, tmp_path, monkeypatch):
    rt, model, tok = _runtime(tiny, tmp_path, attn="sdpa")
    assert rt.mask_dtype() == torch.bool
    with torch.no_grad():
        for n, p in rt.named_params:
            if "lora_B" in n:
                p.normal_(0, 0.05)
    base = model.get_base_model()
    decoder = base.get_decoder()
    n_layers = base.config.num_hidden_layers
    seen = []
    decoder_calls = []
    real = torch.nn.functional.scaled_dot_product_attention
    real_decoder_forward = decoder.forward

    def spy(*a, **k):
        q = a[0] if len(a) > 0 else k["query"]
        key = a[1] if len(a) > 1 else k["key"]
        m = k.get("attn_mask", a[3] if len(a) > 3 else None)
        is_causal = bool(k.get("is_causal", a[5] if len(a) > 5 else False))
        seen.append({
            "mask": None if m is None else m.detach().clone(),
            "dtype": None if m is None else m.dtype,
            "is_causal": is_causal,
            "q_len": int(q.shape[-2]),
            "k_len": int(key.shape[-2]),
        })
        return real(*a, **k)

    def spy_decoder(*a, **k):
        decoder_calls.append({"attention_mask": k.get("attention_mask"), "position_ids": k.get("position_ids")})
        return real_decoder_forward(*a, **k)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", spy)
    monkeypatch.setattr(decoder, "forward", spy_decoder)
    enc = _encoded_cached(tiny)[:3]
    (ids, labels, seg), = V.pack_sequential(enc, 128)
    expected_pack_kw = V.block_inputs(seg, "cpu", torch.bool)
    packed = rt.v5_eval_loss(model, ids, labels, seg)
    # packed sequence: runtime supplies the 4D bool block mask and per-document positions; sdpa receives it unchanged
    assert len(decoder_calls) == 1
    assert decoder_calls[0]["attention_mask"] is not None and decoder_calls[0]["attention_mask"].dtype == torch.bool
    assert torch.equal(decoder_calls[0]["attention_mask"], expected_pack_kw["attention_mask"])
    assert torch.equal(decoder_calls[0]["position_ids"], expected_pack_kw["position_ids"])
    assert len(seen) == n_layers
    assert all(c["dtype"] == torch.bool and not c["is_causal"] for c in seen)
    assert all(c["mask"].shape == expected_pack_kw["attention_mask"].shape
               and torch.equal(c["mask"], expected_pack_kw["attention_mask"]) for c in seen)
    seen.clear()
    decoder_calls.clear()
    num = den = 0.0
    for i, l in enc:
        assert rt._inputs(i, l, None)[2] == {} and rt._inputs(i, l, [0] * len(i))[2] == {}
        n = V.supervised_tokens(l)
        num += rt.v5_eval_loss(model, i, l) * n
        den += n
    assert packed == pytest.approx(num / den, rel=1e-5)
    # single document: runtime passes no explicit mask or position_ids; transformers either delegates causality to
    # sdpa(attn_mask=None, is_causal=True) or (e.g. transformers<5 masking_utils) materializes an exact lower-triangular
    # torch.bool causal mask with is_causal=False - never an additive float mask and never non-causal attention
    assert len(decoder_calls) == len(enc)
    assert all(c["attention_mask"] is None and c["position_ids"] is None for c in decoder_calls)
    assert len(seen) == len(enc) * n_layers
    for c in seen:
        q_len, k_len = c["q_len"], c["k_len"]
        assert q_len == k_len and q_len > 1
        if c["mask"] is None:
            assert c["is_causal"] is True
        else:
            assert c["dtype"] == torch.bool and c["is_causal"] is False
            causal = torch.tril(torch.ones((q_len, k_len), dtype=torch.bool, device=c["mask"].device))
            assert c["mask"].shape[-2:] == (q_len, k_len) and torch.equal(c["mask"], causal.expand_as(c["mask"]))
    # single-document functional causality: perturbing the final token must not affect any earlier position
    doc_ids = list(enc[0][0])
    assert len(doc_ids) > 2
    alt_ids = doc_ids[:-1] + [(doc_ids[-1] + 1) % base.config.vocab_size]
    with torch.no_grad():
        h_orig = decoder(input_ids=torch.tensor([doc_ids]), use_cache=False).last_hidden_state
        h_alt = decoder(input_ids=torch.tensor([alt_ids]), use_cache=False).last_hidden_state
    assert torch.allclose(h_orig[0, :-1], h_alt[0, :-1], atol=1e-6)
    assert not torch.allclose(h_orig[0, -1], h_alt[0, -1], atol=1e-4)
    # gradient isolation: the loss on document 1 does not depend on document 0's input embeddings
    emb = base.get_input_embeddings()(torch.tensor([ids])).detach().requires_grad_(True)
    kw = V.block_inputs(seg, "cpu", torch.bool)
    hidden = decoder(inputs_embeds=emb, use_cache=False, **kw).last_hidden_state
    doc1 = [k for k, s in enumerate(seg) if s == 1]
    lab1 = torch.full((1, len(ids)), -100)
    lab1[0, doc1[1]:doc1[-1] + 1] = torch.tensor([labels[k] if labels[k] != -100 else ids[k]
                                                  for k in range(doc1[1], doc1[-1] + 1)])
    V.supervised_head_loss(hidden, lab1, rt.head.weight).backward()
    g = emb.grad[0]
    doc0 = [k for k, s in enumerate(seg) if s == 0]
    doc2 = [k for k, s in enumerate(seg) if s == 2]
    assert torch.count_nonzero(g[doc0]) == 0 and torch.count_nonzero(g[doc2]) == 0
    assert torch.count_nonzero(g[doc1]) > 0
    # per-document positions reset: document 1 inside the pack == document 1 alone
    with torch.no_grad():
        alone = decoder(input_ids=torch.tensor([enc[1][0]]), use_cache=False).last_hidden_state
        inpack = decoder(input_ids=torch.tensor([ids]), use_cache=False, **kw).last_hidden_state
    assert torch.allclose(inpack[0, doc1], alone[0], atol=1e-5)
    rt.close()


# ================================================================== 1c. persistent checkpoints + exact resume
N_STEPS, EVAL_EVERY, DROPOUT = 7, 2, 0.1


class Crash(Exception):
    pass


def _candidate(tiny, root, *, crash_at=None, budget_after=None, resume=False, eval_every=EVAL_EVERY, lr=3e-3,
               keep_init=None):
    """One 'process': fresh model + runtime; init checkpoint created once per root; train the candidate."""
    rt, model, tok = _runtime(tiny, Path(root) / "scratch", dropout=DROPOUT)
    enc = _encoded_cached(tiny)
    packs = [(i, l, None) for i, l in enc[:5]] + V.pack_sequential(enc[5:9], 128)
    val = V.pack_sequential(enc[9:], 128)

    def val_loss():
        num = den = 0.0
        for ids, labels, seg in val:
            n = V.supervised_tokens(labels)
            num += rt.v5_eval_loss(model, ids, labels, seg) * n
            den += n
        return num / den

    init_store = AS.AdapterCheckpointStore(Path(root) / "init", keep_last=1)
    if init_store.entries():
        init = init_store.get(init_store.entries()[0]["id"])
        vl0 = init["metrics"]["validation_loss"]
    else:
        vl0 = val_loss()
        e = init_store.save(model, step=0, metrics={"validation_loss": vl0}, config_hash="c" * 64,
                            dataset_sha256="d" * 64, tag="init")
        init = init_store.get(e["id"])
    store = AS.AdapterCheckpointStore(Path(root) / "lr", keep_last=1)
    count = {"n": 0}

    def on_step(step, loss):
        count["n"] += 1
        if crash_at is not None and step == crash_at:
            raise Crash(f"simulated crash after step {step}")
    left = (lambda: 0.0 if count["n"] >= budget_after else 1e9) if budget_after is not None else (lambda: 1e9)
    try:
        out = P.train_candidate(
            rt, model, store=store, init_store=init_store, init_entry=init, init_validation_loss=vl0, lr=lr,
            weight_decay=0.01, packs=packs, steps=N_STEPS, schedule=Q.LRSchedule.from_fraction(lr, N_STEPS, 0.3, 0.1),
            val_loss=val_loss, eval_every=eval_every, patience=10, min_delta=0.0,
            save_meta={"config_hash": "c" * 64, "dataset_sha256": "d" * 64}, tag="lr_3e-3", seed=8401,
            resume=resume, minutes_left=left, reserve_minutes=1.0, on_step=on_step, log=lambda s: None)
    except Crash:
        out = None
    weights = {n: p.detach().clone() for n, p in rt.named_params}
    rt.close()
    return out, weights, store


def _opt_tensors(store):
    """AdamW state of the newest checkpoint: {key::exp_avg|exp_avg_sq|step: tensor}."""
    from safetensors import safe_open
    m = store.latest_valid(require_optimizer=True)
    out = {}
    for shard in m["optimizer"]["shards"]:
        with safe_open(str(Path(m["_path"]) / shard), framework="pt") as f:
            for k in f.keys():
                out[k] = f.get_tensor(k)
    return m, out


def _same_run(a, b):
    out_a, w_a, store_a = a
    out_b, w_b, store_b = b
    assert set(w_a) == set(w_b) and all(torch.equal(w_a[n], w_b[n]) for n in w_a)          # bit-for-bit weights
    ma, oa = _opt_tensors(store_a)
    mb, ob = _opt_tensors(store_b)
    assert ma["id"] == mb["id"] and ma["step"] == mb["step"] == N_STEPS
    kinds = {k.split("::")[1] for k in oa}
    assert kinds == {"exp_avg", "exp_avg_sq", "step"} and set(oa) == set(ob)
    assert all(torch.equal(oa[k], ob[k]) for k in oa)                                       # bit-for-bit AdamW
    assert all(float(v) == N_STEPS for k, v in oa.items() if k.endswith("::step"))
    assert out_a["losses"] == out_b["losses"] and out_a["lrs"] == out_b["lrs"]               # exact floats
    sa, sb = out_a["stopper"], out_b["stopper"]
    assert (sa["best"], sa["best_step"], sa["bad_rounds"]) == (sb["best"], sb["best_step"], sb["bad_rounds"])
    assert [(h["step"], h["value"]) for h in sa["history"]] == [(h["step"], h["value"]) for h in sb["history"]]
    strip = lambda cs: [(c["step"], c["validation_loss"], c["checkpoint"]["id"]) for c in cs]  # noqa: E731
    assert strip(out_a["considered"]) == strip(out_b["considered"])
    assert [c["step"] for c in out_a["considered"]] == [2, 4, 6, 7]


@pytest.fixture(scope="module")
def uninterrupted(tiny, tmp_path_factory):
    root = tmp_path_factory.mktemp("uninterrupted")
    res = _candidate(tiny, root)
    assert res[0]["finished"] and res[0]["resumed_from"] is None and res[0]["steps_run"] == N_STEPS
    return res


def test_crash_then_resume_is_bit_identical_to_uninterrupted(tiny, tmp_path, uninterrupted):
    out, _, store = _candidate(tiny, tmp_path, crash_at=5)                 # dies after step 5; last checkpoint: step 4
    assert out is None and [m["step"] for m in store.entries()][-1] == 4
    torch.rand(7)                                                          # disturb the RNG: resume must restore it
    with pytest.raises(P.ResumeMismatch):                                  # an existing candidate is never overwritten
        _candidate(tiny, tmp_path, resume=False)
    resumed = _candidate(tiny, tmp_path, resume=True)
    assert resumed[0]["resumed_from"]["step"] == 4 and resumed[0]["finished"]
    _same_run(uninterrupted, resumed)
    # retention: last + best (+ stopper best) only; the manifest of every survivor re-hashes
    kept = resumed[2].entries()
    assert 1 <= len(kept) <= 2 and kept[-1]["step"] == N_STEPS
    for m in kept:
        resumed[2].verify(m)
        files = m["files"]
        assert any(f.startswith("optimizer-") for f in files) and "trainer_state.json" in files


def test_time_budget_stop_saves_exact_resume_point(tiny, tmp_path, uninterrupted):
    out, _, store = _candidate(tiny, tmp_path, budget_after=3)              # stops cleanly after step 3 (no eval)
    assert out["finished"] is False and "time budget" in out["reason"] and out["next_step"] == 3
    last = store.latest_valid(require_optimizer=True)
    ts = json.loads((Path(last["_path"]) / "trainer_state.json").read_text())
    assert last["step"] == 3 and last["metrics"] == {} and ts["candidate"]["kind"] == "time_budget"
    assert ts["candidate"]["next_step"] == 3 and set(ts["rng"]) >= {"python", "torch"}
    assert store._metric_order(store.entries())[0]["step"] == 2                # budget checkpoints are never selected
    resumed = _candidate(tiny, tmp_path, resume=True)
    assert resumed[0]["resumed_from"] == {"id": last["id"], "step": 3, "kind": "time_budget"}
    _same_run(uninterrupted, resumed)


def test_corrupt_latest_checkpoint_falls_back_and_stays_identical(tiny, tmp_path, uninterrupted):
    _candidate(tiny, tmp_path, crash_at=5)
    latest = AS.AdapterCheckpointStore(tmp_path / "lr").entries()[-1]
    assert latest["step"] == 4
    shard = next(f for f in latest["files"] if f.startswith("optimizer-"))
    p = Path(latest["_path"]) / shard
    raw = bytearray(p.read_bytes())
    raw[-3] ^= 0xFF                                                         # torn / bit-rotted optimizer shard
    p.write_bytes(bytes(raw))
    resumed = _candidate(tiny, tmp_path, resume=True)
    # step 4 was retained only as "last"; with keep_last=1 the previous one may be gone -> fall back to whatever
    # valid checkpoint exists (step 2) or to the initial adapter: either way the result is identical
    assert resumed[0]["resumed_from"] is None or resumed[0]["resumed_from"]["step"] < 4
    _same_run(uninterrupted, resumed)


def test_resume_refuses_changed_settings(tiny, tmp_path):
    _candidate(tiny, tmp_path, crash_at=3)
    with pytest.raises(P.ResumeMismatch, match="eval_every"):
        _candidate(tiny, tmp_path, resume=True, eval_every=3)


def test_atomic_json_and_fixed_ids(tmp_path):
    p = tmp_path / "d" / "grid_state.json"
    sha = P.atomic_write_json(p, {"b": 1, "a": [1, 2]})
    assert json.loads(p.read_text()) == {"a": [1, 2], "b": 1}
    import hashlib
    assert hashlib.sha256(p.read_bytes()).hexdigest() == sha
    assert not list(p.parent.glob(".*tmp*"))
    a = P.candidate_ckpt_id("h", "lr_1e-05", 25)
    assert a == P.candidate_ckpt_id("h", "lr_1e-05", 25) != P.candidate_ckpt_id("h", "lr_2e-05", 25)
    assert a.startswith("ckpt-00000025-") and len(a) == len("ckpt-00000025-") + 12
    assert P.candidate_seed(8401, "lr_1e-05") != P.candidate_seed(8401, "lr_2e-05")


def test_store_save_with_fixed_id_replaces_a_stale_directory(tiny, tmp_path):
    from transformers import AutoModelForCausalLM
    from peft import get_peft_model
    m = get_peft_model(AutoModelForCausalLM.from_pretrained(tiny), Q.lora_config(rank=2, alpha=4, dropout=0.0))
    store = AS.AdapterCheckpointStore(tmp_path / "s", keep_last=3)
    e1 = store.save(m, step=5, config_hash="h", dataset_sha256="d", cid="0123456789ab")
    assert e1["id"] == "ckpt-00000005-0123456789ab"
    (Path(e1["path"]) / "COMMITTED").write_text("torn")                    # stale / invalid directory with that id
    assert store.entries() == []
    e2 = store.save(m, step=5, config_hash="h", dataset_sha256="d", cid="0123456789ab")
    assert e2["id"] == e1["id"] and store.verify(store.entries()[0])
    with pytest.raises(ValueError):
        store.save(m, step=6, config_hash="h", dataset_sha256="d", cid="XYZ")
    shutil.rmtree(tmp_path / "s")


@pytest.mark.parametrize("broken", ["rng", "optimizer"])
def test_resume_equivalence_check_is_sensitive(tiny, tmp_path, uninterrupted, monkeypatch, broken):
    """Negative controls: without the RNG restore (LoRA dropout draws differ) or without the AdamW state (moments
    restart at zero) the resumed run is NOT identical, so the equality above is a real check."""
    _candidate(tiny, tmp_path, crash_at=5)
    torch.manual_seed(12345)
    if broken == "rng":
        monkeypatch.setattr(AS, "_set_rng_state", lambda st: None)
    else:
        monkeypatch.setattr(AS.AdapterCheckpointStore, "load_optimizer", lambda self, *a, **k: None)
    resumed = _candidate(tiny, tmp_path, resume=True)
    assert resumed[0]["resumed_from"]["step"] == 4
    w_a, w_b = uninterrupted[1], resumed[1]
    assert not all(torch.equal(w_a[n], w_b[n]) for n in w_a)


# ================================================================== 1d. V6 notebook: self-contained, guarded, resumable
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

from test_quant_training import GPU_PHRASE, NB, ROOT, _run_nb, _write_splits  # noqa: E402

BUILDER = ROOT / "scripts" / "build_quant_v6_notebook.py"


def _builder():
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_v6_nb", BUILDER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_v6_notebook_is_valid_nbformat4_without_outputs_and_deterministic():
    nb = json.loads(NB.read_text())
    try:                                                     # full JSON-schema validation when nbformat is present
        import nbformat
        nbformat.validate(nbformat.reads(NB.read_text(), as_version=4))
    except ImportError:
        pass
    assert nb["nbformat"] == 4 and nb["nbformat_minor"] >= 5 and isinstance(nb["metadata"], dict)
    ids = [c["id"] for c in nb["cells"]]
    assert len(set(ids)) == len(ids) and all(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", i) for i in ids)
    for c in nb["cells"]:
        assert set(c) <= {"cell_type", "id", "metadata", "source", "outputs", "execution_count"}
        assert c["cell_type"] in ("code", "markdown") and isinstance(c["metadata"], dict)
        assert isinstance(c["source"], list) and all(isinstance(x, str) for x in c["source"])
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None          # no outputs committed
        else:
            assert "outputs" not in c and "execution_count" not in c
    b = _builder()
    assert b.render() == b.render() == NB.read_text()                            # deterministic and current
    assert subprocess.run([sys.executable, str(BUILDER), "--check"]).returncode == 0


def test_v6_notebook_pins_the_code_it_runs_and_holds_no_secrets():
    text = NB.read_text()
    src = "".join("".join(c["source"]) for c in json.loads(text)["cells"])
    b = _builder()
    pins = b.pinned_hashes()
    assert set(pins) == set(b.PINNED_SOURCES) and "vincent/quant/training/persistence.py" in pins
    for rel, sha in pins.items():
        assert f'"{rel}": "{sha}"' in src, rel                                  # hashes of the current files
    for needed in ("CONFIRM_GPU", "GPU_CONFIRM_PHRASE", "RESUME_PLAN", "P.train_candidate", "P.atomic_write_json",
                   "/Volumes/", "resolve_destination", "REPO_COMMIT", "loss_impl=LOSS_IMPL"):
        assert needed in src, needed
    secret = re.compile(r"dapi[0-9a-f]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_|hf_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|"
                        r"-----BEGIN|Bearer [A-Za-z0-9]|(?i:password\s*=)|(?i:token\s*=\s*['\"][^'\"]+)")
    assert not secret.search(src), secret.search(src)


def test_v6_notebook_gpu_guard_requires_manual_phrase(tmp_path):
    report, out = _run_nb(tmp_path, {"RUN": "yes", "LICENSE_ACK": "Test Owner 2026-12-09"})
    assert "GPU guard" in report["stopped_reason"] and report["stages"] == {}
    assert report["verdict"] == "FAIL" and report["params"]["gpu_confirmed"] is False
    for stage in ("hardware", "runtime", "data", "load", "stress_1024", "lr_grid"):
        assert f"skip {stage}" in out
    assert report["pinned_sources"]["ok"] and report["loss_memory_estimate"]["vocab"] == 151_936


def test_v6_notebook_refuses_drifted_code(tmp_path):
    fake = tmp_path / "repo"
    for rel in _builder().PINNED_SOURCES:
        (fake / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, fake / rel)
    with open(fake / "vincent/quant/training/v5_offload.py", "a") as f:
        f.write("\n# drift\n")
    report, _ = _run_nb(tmp_path, {"REPO_ROOT": str(fake)})
    ps = report["pinned_sources"]
    assert ps["ok"] is False and ps["files"] == 8 and list(ps["drift"]) == ["vincent/quant/training/v5_offload.py"]
    assert report["spec_check"]["ok"] is False and "differs from the code" in report["spec_check"]["error"]


def _ckpt_files(ck, lr_key):
    out = {}
    for d in sorted((ck / "checkpoints" / f"lr_{lr_key}").glob("ckpt-*")):
        m = json.loads((d / "manifest.json").read_text())
        out[m["id"]] = {f: v["sha256"] for f, v in m["files"].items() if f.endswith(".safetensors")}
    return out


def test_v6_notebook_crash_mid_candidate_then_resume_equals_uninterrupted(tiny, tmp_path):
    d = _write_splits(tmp_path)
    common = {"RUN": "yes", "CONFIRM_GPU": GPU_PHRASE, "LICENSE_ACK": "Test Owner 2026-12-09",
              "TRAIN_JSONL": d["train"], "VALIDATION_JSONL": d["validation"], "TEST_JSONL": d["test"],
              "TINY_PATH": tiny, "TRAIN_ROWS": "0", "VAL_ROWS": "0", "LR_GRID": "5e-4,1e-3", "MAX_STEPS": "5",
              "EVAL_EVERY": "2", "PATIENCE": "5", "LORA_DROPOUT": "0.1", "GEN_MAX_NEW_TOKENS": "1",
              "STRESS_STEPS": "1", "ALLOW_SMALL_DATA_FEASIBILITY": "yes"}
    ref, _ = _run_nb(tmp_path, {**common, "CKPT_DEST": str(tmp_path / "a")}, cpu=True)
    assert ref["verdict"] == "GATE_EVALUATED", ref["stopped_reason"]
    ck = tmp_path / "b"
    # stress (1 step) + lr 5e-4 complete (5 steps) + 3 steps of lr 1e-3, then the "cluster" dies in step 4
    crashed, _ = _run_nb(tmp_path, {**common, "CKPT_DEST": str(ck), "CRASH_AFTER_TRAIN_STEPS": "9"}, cpu=True)
    assert crashed["verdict"] == "FAIL" and "simulated cluster loss" in crashed["stopped_reason"]
    assert set(json.loads((ck / "grid_state.json").read_text())["completed"]) == {"0.0005"}
    assert AS.AdapterCheckpointStore(ck / "checkpoints" / "lr_0.001").entries()[-1]["step"] == 2
    resumed, _ = _run_nb(tmp_path, {**common, "CKPT_DEST": str(ck)}, cpu=True)            # RESUME=auto default
    assert resumed["verdict"] == "GATE_EVALUATED", resumed["stopped_reason"]
    assert resumed["resume_plan"]["in_progress"]["0.001"]["step"] == 2
    assert resumed["stages"]["candidates"]["0.001"]["resumed_from"]["step"] == 2
    assert "skipped" in resumed["stages"]["stress_1024"]
    ga = json.loads((tmp_path / "a" / "grid_state.json").read_text())["completed"]
    gb = json.loads((ck / "grid_state.json").read_text())["completed"]
    for k in ("0.0005", "0.001"):
        for f in ("losses", "lrs", "best_step", "best_validation_loss", "steps_run", "best_ref"):
            assert ga[k][f] == gb[k][f], (k, f)
        assert _ckpt_files(tmp_path / "a", k) == _ckpt_files(ck, k)     # adapter + AdamW shards byte-identical
    assert ref["stages"]["selection"]["checkpoint"] == resumed["stages"]["selection"]["checkpoint"]
    assert ref["stages"]["selection"]["validation_loss"] == resumed["stages"]["selection"]["validation_loss"]

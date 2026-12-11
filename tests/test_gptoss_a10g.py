"""A10G quality candidate: exact memory-saving execution vs the RTX conservative path (CPU evidence only).

Nothing here is GPU evidence. The tests show on CPU that every A10G execution technique computes the
same numbers as the stock path (bitwise where the arithmetic is identical, else within the canonical
thresholds), that the memory estimator bounds measured CPU allocation peaks, that the quality profile
cannot drift from the RTX conservative training configuration, and that the GPU-side component checks
catch real numerical changes.
"""
from tests.gptoss_stack import require_gptoss_stack

require_gptoss_stack()

import copy
import types
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from vincent.gptoss import adapters as A
from vincent.gptoss import equivalence as EQ
from vincent.gptoss import memory as MEM
from vincent.gptoss import memsave as MS
from vincent.gptoss import notebook_runtime as NR
from vincent.gptoss import packing as PK
from vincent.gptoss import pipeline as PL
from vincent.gptoss import profiles as PR
from vincent.gptoss.memtrace import peak_bytes, timeline_peak_bytes
from vincent.gptoss.spec import GptOssSpec, tiny_config
from vincent.gptoss.trainer import batch_loss, evaluate, token_loss

CANON = PR.CANONICAL_THRESHOLDS


# ---------------------------------------------------------------- attention kernel
def _stock_eager():
    from transformers.models.gpt_oss.modeling_gpt_oss import eager_attention_forward
    return eager_attention_forward


def _attn_case(dtype, B=2, H=8, KV=2, T=37, D=16, kind="causal", seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, H, T, D, generator=g).to(dtype)
    k = torch.randn(B, KV, T, D, generator=g).to(dtype)
    v = torch.randn(B, KV, T, D, generator=g).to(dtype)
    sinks = torch.randn(H, generator=g).to(dtype)
    if kind == "packed":
        doc = torch.tensor([[0] * 15 + [1] * 12 + [2] * (T - 27), [0] * 20 + [1] * (T - 25) + [-1] * 5])
        mask = PK.build_masks(doc, 6, dtype)["sliding_attention"]
    elif kind == "sliding":
        mask = PK.build_masks(torch.zeros(B, T, dtype=torch.long), 6, dtype)["sliding_attention"]
    else:
        mask = PK.build_masks(torch.zeros(B, T, dtype=torch.long), T, dtype)["full_attention"]
    return q, k, v, sinks, mask


def _run_attn(fn, q, k, v, sinks, mask, score_elems=None):
    H, KV = q.shape[1], k.shape[1]
    s = sinks.clone().requires_grad_()
    mod = types.SimpleNamespace(num_key_value_groups=H // KV, sinks=s, training=True)
    if score_elems is not None:
        mod._vincent_score_elems = score_elems
    qq, kk, vv = (x.clone().requires_grad_() for x in (q, k, v))
    out, _ = fn(mod, qq, kk, vv, mask, q.shape[-1] ** -0.5)
    probe = torch.randn(out.shape, generator=torch.Generator().manual_seed(9)).to(out.dtype)
    (out.float() * probe.float()).sum().backward()
    return out.detach(), {"q": qq.grad, "k": kk.grad, "v": vv.grad, "sinks": s.grad}


def _rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("kind", ["causal", "sliding", "packed"])
@pytest.mark.parametrize("rows", [1, 3, 5, 36, 37, 1000])
def test_chunked_attention_matches_stock_eager(dtype, kind, rows):
    q, k, v, sinks, mask = _attn_case(dtype, kind=kind)
    ref_out, ref_g = _run_attn(_stock_eager(), q, k, v, sinks, mask)
    elems = q.shape[0] * q.shape[1] * (q.shape[2] + 1) * rows        # exactly `rows` query rows per block
    out, g = _run_attn(MS.chunked_eager_attention_forward, q, k, v, sinks, mask, score_elems=elems)
    if dtype == torch.bfloat16:
        # measured on CPU: bitwise for every block size, mask and gradient (FP32 accumulation of k/v/sink sums)
        assert torch.equal(out, ref_out)
        for n in ref_g:
            assert torch.equal(g[n], ref_g[n]), n
    else:
        # FP32: the BLAS kernel depends on the block's row count (e.g. 1-row blocks), so results agree to FP32
        # rounding only (measured <= 2.3e-7 relative)
        assert _rel(out, ref_out) <= 1e-6
        for n in ref_g:
            assert _rel(g[n], ref_g[n]) <= 1e-6, (n, _rel(g[n], ref_g[n]))


def test_bf16_partial_sums_would_fail_the_threshold():
    """Why the custom backward exists: accumulating per-block BF16 key/value gradients exceeds 1e-3."""
    q, k, v, sinks, mask = _attn_case(torch.bfloat16, T=64, kind="causal")
    _, ref_g = _run_attn(_stock_eager(), q, k, v, sinks, mask)
    H, KV = q.shape[1], k.shape[1]
    qq, kk, vv = (x.clone().requires_grad_() for x in (q, k, v))
    kr, vr = MS._repeat_kv(kk, H // KV), MS._repeat_kv(vv, H // KV)
    outs = [MS._attention_block(qq[:, :, s:s + 4], kr, vr, mask[:, :, s:s + 4], sinks, q.shape[-1] ** -0.5)
            for s in range(0, 64, 4)]                    # autograd over blocks: BF16 partial sums of dK/dV
    out = torch.cat(outs, dim=2).transpose(1, 2).contiguous()
    probe = torch.randn(out.shape, generator=torch.Generator().manual_seed(9)).to(out.dtype)
    (out.float() * probe.float()).sum().backward()
    assert max(_rel(kk.grad, ref_g["k"]), _rel(vv.grad, ref_g["v"])) > 1e-3


def test_chunked_attention_refuses_dropout_and_bad_settings():
    q, k, v, sinks, mask = _attn_case(torch.float32)
    mod = types.SimpleNamespace(num_key_value_groups=4, sinks=sinks, training=True)
    with pytest.raises(ValueError, match="dropout"):
        MS.chunked_eager_attention_forward(mod, q, k, v, mask, 0.25, dropout=0.1)
    with pytest.raises(ValueError):
        MS.block_rows(1, 8, 10, 0)
    m = types.SimpleNamespace(config=types.SimpleNamespace(), modules=lambda: [])
    with pytest.raises(ValueError, match="kernel"):
        MS.set_attention(m, "flash_attention_2")
    with pytest.raises(ValueError):
        MS.set_attention(m, "chunked_eager", score_elems=0)
    with pytest.raises(ValueError):
        MS.set_loss_chunk(m, 0)


def test_chunked_attention_peak_memory_is_lower_and_bounded_by_the_estimator():
    B, H, KV, D, T = 1, 64, 8, 64, 384
    dt = torch.bfloat16
    q, k, v, sinks, _ = _attn_case(dt, B=B, H=H, KV=KV, T=T, D=D)
    mask = PK.build_masks(torch.zeros(B, T, dtype=torch.long), T, dt)["full_attention"]
    se = 1 << 20
    peaks = {}
    for name, fn, elems in (("eager", _stock_eager(), None), ("chunked", MS.chunked_eager_attention_forward, se)):
        peaks[name] = peak_bytes(lambda: _run_attn(fn, q, k, v, sinks, mask, score_elems=elems))["peak"]
    rows = MS.block_rows(B, H, T, se)
    est_eager = B * H * T * (T + 1) * 10
    est_chunk = B * H * rows * (T + 1) * 16 + B * H * T * D * 24
    # per-token tensors this harness holds (q/k/v copies and grads, the FP32 output and probe); the model estimator
    # counts these in its separate qkvo term
    harness = B * H * T * D * 32
    assert peaks["chunked"] < 0.75 * peaks["eager"], peaks
    assert peaks["eager"] <= est_eager + harness and peaks["chunked"] <= est_chunk + harness, (peaks, est_eager, est_chunk)


# ---------------------------------------------------------------- loss
@pytest.mark.parametrize("chunk", [1, 5, 16, 64, 10_000])
def test_chunked_loss_matches_full_loss(chunk):
    g = torch.Generator().manual_seed(0)
    h0 = torch.randn(2, 33, 16, generator=g)
    W = torch.randn(50, 16, generator=g) * 0.3
    lab = torch.randint(0, 50, (2, 33), generator=g)
    lab[:, :20] = -100                                  # leading blocks without supervised tokens
    head = lambda x: F.linear(x, W)
    h1, h2 = h0.clone().requires_grad_(), h0.clone().requires_grad_()
    l1 = token_loss(head(h1), lab); l1.backward()
    l2 = MS.chunked_token_loss(h2, lab, head, chunk); l2.backward()
    assert abs(l1.item() - l2.item()) <= 1e-6
    assert _rel(h2.grad, h1.grad) <= 1e-6
    tot, n = MS.chunked_token_sum(h0, lab, head, chunk)
    assert n == int((lab[:, 1:] != -100).sum()) and abs(tot / n - l1.item()) <= 1e-6
    with pytest.raises(ValueError, match="no supervised"):
        MS.chunked_token_loss(h0, torch.full_like(lab, -100), head, chunk)


# ---------------------------------------------------------------- whole model: A10G path vs RTX conservative path
@pytest.fixture(scope="module")
def tiny_ckpt(tmp_path_factory):
    from transformers import GptOssForCausalLM
    torch.manual_seed(0)
    m = GptOssForCausalLM(tiny_config(heads=4, kv_heads=2, sliding_window=8)).eval()
    return PL.save_official_layout(m, tmp_path_factory.mktemp("a10g"))


def _model(ck, storage, dtype, a10g=False, ckpt=True):
    m = PL.load_model(ck, storage, dtype=dtype)
    A.apply_adapters(m, A.AdapterConfig(scope="attention", rank=4, alpha=8))
    with torch.no_grad():
        g = torch.Generator().manual_seed(3)
        for n, p in m.named_parameters():
            if p.requires_grad:
                p.copy_(torch.randn(p.shape, generator=g) * 0.02)
    if a10g:
        MS.set_attention(m, "chunked_eager", score_elems=2 * 4 * 41 * 5)     # 5-row blocks at 40 tokens
        MS.set_loss_chunk(m, 7)
    NR._set_checkpointing(m, ckpt)
    m.train()
    return m


def _batch(T=40, seed=1):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(3, 300, (2, T), generator=g)
    lab = ids.clone()
    lab[:, :12] = -100
    return {"input_ids": ids, "labels": lab}


def _packed(T=40, seed=2):
    """A packed row from the real packer (labels never cross document boundaries)."""
    g = torch.Generator().manual_seed(seed)
    docs = []
    for n in (14, 17, 9):
        ids = torch.randint(3, 300, (n,), generator=g).tolist()
        docs.append({"input_ids": ids, "labels": [-100] * 3 + ids[3:]})
    rows = PK.pack(docs, T, 0)
    return {"input_ids": rows.input_ids[:1], "labels": rows.labels[:1], "doc_ids": rows.doc_ids[:1],
            "position_ids": rows.position_ids[:1]}


LOSS = lambda m, b: batch_loss(m, b)["loss"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_a10g_path_is_equivalent_to_rtx_conservative_path(tiny_ckpt, dtype):
    ref = _model(tiny_ckpt, "bf16", dtype)
    cand = _model(tiny_ckpt, "mxfp4", dtype, a10g=True)
    r = EQ.measure(EQ.model_run(ref, LOSS), EQ.model_run(cand, LOSS), _batch(), label="a10g_vs_rtx")
    assert r["passed"], r["problems"]
    assert r["control_rel_l2"] == 0.0 and r["bound"] == CANON["max_relative_l2"]
    assert all(a._vincent_last_blocks == 8 for a in MS.attention_modules(cand))
    if dtype == torch.bfloat16:
        assert r["rel_l2"] == 0.0 and r["candidate"]["bitwise_equal"] == r["candidate"]["tensors"]
    else:
        assert r["rel_l2"] < 1e-6
    sw = ref.config.sliding_window
    packed = _packed()
    rp = EQ.measure(NR.training_path_run(ref, sw, True, "cpu", dtype), NR.training_path_run(cand, sw, True, "cpu", dtype),
                    packed, label="packed_training_path")
    assert rp["passed"], rp["problems"]
    assert evaluate(cand, [_batch()]) == pytest.approx(evaluate(ref, [_batch()]), abs=1e-5)


def test_a10g_reference_path_with_offload_equals_training_path(tiny_ckpt):
    cand = _model(tiny_ckpt, "mxfp4", torch.bfloat16, a10g=True)
    sw = cand.config.sliding_window
    packed = _packed()
    r = EQ.measure(NR.reference_path_run(cand, "cpu", offload=True), NR.training_path_run(cand, sw, True, "cpu",
                                                                                          torch.bfloat16), packed)
    assert r["passed"], r["problems"]
    plain = NR.reference_path_run(cand, "cpu")(packed)
    off = NR.reference_path_run(cand, "cpu", offload=True)(packed)
    assert plain[0] == off[0] and all(torch.equal(plain[1][n], off[1][n]) for n in plain[1])


def test_offload_moves_activations_and_never_weights(tiny_ckpt):
    m = _model(tiny_ckpt, "mxfp4", torch.float32, a10g=True, ckpt=False)
    with MS.offload_activations(m) as st:
        loss = LOSS(m, _batch())
    loss.backward()
    assert st["offloaded_tensors"] > 0 and st["offloaded_bytes"] > 0 and st["kept_tensors"] > 0


def test_chunked_generation_matches_eager_generation(tiny_ckpt):
    ref = _model(tiny_ckpt, "bf16", torch.float32, ckpt=False).eval()
    cand = _model(tiny_ckpt, "mxfp4", torch.float32, a10g=True, ckpt=False).eval()
    MS.set_attention(cand, "chunked_eager", score_elems=2 * 4 * 25 * 3)
    ids = torch.randint(3, 300, (2, 24), generator=torch.Generator().manual_seed(4))
    am = torch.ones_like(ids)
    am[1, :5] = 0                                                         # left padding
    kw = dict(attention_mask=am, max_new_tokens=6, do_sample=False, pad_token_id=0)
    with torch.no_grad():
        a = ref.generate(ids, **kw)
        b = cand.generate(ids, **kw)
        la = ref(input_ids=ids, attention_mask=am).logits
        lb = cand(input_ids=ids, attention_mask=am).logits
    assert torch.equal(a, b)
    assert torch.allclose(la[am.bool()], lb[am.bool()], rtol=0, atol=1e-5)


def test_aux_loss_with_chunked_loss_is_refused(tiny_ckpt):
    m = _model(tiny_ckpt, "mxfp4", torch.float32, a10g=True)
    with pytest.raises(ValueError, match="aux"):
        batch_loss(m, _batch(), aux_coef=0.01)


# ---------------------------------------------------------------- component evidence (what the A10G receipt measures)
def test_component_evidence_passes_for_exact_techniques_and_catches_real_changes(tiny_ckpt, monkeypatch):
    prof = PR.load("gptoss_a10g_quality")
    m = _model(tiny_ckpt, "mxfp4", torch.bfloat16, a10g=True)
    b = NR.micro_batch(PK.pack([{"input_ids": list(range(3, 40)), "labels": [-100] * 10 + list(range(13, 40))},
                                {"input_ids": list(range(50, 70)), "labels": list(range(50, 70))}], 64, 0),
                       [0], m.config.sliding_window, torch.bfloat16)
    b = {k: v for k, v in b.items() if k != "doc_ids"}
    p = copy.deepcopy(prof)
    p["placement"].update(attention_score_elems=2 * 4 * 65 * 5, loss_chunk_tokens=7)
    MS.apply_profile(m, p)
    ev = MS.component_evidence(m, p, b, reference_storage="bf16")
    assert set(ev) == {"component_attention_sliding_attention", "component_attention_full_attention",
                       "component_loss", "component_experts"}
    for k, e in ev.items():
        assert e["passed"], (k, e["problems"])
        assert EQ.recompute(e)["passes"]
    # a wrong attention kernel (scale error) is caught
    real = MS._attention_block
    monkeypatch.setattr(MS, "_attention_block", lambda q, k, v, mk, s, sc: real(q, k, v, mk, s, sc * 1.01))
    bad = MS.component_evidence(m, p, b, reference_storage="bf16")
    assert not bad["component_attention_full_attention"]["passed"]
    monkeypatch.setattr(MS, "_attention_block", real)
    # corrupted packed experts (one scale exponent off by one) are caught
    mx = m.model.layers[0].mlp.experts
    ref_mod = MS.stock_experts_from_packed(m, mx)
    inp = MS.capture_inputs(mx, lambda: m.model(**b))
    hit = int(inp["args"][1].reshape(-1)[0])
    mx.gate_up_scales[hit] += 1
    r = EQ.measure(MS.experts_component_run(ref_mod, inp), MS.experts_component_run(mx, inp), b)
    mx.gate_up_scales[hit] -= 1
    assert not r["passed"] and r["rel_l2"] > 1e-2


# ---------------------------------------------------------------- profile: same training config as RTX conservative
def test_a10g_quality_profile_matches_rtx_conservative_and_fits():
    q, cons = PR.load("gptoss_a10g_quality"), PR.load("gptoss_rtx6000_conservative")
    assert PR.check_quality_candidate(q, cons) == []
    for k in ("model", "adapters", "train", "thresholds"):
        assert q[k] == cons[k]
    assert q["train"]["seq_len"] == 2048 and q["thresholds"] == CANON
    rep = PR.report("gptoss_a10g_quality")
    assert rep["fit"]["fits"] and rep["fit"]["headroom_gib"] > 1.0
    est = rep["estimate"]
    assert est["reference_path_gib"] <= rep["fit"]["budget_gib"] and 0 < est["reference_host_gib"] < 16
    # the same training config with the stock eager kernel and unchunked loss does not fit the A10G
    stock = copy.deepcopy(q)
    for k in ("attention_kernel", "attention_score_elems", "loss_chunk_tokens"):
        stock["placement"].pop(k)
    with pytest.raises(PR.ProfileError, match="exceeds budget"):
        PR.validate(stock)


@pytest.mark.parametrize("mutate,needle", [
    (lambda p: p["train"].__setitem__("lr", 2e-4), "train differs"),
    (lambda p: p["train"].__setitem__("seq_len", 1024), "train differs"),
    (lambda p: p["train"].__setitem__("grad_accum", 32), "train differs"),
    (lambda p: p["adapters"].__setitem__("rank", 8), "adapters differs"),
    (lambda p: p["adapters"].__setitem__("train_router", True), "adapters differs"),
    (lambda p: p["thresholds"].__setitem__("max_loss_abs_diff", 1e-3), "thresholds"),
    (lambda p: p["thresholds"].__setitem__("max_relative_l2", 1e-4), "thresholds"),
    (lambda p: p["precision"].__setitem__("adapter_dtype", "bfloat16"), "precision.adapter_dtype"),
    (lambda p: p["precision"].__setitem__("matmul", "tf32"), "precision.matmul"),
    (lambda p: p["placement"].__setitem__("optimizer", "cpu_fp32_adamw"), "placement.optimizer"),
    (lambda p: p["placement"].__setitem__("gradient_checkpointing", False), "gradient_checkpointing"),
    (lambda p: p["placement"].__setitem__("head", "cpu"), "placement.head"),
    (lambda p: p["placement"].__setitem__("attention_kernel", "flash_attention_2"), "attention_kernel"),
    (lambda p: p["placement"].__setitem__("attention_score_elems", 0), "attention_score_elems"),
    (lambda p: p["placement"].__setitem__("attention_score_elems", True), "attention_score_elems"),
    (lambda p: p["placement"].__setitem__("loss_chunk_tokens", -1), "loss_chunk_tokens"),
    (lambda p: p["placement"].__setitem__("loss_chunk_tokens", None), "exceeds budget"),
    (lambda p: p["placement"].__setitem__("reference_activation_offload", "none"), "reference path"),
    (lambda p: p["placement"].__setitem__("reference_activation_offload", "disk"), "reference_activation_offload"),
    (lambda p: p["precision"].__setitem__("expert_storage", "bf16"), "exceeds budget"),
    (lambda p: p.__setitem__("reference_profile", "gptoss_rtx6000_optimized"), "differs"),
    (lambda p: p.__setitem__("reference_profile", "gptoss_nonexistent"), "unknown"),
    (lambda p: p["evaluation"].__setitem__("generation_batch", 0), "generation_batch"),
    (lambda p: p["limits"].__setitem__("vram_stop_fraction", 0.95), "vram_stop_fraction"),
])
def test_quality_profile_refuses_drift(mutate, needle):
    p = PR.load("gptoss_a10g_quality")
    mutate(p)
    with pytest.raises(PR.ProfileError, match=needle):
        PR.validate(p)


def test_loss_chunk_requires_zero_aux_coefficient():
    p = PR.load("gptoss_a10g_quality")
    p["train"]["aux_coef"] = 0.01
    with pytest.raises(PR.ProfileError, match="aux_coef"):
        PR.validate(p)


def test_host_memory_preflight_for_offloaded_reference_path():
    q = PR.load("gptoss_a10g_quality")
    assert NR.host_memory_problems(q, "validate", 16.0)                  # g5.xlarge-class host: blocked
    assert NR.host_memory_problems(q, "validate", 32.0) == []            # g5.2xlarge-class host
    assert NR.host_memory_problems(q, "validate", None)
    assert NR.host_memory_problems(q, "train", 16.0) == []               # training does not offload
    assert NR.host_memory_problems(PR.load("gptoss_rtx6000_conservative"), "validate", 8.0) == []


def test_estimator_corrections_are_stated():
    """The loss term now models the trainer's unchunked loss (it used to assume a 1024-token chunk)."""
    ad = A.AdapterConfig(scope="attention", rank=16, alpha=32)
    full = MEM.estimate(MEM.MemoryPlan("mxfp4", 2048), ad)["terms_gib"]["logits_chunk"]
    chunk = MEM.estimate(MEM.MemoryPlan("mxfp4", 2048, ce_chunk=256), ad)["terms_gib"]["logits_chunk"]
    assert full == pytest.approx(2048 * 201088 * 12 / MEM.GiB + 2048 * 2880 * 4 / MEM.GiB)
    assert chunk < full / 7
    with pytest.raises(ValueError):
        MEM.estimate(MEM.MemoryPlan("mxfp4", 2048, attention="flash"), ad)


# ---------------------------------------------------------------- estimator vs a real-size layer on CPU
def _real_layer_model(T_vocab=4096, dtype=torch.bfloat16):
    from transformers import GptOssConfig, GptOssForCausalLM
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssRotaryEmbedding
    from vincent.gptoss.mxfp4 import MXFP4Experts
    from vincent.gptoss.spec import SPEC_DIR
    cfg = GptOssConfig.from_pretrained(SPEC_DIR)
    if hasattr(cfg, "quantization_config"):
        delattr(cfg, "quantization_config")
    cfg.num_hidden_layers, cfg.vocab_size, cfg.layer_types = 1, T_vocab, ["full_attention"]
    cfg._attn_implementation, cfg.pad_token_id = "eager", 0
    with torch.device("meta"):
        m = GptOssForCausalLM(cfg)
    g = torch.Generator().manual_seed(0)
    E, H, I = cfg.num_local_experts, cfg.hidden_size, cfg.intermediate_size
    m.model.layers[0].mlp.experts = MXFP4Experts(
        torch.randint(0, 256, (E, 2 * I, H // 32, 16), dtype=torch.uint8, generator=g),
        torch.randint(118, 124, (E, 2 * I, H // 32), dtype=torch.uint8, generator=g), torch.zeros(E, 2 * I),
        torch.randint(0, 256, (E, H, I // 32, 16), dtype=torch.uint8, generator=g),
        torch.randint(118, 124, (E, H, I // 32), dtype=torch.uint8, generator=g), torch.zeros(E, H),
        compute_dtype=dtype)
    m.to_empty(device="cpu")
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "experts" not in n:
                p.normal_(0, 0.02, generator=g)
    m.model.rotary_emb = GptOssRotaryEmbedding(cfg)
    m = m.to(dtype)
    A.apply_adapters(m, A.AdapterConfig(scope="attention", rank=16, alpha=32))
    return m, cfg


def test_allocation_event_peak_equals_memory_timeline_peak():
    """memtrace.peak_bytes (allocation events only) and the profiler memory timeline (needs stack and shape
    recording) agree exactly on a training step, eager and chunked."""
    torch.manual_seed(0)
    from transformers import GptOssForCausalLM
    cfg = tiny_config()
    cfg._attn_implementation = "eager"
    m = GptOssForCausalLM(cfg)
    A.apply_adapters(m, A.AdapterConfig(scope="attention", rank=4, alpha=8))
    m.train()
    ids = torch.randint(3, cfg.vocab_size, (2, 48))
    for kern, ce in (("eager", None), ("chunked_eager", 16)):
        MS.set_attention(m, kern, 2 * cfg.num_attention_heads * 49 * 8)
        MS.set_loss_chunk(m, ce)
        step = lambda: batch_loss(m, {"input_ids": ids, "labels": ids})["loss"].backward()  # noqa: E731
        step()
        m.zero_grad(set_to_none=True)
        a = peak_bytes(step)
        m.zero_grad(set_to_none=True)
        b = timeline_peak_bytes(step)
        m.zero_grad(set_to_none=True)
        assert a == b and a["peak"] > 0, (kern, a, b)


def _measure_real_layer(dtype_name, kern, T):
    """Child-process side of ``_real_layer_peaks``: one kernel, one training step, the allocation peak."""
    m, cfg = _real_layer_model(dtype={"bf16": torch.bfloat16, "fp32": torch.float32}[dtype_name])
    NR._set_checkpointing(m, True)
    m.train()
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(3, cfg.vocab_size, (1, T), generator=g)
    lab = ids.clone()
    lab[:, : T // 4] = -100
    MS.set_attention(m, kern, 1 << 22)
    MS.set_loss_chunk(m, None if kern == "eager" else 256)
    peak = peak_bytes(lambda: batch_loss(m, {"input_ids": ids, "labels": lab})["loss"].backward())["peak"]
    return {"peak": peak, "blocks": [getattr(a, "_vincent_last_blocks", 1) for a in MS.attention_modules(m)],
            "config": cfg.to_dict()}


def _real_layer_peaks(dtype_name, T=1024):
    """Train one full-width GPT-OSS-20B layer (64 heads, 32 packed experts, top-4) for one step at T tokens,
    eager and chunked, and return the measured allocation peak, the estimator's BF16 activation bound split into
    activation terms and trainable-parameter gradients, and the chunked attention block count.

    Each kernel runs in its own process, so its multi-gigabyte heap goes back to the OS instead of staying in the
    test session (CI runners have 7.9 GB). A fixed glibc mmap threshold there keeps the process's RSS close to its
    live tensors. Neither changes what is measured: the profiler counts tensor allocations."""
    import json
    import os
    import subprocess
    import sys
    root = str(Path(__file__).resolve().parents[1])
    env = dict(os.environ, MALLOC_MMAP_THRESHOLD_="1048576")
    ad = A.AdapterConfig(scope="attention", rank=16, alpha=32)
    out = {}
    for kern, ce in (("eager", None), ("chunked_eager", 256)):
        code = ("import json, sys; sys.path.insert(0, {r!r}); from tests import test_gptoss_a10g as T; "
                "print('RESULT ' + json.dumps(T._measure_real_layer({d!r}, {k!r}, {t})))").format(r=root, d=dtype_name, k=kern, t=T)
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=root, timeout=540)
        res = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")]
        assert r.returncode == 0 and res, (r.returncode, r.stderr[-3000:])
        child = json.loads(res[-1][len("RESULT "):])
        spec = GptOssSpec.from_config(child["config"])
        est = MEM.estimate(MEM.MemoryPlan("mxfp4", T, attention=kern, score_elems=1 << 22, ce_chunk=ce), ad, spec)
        t = est["terms_gib"]
        act = (t["expert_transient"] + t["checkpointed_inputs"] + t["layer_recompute_peak"] + t["logits_chunk"]) * MEM.GiB
        out[kern] = {"peak": child["peak"], "act": act, "grads": est["trainable_parameters"] * 4, "blocks": child["blocks"]}
    return out


def _native_bf16_matmul():
    """True when this CPU has BF16 matrix instructions (AVX-512 core / AMX) that torch's oneDNN path uses.
    Without them torch falls back to a reference BF16 GEMM ~400x slower than FP32 (8 s for one 128x2880x5760
    product on an AVX2-only CPU, measured), and a full-width BF16 training step (~1e12 FLOPs) takes about an hour."""
    try:
        return bool(torch.backends.mkldnn.is_available() and torch.ops.mkldnn._is_mkldnn_bf16_supported())
    except (AttributeError, RuntimeError):
        return False


def _cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            return next((ln.split(":", 1)[1].strip() for ln in f if ln.startswith("model name")), "unknown CPU")
    except OSError:
        return "unknown CPU"


@pytest.mark.skipif(not _native_bf16_matmul(),
                    reason=f"needs native BF16 GEMM: torch's oneDNN reports no BF16 matrix support on {_cpu_model()}, "
                           "so a full-width BF16 step would take ~1 hour (the FP32-compute calibration runs instead)")
def test_estimator_bounds_measured_peak_of_a_real_size_layer():
    """One GPT-OSS-20B layer at full width trained in BF16 at 1024 tokens on CPU: the estimator's activation terms
    must bound the measured allocation peak, eager and chunked."""
    r = _real_layer_peaks("bf16")
    for kern, v in r.items():
        assert v["peak"] <= v["act"] + v["grads"], (kern, v["peak"] / 2 ** 20, (v["act"] + v["grads"]) / 2 ** 20)
    assert r["chunked_eager"]["peak"] < r["eager"]["peak"]
    assert min(r["chunked_eager"]["blocks"]) > 1


def test_estimator_bounds_measured_peak_of_a_real_size_layer_fp32_compute():
    """The same full-width layer and step in FP32 compute, which every CPU runs at full speed. Each floating
    tensor is at most twice as wide as in BF16 and BF16's cast copies vanish, so peak_fp32 <= 2 * peak_bf16;
    a measured FP32 peak above twice the BF16 activation terms would prove those terms too small."""
    r = _real_layer_peaks("fp32")
    for kern, v in r.items():
        assert v["peak"] <= 2 * v["act"] + v["grads"], (kern, v["peak"] / 2 ** 20, (2 * v["act"] + v["grads"]) / 2 ** 20)
    assert r["chunked_eager"]["peak"] < r["eager"]["peak"]
    assert min(r["chunked_eager"]["blocks"]) > 1


# ---------------------------------------------------------------- MXFP4 direct dequantization
def test_direct_mxfp4_dequantization_is_bitwise_exhaustive():
    from vincent.gptoss import mxfp4 as MX
    b = torch.arange(256, dtype=torch.uint8).repeat(256).reshape(-1, 1, 16)           # every byte under every scale
    sc = torch.arange(256, dtype=torch.uint8).repeat_interleave(16).reshape(-1, 1)
    assert b.shape[0] == sc.shape[0] == 4096
    for dt, iv in ((torch.bfloat16, torch.int16), (torch.float32, torch.int32)):
        ref = MX.unpack_rows(b, sc, torch.float32).to(dt)
        got = MX.unpack_rows_direct(b, sc, dt)
        assert torch.equal(ref.view(iv), got.view(iv)), dt                            # incl. NaN/Inf/subnormal bits
    with pytest.raises(TypeError):
        MX.unpack_rows_direct(b.int(), sc, torch.bfloat16)
    half = MX.unpack_rows_direct(b, sc, torch.float16)                                 # falls back to the FP32 path
    assert torch.equal(half.view(torch.int16), MX.unpack_rows(b, sc, torch.float32).to(torch.float16).view(torch.int16))


def test_direct_dequantization_lowers_transient_memory():
    from vincent.gptoss import mxfp4 as MX
    g = torch.Generator().manual_seed(0)
    blocks = torch.randint(0, 256, (1152, 90, 16), dtype=torch.uint8, generator=g)
    scales = torch.randint(118, 130, (1152, 90), dtype=torch.uint8, generator=g)
    old = peak_bytes(lambda: MX.unpack_rows(blocks, scales, torch.float32).transpose(0, 1).to(torch.bfloat16))["peak"]
    new = peak_bytes(lambda: MX.unpack_rows_direct(blocks, scales, torch.bfloat16).transpose(0, 1))["peak"]
    w = blocks.numel() * 2 * 2                                                          # BF16 weight bytes
    assert new < 0.8 * old and new <= 7 * w, (old / w, new / w)

"""ResidentRuntime (RTX optimized placement) against the validated V7 path, CPU only (tiny Qwen3).

On CPU the 'device' is the CPU, so these tests verify the resident CODE PATH (endpoint move and routes, device-master
AdamW, the equivalence check and its failure detection), not GPU numerics: the live gate 10 measures those.
"""
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("peft")
from helpers import make_tiny_hf  # noqa: E402

from vincent.gpu_readiness import profiles as P  # noqa: E402
from vincent.gpu_readiness import resident as R  # noqa: E402
from vincent.quant.training import a10g_offload_spec as S  # noqa: E402
from vincent.quant.training import data as D  # noqa: E402
from vincent.quant.training import v5_offload as V5  # noqa: E402
from vincent.quant.training import v7_memory as V7  # noqa: E402

torch.set_num_threads(2)
RANK, ALPHA = 4, 8


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return make_tiny_hf(tmp_path_factory.mktemp("tiny_res"), layers=3)


def _prepared(tiny, tmp_path, cls, dropout=0.1, prep_kw=None, **kw):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tiny)
    base = AutoModelForCausalLM.from_pretrained(tiny, attn_implementation="eager")
    base.is_loaded_in_4bit = True
    expected = {n: tuple(p.shape) for n, p in base.named_parameters()}
    ep = base.get_input_embeddings().weight.numel() + base.get_output_embeddings().weight.numel()
    rec = {}
    Path(tmp_path).mkdir(parents=True, exist_ok=True)
    rt = cls(S.LOCKED, device="cpu", record=rec, max_seq=256, step_timeout_s=600, **kw)
    model, tok = rt.prepare(base, tok, dropout, expected=expected, rank=RANK, alpha=ALPHA,
                            endpoint_dtype=torch.float32, endpoint_parameters=ep, compute_dtype=torch.float32,
                            scratch=str(tmp_path), **(prep_kw or {}))
    with torch.no_grad():
        for i, (n, p) in enumerate(rt.named_params):
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator=torch.Generator().manual_seed(i)) * 0.05)
    return rt, model, tok, rec


def _packed(tok, n=5):
    enc = [D.encode_chat(tok, [{"role": "user", "content": f"{a}*{a + 2}=?"},
                               {"role": "assistant", "content": f"{a * (a + 2)}"}], 256) for a in range(1, n + 1)]
    return V5.pack_sequential(enc, 256)[0]


def test_resident_stress_is_bitwise_equal_to_validated_v7_path(tiny, tmp_path):
    rt7, m7, tok, _ = _prepared(tiny, tmp_path / "a", V7.V7MemoryRuntime, activation_offload=True)
    rtr, mr, _, rec = _prepared(tiny, tmp_path / "b", R.ResidentRuntime)
    assert rtr.endpoints_resident and rec["resident_endpoints"]["dtype"] == "float32"
    assert rtr.embed.weight.untyped_storage().data_ptr() != 0 and not rtr.activation_offload
    pk = _packed(tok)
    torch.manual_seed(5)
    s7 = rt7.stress(m7, pk, steps=3, lr=1e-3, weight_decay=0.01)
    torch.manual_seed(5)
    sr = rtr.stress(mr, pk, steps=3, lr=1e-3, weight_decay=0.01)
    assert s7["passed"] and sr["passed"] and s7["eval_loss"] == sr["eval_loss"]
    assert [s["loss"] for s in s7["steps"]] == [s["loss"] for s in sr["steps"]]
    for (n7, p7), (nr, pr) in zip(rt7.named_params, rtr.named_params):
        assert n7 == nr and torch.equal(p7, pr)
    assert rec["optimizer_plan"]["device"] == "cpu" and "optimizer_device" in rtr.last_step


def test_endpoint_values_after_move_equal_the_verified_fp32_mapping(tiny, tmp_path):
    rt, model, tok, rec = _prepared(tiny, tmp_path, R.ResidentRuntime, prep_kw={"move_endpoints": False})
    before = (rt.embed.weight.detach().clone(), rt.head.weight.detach().clone())
    assert not rt.endpoints_resident and all(f["readback_verified"] for f in rec["offloaded"]["files"])
    rt.move_endpoints()
    assert torch.equal(before[0], rt.embed.weight) and torch.equal(before[1], rt.head.weight)
    ids = torch.tensor([[1, 2, 3]])
    assert torch.equal(rt.embed(ids), torch.nn.functional.embedding(ids, before[0]))


def test_placement_equivalence_passes_and_detects_a_wrong_resident_head(tiny, tmp_path, monkeypatch):
    rt, model, tok, rec = _prepared(tiny, tmp_path / "ok", R.ResidentRuntime, prep_kw={"move_endpoints": False})
    pk = _packed(tok)
    eq = rt.placement_equivalence(model, *pk)
    assert eq["passed"] and eq["bitwise_equal"] and eq["control"]["relative_l2"] == 0
    assert rt.endpoints_resident and rec["placement_equivalence"] is eq
    with pytest.raises(RuntimeError, match="validated CPU placement first"):
        rt.placement_equivalence(model, *pk)

    rt2, model2, _, _ = _prepared(tiny, tmp_path / "bad", R.ResidentRuntime, prep_kw={"move_endpoints": False})
    real_move = R.ResidentRuntime.move_endpoints

    def corrupt_move(self):                        # a resident head that differs from the verified FP32 values
        out = real_move(self)
        with torch.no_grad():
            # non-uniform: a constant shift of every logit would leave the softmax (and the loss) unchanged
            self.head.weight.add_(torch.randn(self.head.weight.shape, generator=torch.Generator().manual_seed(0)) * 1e-2)
        return out

    monkeypatch.setattr(R.ResidentRuntime, "move_endpoints", corrupt_move)
    bad = rt2.placement_equivalence(model2, *pk)
    assert not bad["passed"] and bad["resident"]["relative_l2"] > bad["gradient_bound"]


def test_optimizer_arm_of_the_check_detects_a_different_update(tiny, tmp_path, monkeypatch):
    rt, model, tok, _ = _prepared(tiny, tmp_path, R.ResidentRuntime, prep_kw={"move_endpoints": False})
    real = torch.optim.AdamW
    calls = {"n": 0}

    def skewed(params, lr, **kw):                  # second arm (the 'device' masters) gets a different lr
        calls["n"] += 1
        return real(params, lr=lr * (2.0 if calls["n"] == 2 else 1.0), **kw)

    monkeypatch.setattr(torch.optim, "AdamW", skewed)
    out = rt.placement_equivalence(model, *_packed(tok))
    assert not out["optimizer"]["passed"] and not out["passed"]


def test_runtime_for_profile_matches_placement():
    o, c = P.load_profile("rtx6000_optimized"), P.load_profile("rtx6000_conservative")
    ro = R.runtime_for_profile(o, S.LOCKED, device="cpu")
    rc = R.runtime_for_profile(c, S.LOCKED, device="cpu")
    assert isinstance(ro, R.ResidentRuntime) and ro.vram_stop_fraction == 0.85 and not ro.activation_offload
    assert type(rc) is V7.V7MemoryRuntime and rc.vram_stop_fraction == 0.90 and rc.activation_offload
    bad = dict(c, placement=dict(c["placement"], endpoints="gpu_fp32"))
    with pytest.raises(ValueError, match="validated offload placement"):
        R.runtime_for_profile(bad, S.LOCKED, device="cpu")
    with pytest.raises(ValueError):
        R.ResidentRuntime(S.LOCKED, device="cpu", optimizer="paged_adamw_8bit")


def _train(rt, model, opt, pk, steps):
    return [rt.v5_train_step(model, opt, *pk) for _ in range(steps)]


def test_resident_resume_in_a_fresh_runtime_is_bitwise_equal_to_uninterrupted(tiny, tmp_path):
    """Crash after 2 of 4 steps, restore adapters + device-master AdamW state + RNG (dropout is on) into a NEW
    ResidentRuntime, continue: the losses and final adapters equal an uninterrupted 4-step run exactly."""
    from vincent.quant.training.adapter_store import AdapterCheckpointStore
    rta, ma, tok, _ = _prepared(tiny, tmp_path / "a", R.ResidentRuntime)
    pk = _packed(tok)
    opt = rta.v5_make_optimizer(ma, 1e-3, 0.01)
    torch.manual_seed(11)
    full = _train(rta, ma, opt, pk, 4)
    want = {n: p.detach().clone() for n, p in rta.named_params}

    rtb, mb, _, _ = _prepared(tiny, tmp_path / "b", R.ResidentRuntime)
    optb = rtb.v5_make_optimizer(mb, 1e-3, 0.01)
    torch.manual_seed(11)
    first = _train(rtb, mb, optb, pk, 2)
    store = AdapterCheckpointStore(tmp_path / "ckpt", keep_last=2)
    store.save(mb, step=2, config_hash="h", dataset_sha256="d", optimizer=optb,
               param_keys=rtb.v5_optimizer_param_keys(mb, optb), trainer_state={"step": 2})
    del rtb, mb, optb                                            # the "crash"
    torch.manual_seed(999)                                       # any RNG drift must be undone by the resume

    rtc, mc, _, _ = _prepared(tiny, tmp_path / "c", R.ResidentRuntime)
    optc = rtc.v5_make_optimizer(mc, 1e-3, 0.01)
    ts = store.resume(mc, optc, rtc.v5_optimizer_param_keys(mc, optc), expect_config_hash="h")
    rtc.sync_masters(mc, optc, reset_state=False)
    assert ts["step"] == 2
    second = _train(rtc, mc, optc, pk, 2)
    assert first + second == full
    for n, p in rtc.named_params:
        assert torch.equal(p, want[n]), n


def test_resident_resume_without_optimizer_state_is_detected(tiny, tmp_path):
    """Negative control for the test above: restoring adapters but resetting AdamW moments changes the trajectory."""
    from vincent.quant.training.adapter_store import AdapterCheckpointStore
    rta, ma, tok, _ = _prepared(tiny, tmp_path / "a", R.ResidentRuntime, dropout=0.0)
    pk = _packed(tok)
    opt = rta.v5_make_optimizer(ma, 1e-3, 0.01)
    full = _train(rta, ma, opt, pk, 4)
    rtb, mb, _, _ = _prepared(tiny, tmp_path / "b", R.ResidentRuntime, dropout=0.0)
    optb = rtb.v5_make_optimizer(mb, 1e-3, 0.01)
    _train(rtb, mb, optb, pk, 2)
    store = AdapterCheckpointStore(tmp_path / "ckpt", keep_last=1)
    e = store.save(mb, step=2, config_hash="h", dataset_sha256="d")
    rtb.sync_masters(mb, optb, reset_state=True)                 # moments lost
    store.load_adapter(store.get(e["id"]), mb)
    rtb.sync_masters(mb, optb, reset_state=True)
    assert _train(rtb, mb, optb, pk, 2) != full[2:]


def test_resident_update_refuses_nonfinite_gradients_without_touching_weights(tiny, tmp_path):
    rt, model, tok, _ = _prepared(tiny, tmp_path, R.ResidentRuntime)
    opt = rt.v5_make_optimizer(model, 1e-3, 0.01)
    _train(rt, model, opt, _packed(tok), 1)
    before = {n: p.detach().clone() for n, p in rt.named_params}
    masters = {n: p.detach().clone() for n, p in rt.cpu_params.items()}
    state = {id(p): {k: v.clone() for k, v in s.items() if torch.is_tensor(v)} for p, s in opt.state.items()}
    grads = {n: torch.zeros_like(p) for n, p in rt.named_params}
    first = next(iter(grads))
    for bad in (float("nan"), float("inf")):
        grads[first].view(-1)[0] = bad
        with pytest.raises(RuntimeError):
            rt._update(opt, grads)
        for n, p in rt.named_params:
            assert torch.equal(p, before[n]), n
        for n, p in rt.cpu_params.items():
            assert torch.equal(p, masters[n]), n
        for p, s in opt.state.items():
            for k, v in state[id(p)].items():
                assert torch.equal(s[k], v)

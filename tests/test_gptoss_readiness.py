"""G08-G12: profiles, memory estimates, equivalence, fingerprinted receipts, checkpoint recovery."""
from tests.gptoss_stack import require_gptoss_stack

require_gptoss_stack()

import copy
import json
import time

import pytest
import torch

from vincent.gptoss import adapters as A
from vincent.gptoss import equivalence as EQ
from vincent.gptoss import memory as MEM
from vincent.gptoss import pipeline as PL
from vincent.gptoss import profiles as PR
from vincent.gptoss import receipts as RC
from vincent.gptoss.checkpoint import CheckpointError, CheckpointStore
from vincent.gptoss.spec import GptOssSpec, tiny_config
from vincent.gptoss.trainer import TrainConfig, batch_loss, train

HW = {"class": "rtx_pro_6000_blackwell", "capability": [12, 0], "total_gib": 95.0, "driver_major": "570",
      "torch": "2.8.0", "torch_cuda": "12.8"}
DATASET = {"train_sha256": "a" * 64, "validation_sha256": "b" * 64, "rows": 1000}


# ---------------- profiles and memory ----------------

def test_profiles_load_and_fit_with_canonical_thresholds():
    for name in PR.PROFILES:
        rep = PR.report(name)
        assert rep["fit"]["fits"], name
        assert rep["estimate"]["status"].startswith("ESTIMATE")
    cons, opt = PR.load("gptoss_rtx6000_conservative"), PR.load("gptoss_rtx6000_optimized")
    assert PR.check_optimized_against_conservative(opt, cons) == []
    assert PR.load("gptoss_a10g_feasibility")["precision"]["expert_storage"] == "mxfp4"


@pytest.mark.parametrize("mutate,needle", [
    (lambda p: p["thresholds"].__setitem__("max_relative_l2", 1e-2), "thresholds"),
    (lambda p: p["thresholds"].__setitem__("max_relative_l2", 1e-4), "thresholds"),   # stricter is refused too
    (lambda p: p["model"].__setitem__("revision", "main"), "model must be"),
    (lambda p: p["precision"].__setitem__("expert_storage", "nf4"), "expert_storage"),
    (lambda p: p["limits"].__setitem__("vram_stop_fraction", 0.99), "vram_stop_fraction"),
    (lambda p: p["train"].__setitem__("seq_len", 65536), "exceeds budget"),
])
def test_profile_invariants_refuse_violations(mutate, needle):
    p = PR.load("gptoss_rtx6000_conservative")
    mutate(p)
    with pytest.raises(PR.ProfileError, match=needle):
        PR.validate(p)


def test_a10g_needs_packed_experts():
    p = PR.load("gptoss_a10g_feasibility")
    p["precision"]["expert_storage"] = "bf16"
    with pytest.raises(PR.ProfileError, match="exceeds budget"):
        PR.validate(p)


def test_optimized_may_not_change_numerics():
    cons, opt = PR.load("gptoss_rtx6000_conservative"), PR.load("gptoss_rtx6000_optimized")
    opt["placement"] = dict(opt["placement"], head="cpu")
    assert PR.check_optimized_against_conservative(opt, cons)


def test_memory_estimator_terms_match_exact_tiny_model_bytes():
    from transformers import GptOssForCausalLM
    from vincent.gptoss import mxfp4 as M
    cfg = tiny_config()
    spec = GptOssSpec.from_config(cfg.to_dict())
    torch.manual_seed(0)
    m = GptOssForCausalLM(cfg)
    ac = A.AdapterConfig(scope="combined", rank=4, expert_rank=2)
    est = MEM.estimate(MEM.MemoryPlan("bf16", 16, 1), ac, spec)
    experts = sum(p.numel() for n, p in m.named_parameters() if n.endswith(("gate_up_proj", "down_proj")))
    assert est["terms_gib"]["expert_weights"] * MEM.GiB == experts * 2
    assert est["terms_gib"]["non_expert_weights"] * MEM.GiB == (sum(p.numel() for p in m.parameters()) - experts) * 2
    info = A.apply_adapters(m, ac)
    assert est["trainable_parameters"] == info["trainable"]
    assert est["terms_gib"]["adapter_state_on_gpu"] * MEM.GiB == info["trainable"] * 16
    M.convert_model_experts_to_mxfp4(m)
    est_q = MEM.estimate(MEM.MemoryPlan("mxfp4", 16, 1), ac, spec)
    packed = sum(l.mlp.experts.gate_up_blocks.numel() + l.mlp.experts.gate_up_scales.numel()
                 + l.mlp.experts.down_blocks.numel() + l.mlp.experts.down_scales.numel() for l in m.model.layers)
    assert est_q["terms_gib"]["expert_weights"] * MEM.GiB == packed


# ---------------- equivalence on CPU ----------------

def _tiny_pair(tmp_path):
    from transformers import GptOssForCausalLM
    torch.manual_seed(0)
    base = GptOssForCausalLM(tiny_config()).eval()
    d = PL.save_official_layout(base, tmp_path / "ckpt")
    ref = PL.load_model(d, "bf16", dtype=torch.float32)
    cand = PL.load_model(d, "mxfp4", dtype=torch.float32)
    ac = A.AdapterConfig(scope="combined", rank=4, expert_rank=2)
    for m in (ref, cand):
        A.apply_adapters(m, ac)
        with torch.no_grad():
            g = torch.Generator().manual_seed(3)
            for n, p in m.named_parameters():
                if p.requires_grad:
                    p.copy_(torch.randn(p.shape, generator=g) * 0.02)
    return ref, cand


def _loss(model, batch):
    return batch_loss(model, batch)["loss"]


def _batch(seed=0, T=24):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(3, 300, (2, T), generator=g)
    lab = ids.clone(); lab[:, :T // 2] = -100
    return {"input_ids": ids, "labels": lab}


def test_packed_mxfp4_experts_are_gradient_equivalent_to_dequantized(tmp_path):
    ref, cand = _tiny_pair(tmp_path)
    res = EQ.measure(EQ.model_run(ref, _loss), EQ.model_run(cand, _loss), _batch(), label="mxfp4_vs_bf16")
    assert res["passed"], res["problems"]
    assert res["control_rel_l2"] == 0.0 and res["bound_source"] == "absolute"
    assert res["rel_l2"] < 1e-5
    rc = EQ.recompute(res)
    assert rc["rel_l2"] == pytest.approx(res["rel_l2"], abs=1e-15) and rc["passes"]


def test_real_numeric_change_fails_equivalence(tmp_path):
    ref, cand = _tiny_pair(tmp_path)
    for l in cand.model.layers:                     # a genuine numerics change: BF16 expert compute
        l.mlp.experts.compute_dtype = torch.bfloat16
    res = EQ.measure(EQ.model_run(ref, _loss), EQ.model_run(cand, _loss), _batch())
    assert not res["passed"] and res["rel_l2"] > 1e-3


def test_widened_bound_requires_noise_floor():
    calls = {"n": 0}
    def noisy(batch):
        calls["n"] += 1
        return 1.0, {"w": torch.tensor([1.0, 1.0 + 1e-3 * (calls["n"] % 2)])}
    res = EQ.measure(noisy, noisy, {"input_ids": torch.zeros(1, 2, dtype=torch.long)})
    assert res["bound_source"] == "control_multiplier"
    assert not res["passed"] and any("noise-floor" in p for p in res["problems"])
    ok = EQ.measure(noisy, noisy, {"input_ids": torch.zeros(1, 2, dtype=torch.long)}, noise_floor_run=lambda: 1.0)
    assert ok["noise_floor"] == 1.0


# ---------------- receipts ----------------

def _training_config(profile="gptoss_rtx6000_optimized"):
    return PR.training_config(PR.load(profile), DATASET)


def _inputs(cfg, real_sha=DATASET["train_sha256"]):
    seq = cfg["train"]["seq_len"]
    return {"synthetic_stress": {"source": "synthetic", "seq_len": seq, "rows": 1, "max_doc_len": seq,
                                 "crosses_sliding_window": True},
            "real_samples": {"source": "dataset", "seq_len": seq, "rows": 4, "max_doc_len": 900, "dataset_sha256": real_sha,
                             "crosses_sliding_window": True}}


def _evidence(tmp_path):
    ref, cand = _tiny_pair(tmp_path)
    return {"synthetic_stress": EQ.measure(EQ.model_run(ref, _loss), EQ.model_run(cand, _loss), _batch(1)),
            "real_samples": EQ.measure(EQ.model_run(ref, _loss), EQ.model_run(cand, _loss), _batch(2))}


@pytest.fixture(scope="module")
def evidence(tmp_path_factory):
    return _evidence(tmp_path_factory.mktemp("ev"))


def _bind(cfg=None, **kw):
    cfg = cfg or _training_config()
    return RC.binding(cfg, HW, _inputs(cfg), commit="c" * 40, deps={"python": "3.13", "torch": "2.8.0",
                      "torch_cuda": "12.8", "transformers": "5.26.0"}, **kw)


KEY = b"host-secret-for-tests"


def test_valid_receipt_verifies_and_signature_checked(evidence):
    b = _bind()
    r = RC.make("equivalence", b, evidence, key=KEY)
    assert r["passed"]
    assert RC.verify(r, b, key=KEY, require_signature=True) == []
    assert any("signature invalid" in p for p in RC.verify(r, b, key=b"other", require_signature=True))
    unsigned = RC.make("equivalence", b, evidence)
    assert any("signature required" in p for p in RC.verify(unsigned, b, key=KEY, require_signature=True))


def _mut(path, value):
    def f(cfg):
        cur = cfg
        for k in path[:-1]:
            cur = cur[k]
        cur[path[-1]] = value
    return f


@pytest.mark.parametrize("label,change,expect", [
    # the Qwen failure mode: readiness measured one placement, training used another
    ("head placement moved", lambda c: _mut(["placement", "head"], "cpu")(c), "config.placement.head"),
    ("optimizer placement", lambda c: _mut(["placement", "optimizer"], "cpu_fp32_adamw")(c), "config.placement.optimizer"),
    ("activation offload", lambda c: _mut(["placement", "activation_offload"], True)(c), "config.placement.activation_offload"),
    ("expert storage", lambda c: _mut(["precision", "expert_storage"], "mxfp4")(c), "config.precision.expert_storage"),
    ("compute dtype", lambda c: _mut(["precision", "compute_dtype"], "float16")(c), "config.precision.compute_dtype"),
    ("adapter scope", lambda c: _mut(["adapters", "scope"], "attention")(c), "config.adapters.scope"),
    ("learning rate", lambda c: _mut(["train", "lr"], 3e-4)(c), "config.train.lr"),
    ("sequence length", lambda c: _mut(["train", "seq_len"], 8192)(c), "config.train.seq_len"),
    ("dataset", lambda c: _mut(["dataset", "train_sha256"], "d" * 64)(c), "config.dataset.train_sha256"),
])
def test_receipt_rejected_for_any_configuration_mismatch(evidence, label, change, expect):
    measured_cfg = _training_config()
    r = RC.make("equivalence", _bind(measured_cfg), evidence)
    train_cfg = copy.deepcopy(measured_cfg)
    change(train_cfg)
    probs = RC.verify(r, _bind(train_cfg))
    assert any(expect in p for p in probs), (label, probs)


@pytest.mark.parametrize("field,value,expect", [
    ("commit", "e" * 40, "code.commit"),
    ("deps", {"python": "3.13", "torch": "2.9.0", "torch_cuda": "12.8", "transformers": "5.26.0"}, "deps.torch"),
])
def test_receipt_rejected_for_code_or_dependency_change(evidence, field, value, expect):
    r = RC.make("equivalence", _bind(), evidence)
    cfg = _training_config()
    kw = {"commit": "c" * 40, "deps": {"python": "3.13", "torch": "2.8.0", "torch_cuda": "12.8", "transformers": "5.26.0"}}
    kw[field] = value
    exp = RC.binding(cfg, HW, _inputs(cfg), **kw)
    assert any(expect in p for p in RC.verify(r, exp))


def test_receipt_rejected_for_source_file_and_hardware_change(evidence):
    r = RC.make("equivalence", _bind(), evidence)
    srcs = RC.source_digests()
    srcs["vincent/gptoss/mxfp4.py"] = "0" * 64
    assert any("code.sources" in p for p in RC.verify(r, _bind(sources=srcs)))
    cfg = _training_config()
    other_hw = dict(HW, total_gib=48.0)
    exp = RC.binding(cfg, other_hw, _inputs(cfg), commit="c" * 40, deps=_bind()["deps"])
    assert any("hardware.total_gib" in p for p in RC.verify(r, exp))


def test_expired_future_simulated_and_failed_receipts(evidence):
    b = _bind()
    old = RC.make("equivalence", b, evidence, now=time.time() - 20 * 86400)
    assert any("expired" in p for p in RC.verify(old, b))
    fut = RC.make("equivalence", b, evidence, now=time.time() + 86400)
    assert any("future" in p for p in RC.verify(fut, b))
    sim = RC.make("equivalence", b, evidence, simulation=True)
    assert any("simulation" in p for p in RC.verify(sim, b))
    bad_ev = copy.deepcopy(evidence)
    bad_ev["real_samples"]["candidate"]["per_tensor"][next(iter(bad_ev["real_samples"]["candidate"]["per_tensor"]))]["diff_sq"] = 1e9
    failed = RC.make("equivalence", b, bad_ev)
    assert any("did not pass" in p or "inconsistent" in p for p in RC.verify(failed, b))


def test_incomplete_receipts_rejected(evidence):
    b = _bind()
    only_synth = {"synthetic_stress": evidence["synthetic_stress"]}
    r = RC.make("equivalence", b, only_synth)
    probs = RC.verify(r, b)
    assert any("evidence.real_samples missing" in p for p in probs) and not r["passed"]
    cfg = _training_config()
    no_commit = RC.binding(cfg, HW, _inputs(cfg), commit="", deps=_bind()["deps"])
    r2 = RC.make("equivalence", no_commit, evidence)
    assert any("code.commit missing" in p for p in RC.verify(r2, no_commit))


def test_fabricated_receipts_rejected(evidence):
    b = _bind()
    r = RC.make("equivalence", b, evidence)
    # 1. edit a number without recomputing the digest
    t = copy.deepcopy(r); t["evidence"]["real_samples"]["rel_l2"] = 1.234e-9
    assert any("digest mismatch" in p for p in RC.verify(t, b))
    # 2. edit and re-seal the digest: internal recomputation still catches it
    def reseal(x):
        x = copy.deepcopy(x)
        body = {k: v for k, v in x.items() if k not in ("digest", "signature")}
        x["digest"] = __import__("hashlib").sha256(RC.canonical(body)).hexdigest()
        return x
    t = copy.deepcopy(r)
    t["evidence"]["real_samples"]["rel_l2"] = 0.0
    t["evidence"]["real_samples"]["candidate"]["per_tensor"][next(iter(t["evidence"]["real_samples"]["candidate"]["per_tensor"]))]["diff_sq"] = 1.0
    assert any("recomputed" in p for p in RC.verify(reseal(t), b))
    # 3. a hand-written failing measurement relabelled as passing
    t = copy.deepcopy(r)
    for k, v in t["evidence"]["synthetic_stress"]["candidate"]["per_tensor"].items():
        v["diff_sq"] = v["ref_sq"]
    t["evidence"]["synthetic_stress"]["rel_l2"] = EQ.recompute(t["evidence"]["synthetic_stress"])["rel_l2"]
    assert any("inconsistent" in p or "did not pass" in p for p in RC.verify(reseal(t), b))
    # 4. thresholds weakened inside the evidence
    t = copy.deepcopy(r)
    t["evidence"]["synthetic_stress"]["thresholds"] = dict(PR.CANONICAL_THRESHOLDS, max_relative_l2=1e-1)
    assert any("thresholds differ" in p for p in RC.verify(reseal(t), b))
    # 5. widened bound claimed without a noise floor
    t = copy.deepcopy(r)
    t["evidence"]["synthetic_stress"]["control_rel_l2"] = 5e-3
    t["evidence"]["synthetic_stress"]["bound"] = 2e-2
    t["evidence"]["synthetic_stress"]["bound_source"] = "control_multiplier"
    assert any("noise floor" in p for p in RC.verify(reseal(t), b))
    # 6. signed by an attacker without the host key
    assert any("signature" in p for p in RC.verify(reseal(t), b, key=KEY, require_signature=True))


def test_inputs_must_cover_training_and_come_from_dataset(evidence):
    cfg = _training_config()
    inp = _inputs(cfg)
    inp["synthetic_stress"]["seq_len"] = 1024
    b = RC.binding(cfg, HW, inp, commit="c" * 40, deps=_bind()["deps"])
    assert any("synthetic stress seq_len" in p for p in RC.verify(RC.make("equivalence", b, evidence), b))
    inp2 = _inputs(cfg, real_sha="f" * 64)
    b2 = RC.binding(cfg, HW, inp2, commit="c" * 40, deps=_bind()["deps"])
    assert any("not drawn from the bound training dataset" in p for p in RC.verify(RC.make("equivalence", b2, evidence), b2))


def test_receipt_store_finds_valid_and_explains_rejections(tmp_path, evidence):
    st = RC.ReceiptStore(tmp_path / "r")
    b = _bind()
    st.add(RC.make("equivalence", b, evidence, now=time.time() - 30 * 86400))
    good = RC.make("equivalence", b, evidence)
    st.add(good)
    (tmp_path / "r" / "junk.json").write_text("{not json")
    out = st.find(b)
    assert out["receipt"]["digest"] == good["digest"]
    assert any("expired" in " ".join(v) for v in out["rejected"].values())
    assert "junk.json" in out["rejected"]


# ---------------- checkpoint recovery ----------------

def _setup(seed=0):
    from transformers import GptOssForCausalLM
    torch.manual_seed(seed)
    m = GptOssForCausalLM(tiny_config())
    A.apply_adapters(m, A.AdapterConfig(scope="combined", rank=4, expert_rank=2))
    return m


def _data(step):
    return _batch(1000 + step)


def test_interrupted_resume_is_bitwise_identical(tmp_path):
    cfg = TrainConfig(steps=12, lr=3e-3, warmup=2, eval_every=4, patience=10)
    val = [_batch(77)]
    m1 = _setup()
    r1 = train(m1, _data, cfg, val_batches=val)
    full = A.adapter_state_dict(m1)
    # interrupted run: 6 steps, checkpoint, fresh process-equivalent objects, resume
    run_cfg = {"train": cfg.to_json(), "adapters": "combined"}
    st = CheckpointStore(tmp_path / "ck", run_cfg)
    m2 = _setup()
    holder = {}
    out = train(m2, _data, cfg, val_batches=val, stop_after=6,
                on_checkpoint=lambda s, ctx: holder.update(ctx, step=s))
    st.save(out["last_step"], m2, out["optimizer"], out["trainer_state"])
    m3 = _setup()                              # same frozen base (the pinned checkpoint) ...
    with torch.no_grad():                      # ... but scrambled adapters: they must come from the checkpoint
        for p in m3.parameters():
            if p.requires_grad:
                p.normal_()
    torch.manual_seed(999)                     # and a disturbed RNG, which the checkpoint must restore
    opt3 = torch.optim.AdamW([p for p in m3.parameters() if p.requires_grad], lr=cfg.lr)
    res = st.restore(m3, opt3)
    assert res["next_step"] == 6
    r3 = train(m3, _data, cfg, val_batches=val, start_step=res["next_step"], optimizer=opt3,
               trainer_state=res["trainer_state"])
    for k, v in full.items():
        assert torch.equal(v, A.adapter_state_dict(m3)[k]), k
    assert r3["best_step"] == r1["best_step"] and r3["best_val"] == r1["best_val"]


def test_corrupt_partial_and_foreign_checkpoints(tmp_path):
    m = _setup()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad])
    st = CheckpointStore(tmp_path / "ck", {"run": 1})
    st.save(1, m, opt, {"bad_evals": 0})
    st.save(2, m, opt, {"bad_evals": 0})
    (tmp_path / "ck" / "step_0000002" / "adapters.pt").write_bytes(b"garbage")
    (tmp_path / "ck" / "step_0000003").mkdir()                        # partial: no manifest
    ck = st.latest()
    assert ck["manifest"]["step"] == 1 and len(ck["skipped"]) == 2
    other = CheckpointStore(tmp_path / "ck", {"run": 2})
    with pytest.raises(CheckpointError, match="different run configuration"):
        other.latest()


def test_early_stopping_restores_best_validation_state():
    m = _setup()
    val = [_batch(5)]
    out = train(m, _data, TrainConfig(steps=60, lr=5e-2, warmup=1, eval_every=3, patience=2), val_batches=val)
    from vincent.gptoss.trainer import evaluate
    assert evaluate(m, val) == pytest.approx(out["best_val"], abs=1e-6)
    assert out["stopped_early"] or out["best_step"] is not None

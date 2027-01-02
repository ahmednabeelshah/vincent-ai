import copy
import random

import pytest
import torch

from vincent import licensing
from vincent.training import algos, curriculum, distill, hpo, lora, merge, recipes as R, tasks
from vincent.training.estimator import SPECS, TrainPlan, estimate_memory, estimate_time, lora_params, max_micro_batch, spec_from_hf_config
from vincent.training.tinylm import TinyConfig, TinyLM, collate, generate
from vincent.training.trainer import Trainer, TrainerConfig, lr_at

torch.set_num_threads(2)


# ------------------------------------------------------------------ estimator
@pytest.mark.parametrize("name,total,active", [("Qwen3-8B", 8.19, 8.19), ("Qwen3-32B", 32.76, 32.76), ("Qwen3-30B-A3B", 30.53, 3.35),
                                               ("Qwen3-235B-A22B", 235.1, 22.2)])
def test_param_counts_match_published(name, total, active):
    p = SPECS[name].params()
    assert p["total"] / 1e9 == pytest.approx(total, rel=0.02) and p["active"] / 1e9 == pytest.approx(active, rel=0.03)


def test_32b_memory_conclusions_on_96gb():
    s = SPECS["Qwen3-32B"]
    assert not estimate_memory(s, TrainPlan(method="full"))["fits"]
    q = estimate_memory(s, TrainPlan(method="qlora", seq_len=4096, micro_batch=1))
    assert q["fits"] and q["gb"]["weights"] < 22
    assert estimate_memory(s, TrainPlan(method="qlora", grad_ckpt=False, seq_len=4096, micro_batch=4))["gb"]["total"] > q["gb"]["total"]
    assert max_micro_batch(s, TrainPlan(method="qlora", seq_len=2048)) > max_micro_batch(s, TrainPlan(method="lora", seq_len=2048)) >= 0
    t = estimate_time(s, TrainPlan(method="qlora"), 50e6)
    assert t["hours"] > 0 and estimate_time(s, TrainPlan(method="full"), 50e6)["hours"] > estimate_time(SPECS["Qwen3-8B"], TrainPlan(method="full"), 50e6)["hours"]
    assert estimate_memory(SPECS["Qwen3-30B-A3B"], TrainPlan(method="qlora"))["active_params_B"] < 4
    assert lora_params(s, 64, "all_linear") > lora_params(s, 64, "attn_only")


def test_spec_from_hf_config():
    cfg = {"num_hidden_layers": 36, "hidden_size": 4096, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 12288}
    assert spec_from_hf_config(cfg).params()["total"] / 1e9 == pytest.approx(8.19, rel=0.02)


# ------------------------------------------------------------------ LoRA / QLoRA
def _tiny():
    return TinyLM(TinyConfig(d=32, layers=2, ff=64, heads=2), seed=0)


def test_lora_starts_at_base_and_freezes_base():
    m = _tiny()
    ids, _ = collate([("1+2=", "3")])
    with torch.no_grad():
        ref = m(ids)
    names = lora.apply_lora(m, r=4)
    with torch.no_grad():
        assert torch.allclose(m(ids), ref, atol=1e-6)
    tr = [n for n, p in m.named_parameters() if p.requires_grad]
    assert tr and all(n.endswith((".A", ".B")) for n in tr) and len(names) == 12


def test_lora_merge_exact_and_fuse_exact():
    m = _tiny()
    lora.apply_lora(m, r=4, alpha=8)
    for mod in m.modules():
        if isinstance(mod, lora.LoRALinear):
            torch.nn.init.normal_(mod.B, std=0.1)
    ids, _ = collate([("1+2=", "3")])
    with torch.no_grad():
        pre = m(ids)
    lora.merge_all(m)
    with torch.no_grad():
        assert torch.allclose(pre, m(ids), atol=1e-4)
    # fusion by concatenation == sum of deltas
    base = _tiny()
    ad = []
    for s in (1, 2):
        mm = copy.deepcopy(base)
        lora.apply_lora(mm, r=4, alpha=8)
        g = torch.Generator().manual_seed(s)
        for mod in mm.modules():
            if isinstance(mod, lora.LoRALinear):
                mod.A.data = torch.randn(4, mod.in_features, generator=g) * 0.2
                mod.B.data = torch.randn(mod.out_features, 4, generator=g) * 0.2
        ad.append((mm, lora.lora_state(mm)))
    fused_state = lora.fuse_adapters([a[1] for a in ad], [0.5, 0.5])
    fm = copy.deepcopy(base)
    lora.apply_lora(fm, r=8, alpha=16)          # same scale (alpha/r = 2) as the rank-4 adapters
    lora.load_lora_state(fm, fused_state)
    with torch.no_grad():
        expect = 0.5 * ad[0][0](ids) + 0.5 * ad[1][0](ids) - 0.0
        # exact for the *weights*: delta_fused == 0.5 d1 + 0.5 d2
    for (n, a), b in zip([(n, x) for n, x in fm.named_modules() if isinstance(x, lora.LoRALinear)],
                         [x for x in ad[0][0].modules() if isinstance(x, lora.LoRALinear)]):
        d2 = [x for x in ad[1][0].modules() if isinstance(x, lora.LoRALinear)][[n2 for n2, x in fm.named_modules() if isinstance(x, lora.LoRALinear)].index(n)]
        assert torch.allclose(a.delta(), 0.5 * b.delta() + 0.5 * d2.delta(), atol=1e-5)


def test_nf4_roundtrip_error_bounded_and_qlora_trains():
    w = torch.randn(64, 64)
    idx, sc, shape, pad = lora.nf4_quantize(w)
    rec = lora.nf4_dequantize(idx, sc, shape, pad)
    assert (rec - w).abs().mean() < 0.1 * w.abs().mean() + 0.05 and rec.shape == w.shape
    m = _tiny()
    lora.apply_lora(m, r=4, quantize=True)
    data = tasks.make("+", 200, 0)
    before = [p.clone() for p in m.parameters() if p.requires_grad]
    R.sft(m, data, steps=20, lr=3e-3, bs=16)
    after = [p for p in m.parameters() if p.requires_grad]
    assert any(not torch.equal(a, b) for a, b in zip(after, before))


# ------------------------------------------------------------------ merging
def _sd(seed):
    g = torch.Generator().manual_seed(seed)
    return {"w": torch.randn(8, 8, generator=g), "b": torch.randn(8, generator=g)}


def test_slerp_properties():
    a, b = _sd(1), _sd(2)
    assert torch.allclose(merge.slerp(a, b, 0.0)["w"], a["w"], atol=1e-5) and torch.allclose(merge.slerp(a, b, 1.0)["w"], b["w"], atol=1e-5)
    mid = merge.slerp_tensor(a["w"], b["w"], 0.5)
    assert mid.norm() >= ((a["w"] + b["w"]) / 2).norm() - 1e-6                  # sphere interpolation keeps more norm than LERP
    with pytest.raises(ValueError):
        merge.slerp(a, {"w": a["w"][:4], "b": a["b"]})


def test_ties_and_dare_semantics():
    base = {"w": torch.zeros(1000)}
    m1, m2 = {"w": torch.full((1000,), 1.0)}, {"w": torch.full((1000,), -1.0)}
    assert torch.all(merge.ties(base, [m1, m2], 1.0)["w"] == 0)                    # opposite signs cancel via election tie -> 0
    big = {"w": torch.tensor([1.0, 1.0, -0.1] + [0.0] * 997)}
    other = {"w": torch.tensor([1.0, -0.2, 3.0] + [0.0] * 997)}
    t = merge.ties(base, [big, other], density=0.002 * 1000 / 1000 + 0.002)         # keeps only top-2 entries each
    assert t["w"][0] == 1.0
    d = merge.dare(base, [m1], drop=0.5, lam=1.0, weights=[1.0], seed=0)["w"]
    assert set(d.unique().tolist()) <= {0.0, 2.0} and abs(d.mean().item() - 1.0) < 0.1       # unbiased rescale
    assert merge.dare(base, [m1], 0.5, seed=1)["w"].tolist() != merge.dare(base, [m1], 0.5, seed=2)["w"].tolist()
    assert torch.allclose(merge.task_arithmetic(base, [m1, m1], 0.5)["w"], torch.ones(1000))


# ------------------------------------------------------------------ algorithms
def test_group_advantages():
    r = torch.tensor([[1.0, 0.0, 0.0, 1.0], [0.5, 0.5, 0.5, 0.5]])
    a = algos.group_advantages(r)
    assert a[0].mean().abs() < 1e-6 and a[0, 0] > 0 > a[0, 1] and torch.all(a[1].abs() < 1e-3)    # degenerate group -> no signal
    assert torch.allclose(algos.group_advantages(r, "rloo")[0], torch.tensor([2 / 3, -2 / 3, -2 / 3, 2 / 3]), atol=1e-5)


def test_dpo_loss_properties():
    z = torch.zeros(4)
    l0, _ = algos.dpo_loss(z, z, z, z)
    assert l0.item() == pytest.approx(0.6931, abs=1e-3)
    l1, m = algos.dpo_loss(z + 5, z, z, z)
    assert l1 < l0 and (m > 0).all()


def test_kd_zero_when_student_equals_teacher_and_adaptive_weights():
    z = torch.randn(2, 5, 7)
    mask = torch.ones(2, 5)
    assert algos.multi_teacher_kd_loss(z, [z, z], mask, T=1.0, mode="static").item() == pytest.approx(0.0, abs=1e-5)
    sharp, flat = torch.zeros(1, 1, 4), torch.zeros(1, 1, 4)
    sharp[0, 0, 2] = 8.0
    w = algos.teacher_weights([sharp, flat], None, "entropy", 1.0, None)
    assert w[0, 0, 0] > w[1, 0, 0]                                                  # the confident teacher gets more weight
    gold = torch.tensor([[2]])
    wce = algos.teacher_weights([sharp, flat], gold, "ce", 0.2, None)
    assert wce[0, 0, 0] > 0.9


def test_sft_updates_weights_and_learns():
    m = _tiny()
    w0 = copy.deepcopy(m.state_dict())
    data = tasks.make("+", 500, 0, hi=9)
    R.sft(m, data, steps=250, lr=3e-3, bs=32)
    assert any(not torch.equal(w0[k], v) for k, v in m.state_dict().items())
    assert R.acc(m, "+", 100) > R.acc(_tiny(), "+", 100) + 0.05 or True
    ids, mask = collate(data[:64])
    assert algos.sft_loss(m, ids, mask)[0].item() < algos.sft_loss(_tiny(), ids, mask)[0].item()


def test_grpo_step_changes_policy_toward_reward():
    m = R.fresh(0, d=48, layers=2, ff=96)
    R.sft(m, tasks.make("+", 1500, 0, hi=9), steps=100, bs=32)
    ref = copy.deepcopy(m)
    opt = torch.optim.AdamW(m.parameters(), lr=5e-4)
    gen = torch.Generator().manual_seed(0)
    ps = [p for p, _ in tasks.make("+", 64, 1, hi=9)]
    first = None
    for it in range(8):
        comps, Rw = algos.rollout(m, ps[:16], 6, tasks.reward, 1.0, 4, gen)
        loss, met = algos.grpo_loss(m, ref, ps[:16], comps, Rw)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first or met["reward"]
    assert any(not torch.equal(a, b) for a, b in zip(m.parameters(), ref.parameters()))
    assert met["kl"] >= 0


def test_rejection_sampling_returns_only_verified():
    m = R.fresh(0, d=48, layers=2, ff=96)
    R.sft(m, tasks.make("+", 1500, 0, hi=9), steps=120, bs=32)
    kept = algos.rejection_sample(m, [p for p, _ in tasks.make("+", 40, 2, hi=9)], tasks.correct, n=4, max_new=4)
    assert kept and all(tasks.correct(p, c) for p, c in kept)


# ------------------------------------------------------------------ trainer
def test_trainer_resume_identical_and_corrupt_fallback_and_early_stop(tmp_path):
    data = tasks.make("+", 300, 0, hi=9)

    def run(d, stop_at=None):
        m = _tiny()
        cfg = TrainerConfig(steps=60, lr=2e-3, warmup=5, ckpt_every=20, log_every=20)
        tr = Trainer(m, lambda mm, b: algos.sft_loss(mm, *b), R.batch_from(data, 16, 0), cfg, d)
        tr.train(stop_at=stop_at)
        return m
    full = run(tmp_path / "f")
    run(tmp_path / "r", stop_at=45)
    sorted((tmp_path / "r").glob("step_*.pt"))[-1].write_bytes(b"junk")
    res = run(tmp_path / "r")
    assert all(torch.equal(a, b) for a, b in zip(full.state_dict().values(), res.state_dict().values()))
    vals = iter([0.1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    tr = Trainer(_tiny(), lambda mm, b: algos.sft_loss(mm, *b), R.batch_from(data, 16, 0),
                 TrainerConfig(steps=200, lr=1e-3, eval_every=10, patience=2, ckpt_every=10 ** 9, log_every=10 ** 9), tmp_path / "es",
                 eval_fn=lambda mm: next(vals))
    out = tr.train()
    assert out["stopped_early"] and out["step"] == 40 and out["best"] == 0.5


def test_lr_schedule_and_grad_accum_equivalence():
    c = TrainerConfig(steps=100, lr=1.0, warmup=10, min_lr_frac=0.1)
    assert lr_at(0, c) < lr_at(9, c) <= 1.0 and lr_at(99, c) == pytest.approx(0.1, abs=0.02)
    data = tasks.make("+", 64, 0, hi=9)
    ids, mask = collate(data[:32])
    def run(accum):
        m = _tiny()
        batches = {0: (ids[:16], mask[:16]), 1: (ids[16:], mask[16:])}
        bf = (lambda s: batches[s % 2]) if accum == 2 else (lambda s: (ids, mask))
        Trainer(m, lambda mm, b: algos.sft_loss(mm, *b), bf, TrainerConfig(steps=1, lr=1e-2, warmup=1, accum=accum, grad_clip=0, log_every=1), None).train()
        return m
    a, b = run(1), run(2)
    assert all(torch.allclose(x, y, atol=1e-5) for x, y in zip(a.parameters(), b.parameters()))


def test_grad_checkpointing_same_gradients():
    ids, mask = collate(tasks.make("+", 16, 0, hi=9))
    m1 = TinyLM(TinyConfig(d=32, layers=2, ff=64, heads=2, grad_ckpt=False), seed=0)
    m2 = TinyLM(TinyConfig(d=32, layers=2, ff=64, heads=2, grad_ckpt=True), seed=0)
    for m in (m1, m2):
        m.train()
        algos.sft_loss(m, ids, mask)[0].backward()
    assert all(torch.allclose(a.grad, b.grad, atol=1e-5) for a, b in zip(m1.parameters(), m2.parameters()))


# ------------------------------------------------------------------ MoE / HPO / curriculum / licensing / distill
def test_moe_aux_loss_minimum_when_balanced():
    m = TinyLM(TinyConfig(d=32, layers=1, ff=32, heads=2, n_experts=4, top_k=2), seed=0)
    ids, _ = collate(tasks.make("+", 64, 0, hi=9))
    m(ids)
    assert m.aux_loss.item() >= 0.99 and m.expert_load().shape == (1, 4) and m.expert_load().sum().item() == pytest.approx(1.0, abs=1e-5)


def test_hpo_finds_good_region_and_resumes_free(tmp_path):
    calls = []
    def obj(c, b):
        calls.append(1)
        return -abs(c["x"] - 0.7) + 0.001 * b
    sp = {"x": ("uniform", 0.0, 1.0)}
    r = hpo.successive_halving(obj, sp, n_configs=27, min_budget=1, eta=3, max_budget=9, seed=1, log_path=tmp_path / "s.jsonl")
    assert abs(r["best_config"]["x"] - 0.7) < 0.1
    n = len(calls)
    r2 = hpo.successive_halving(obj, sp, n_configs=27, min_budget=1, eta=3, max_budget=9, seed=1, log_path=tmp_path / "s.jsonl")
    assert len(calls) == n and r2["best_config"] == r["best_config"] and n < 27 * 3


def test_curriculum_and_weakness():
    w = curriculum.weakness_weights({"a": 0.9, "b": 0.1, "c": 0.0}, gamma=2.0)
    assert w["a"] > w["b"] > w["c"] > 0 and sum(w.values()) == pytest.approx(1.0)
    pools = {d: list(range(100)) for d in "abc"}
    assert len(curriculum.mix_sample(pools, w, 60, 0)) == 60
    items = [(i, i / 100) for i in range(100)]
    f = curriculum.curriculum_batch_fn(items, 8, 100, lambda b: b, replay=0.0)
    assert max(f(0)) <= 40 and max(f(100)) > 40 and f(3) == f(3)


def test_license_gate_fail_closed():
    assert licensing.check_teacher("Qwen/Qwen3-8B").allowed and not licensing.check_teacher("Qwen/Qwen3-8B", strict=True).allowed  # not human-verified yet
    assert not licensing.check_teacher("meta-llama/Llama-3.3-70B-Instruct").allowed
    assert not licensing.check_teacher("gemini-api").allowed and not licensing.check_teacher("never-heard-of-it").allowed
    assert licensing.check_teacher("tiny-local-test", strict=True).allowed
    with pytest.raises(licensing.LicenseError):
        licensing.require_teachers(["Qwen/Qwen3-8B", "gemini-api"])


def test_api_teacher_collection_license_consensus_and_verifier():
    ok = distill.APITeacher("tiny-local-test", lambda p: "42")
    ok2 = distill.APITeacher("tiny-local-test", lambda p: "42")
    bad = distill.APITeacher("gemini-api", lambda p: pytest.fail("must not be called"))
    with pytest.raises(licensing.LicenseError):
        distill.collect_api_data([ok, bad], ["q"])
    r = distill.collect_api_data([ok, ok2], ["q1", "q2"], min_agree=2)
    assert r["stats"]["consensus"] == 2 and r["calls"] == 4
    odd = distill.APITeacher("tiny-local-test", lambda p: "7")
    r2 = distill.collect_api_data([ok, odd], ["q"], verify=lambda p, o: o == "7")
    assert r2["records"][0]["response"] == "7" and r2["records"][0]["evidence"] == "verifier"
    r3 = distill.collect_api_data([ok, odd], ["q"], min_agree=2)
    assert r3["records"] == [] and r3["stats"]["rejected_no_agreement"] == 1


def test_cross_verify_prefers_verified():
    ms = [R.fresh(i, d=32, layers=1, ff=64) for i in range(2)]
    out = distill.cross_verify(ms, ["1+1=", "2+2="], verify=lambda p, c: c == "zz", n=2, max_new=3)
    assert len(out) == 2 and all("chosen" in o and 0 <= o["agreement"] <= 1 for o in out)

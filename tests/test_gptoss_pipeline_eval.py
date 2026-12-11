"""G13/G14 and pipeline: loaders, prerequisites, export/merge, common evaluation and promotion."""
from tests.gptoss_stack import require_gptoss_stack

require_gptoss_stack()

import json
import shutil

import pytest
import torch

from vincent.gptoss import adapters as A
from vincent.gptoss import evaluation as EV
from vincent.gptoss import notebook_runtime as NR
from vincent.gptoss import harmony as HM
from vincent.gptoss import pipeline as PL
from vincent.gptoss.spec import SPEC_DIR, tiny_config

DATA = "data/gptoss/quant_v1"


@pytest.fixture(scope="module")
def tiny_ckpt(tmp_path_factory):
    from transformers import GptOssForCausalLM
    torch.manual_seed(0)
    m = GptOssForCausalLM(tiny_config()).eval()
    return PL.save_official_layout(m, tmp_path_factory.mktemp("ck"))


def test_packed_and_dequantized_loaders_agree(tiny_ckpt):
    a = PL.load_model(tiny_ckpt, "bf16", dtype=torch.float32)
    b = PL.load_model(tiny_ckpt, "mxfp4", dtype=torch.float32)
    ids = torch.randint(3, 300, (2, 16), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        assert torch.allclose(a(input_ids=ids).logits, b(input_ids=ids).logits, rtol=0, atol=1e-5)
    from vincent.gptoss.mxfp4 import MXFP4Experts
    assert all(isinstance(l.mlp.experts, MXFP4Experts) for l in b.model.layers)
    assert not any(p.dtype == torch.bfloat16 and p.numel() > 10_000 for n, p in b.named_parameters() if "experts" in n)
    with pytest.raises(ValueError):
        PL.load_model(tiny_ckpt, "nf4")


def test_model_dir_prerequisites(tmp_path):
    assert "does not exist" in PL.check_model_dir(tmp_path / "nope")[0]
    d = tmp_path / "m"
    shutil.copytree(SPEC_DIR, d)
    blockers = PL.check_model_dir(d)
    assert any("tokenizer.json missing" in b for b in blockers)
    assert any("weight shards missing" in b for b in blockers)
    assert not any("differs from the pinned" in b for b in blockers)
    cfg = json.loads((d / "config.json").read_text()); cfg["num_hidden_layers"] = 23
    (d / "config.json").write_text(json.dumps(cfg))
    assert any("config.json differs" in b for b in PL.check_model_dir(d))


def test_dataset_checks(tmp_path):
    assert PL.check_dataset(f"{DATA}/manifest.json") == []
    d = tmp_path / "ds"
    shutil.copytree(DATA, d)
    with open(d / "train.jsonl", "a") as f:
        f.write("{}\n")
    assert any("sha256 mismatch" in b for b in PL.check_dataset(d / "manifest.json"))
    man = json.loads((d / "manifest.json").read_text())
    man["contamination"]["frozen"][next(iter(man["contamination"]["frozen"]))]["passed"] = False
    (d / "manifest.json").write_text(json.dumps(man))
    assert any("contamination" in b for b in PL.check_dataset(d / "manifest.json"))
    b = PL.dataset_binding(f"{DATA}/manifest.json")
    assert len(b["train_sha256"]) == 64 and b["rows"]["train"] == 6000


class ByteTok:
    """Bijective byte tokenizer (ids 3..258) for CPU tests; the real tokenizer is o200k_harmony."""
    def encode(self, s, add_special_tokens=False):
        return [b + 3 for b in s.encode()]

    def decode(self, ids):
        return bytes(i - 3 for i in ids if 3 <= i < 259).decode(errors="replace")


SMALL_SPECIALS = {k: 259 + i for i, k in enumerate(HM.SPECIAL_TOKENS)}


def test_encode_rows_reports_exclusions():
    rows = PL.read_jsonl(f"{DATA}/validation.jsonl")[:20]
    r = PL.encode_rows(rows, ByteTok(), seq_len=1500, special_ids=SMALL_SPECIALS)
    assert r["stats"]["n"] + len(r["excluded_too_long"]) == 20
    assert all(len(e["input_ids"]) <= 1500 for e in r["examples"])
    assert all(any(l != -100 for l in e["labels"]) for e in r["examples"])


def test_export_and_merge_verification(tmp_path, tiny_ckpt):
    m = PL.load_model(tiny_ckpt, "bf16", dtype=torch.float32)
    ac = A.AdapterConfig(scope="combined", rank=4, expert_rank=2)
    A.apply_adapters(m, ac)
    with torch.no_grad():
        for p in m.parameters():
            if p.requires_grad:
                p.normal_(0, 0.02)
    man = PL.export_adapters(m, tmp_path / "ad", ac, {"run": "test"})
    assert man["sha256"] and man["base"]["revision"]
    sd = torch.load(tmp_path / "ad" / "adapters.pt", weights_only=True)
    assert set(sd) == set(man["tensors"])
    batches = [{"input_ids": torch.randint(3, 300, (2, 12), generator=torch.Generator().manual_seed(1))}]
    res = PL.verify_merge(m, batches, atol=1e-4, out_dir=tmp_path / "merged")
    assert res["passed"], res


def test_harmony_generation_parses_channels():
    tok = ByteTok()
    inv = {v: k for k, v in SMALL_SPECIALS.items()}
    S = SMALL_SPECIALS
    ids = ([S["<|channel|>"]] + tok.encode("analysis") + [S["<|message|>"]] + tok.encode("2+2=4") + [S["<|end|>"], S["<|start|>"]]
           + tok.encode("assistant") + [S["<|channel|>"]] + tok.encode("final") + [S["<|message|>"]] + tok.encode("ANSWER: 4")
           + [S["<|return|>"]])
    assert EV.parse_channels(ids, tok, inv) == "2+2=4\nANSWER: 4"
    assert EV.parse_channels(tok.encode("ANSWER: 7"), tok, inv) == "ANSWER: 7"


def test_harmony_generate_runs_on_tiny_model():
    from transformers import GptOssForCausalLM
    torch.manual_seed(0)
    m = GptOssForCausalLM(tiny_config(vocab=300)).eval()
    gen = EV.harmony_generate(m, ByteTok(), max_new_tokens=5, special_ids=SMALL_SPECIALS)
    out = gen([{"role": "user", "content": "hi"}])
    assert isinstance(out, str)


def test_generation_after_training_uses_kv_cache_and_restores_mode():
    """Guard: after training the model is in train mode with checkpointing on. Generation must decode
    incrementally (one new token per forward) and leave the mode as it found it. (On transformers 5.8.1 and
    5.26 this already holds without the explicit eval(); the test pins the behaviour for other releases.)"""
    from transformers import GptOssForCausalLM
    torch.manual_seed(0)
    m = GptOssForCausalLM(tiny_config(vocab=300))
    NR._set_checkpointing(m, True)
    m.train()
    lengths = []
    h = m.model.register_forward_pre_hook(lambda mod, args, kw: lengths.append(
        (kw.get("input_ids") if kw.get("input_ids") is not None else kw["inputs_embeds"]).shape[1]), with_kwargs=True)
    try:
        EV.harmony_generate(m, ByteTok(), max_new_tokens=6, special_ids=SMALL_SPECIALS)([{"role": "user", "content": "hi"}])
    finally:
        h.remove()
    assert len(lengths) >= 2 and all(n == 1 for n in lengths[1:]), lengths
    assert m.training


# ---------------- scoring and promotion with scripted reply functions ----------------

@pytest.fixture(scope="module")
def rows():
    return PL.read_jsonl(f"{DATA}/test_ood.jsonl")[:300]


def _oracle(rows_):
    ref = {next(m["content"] for m in r["messages"] if m["role"] == "user"): r["messages"][-1]["content"] for r in rows_}
    return lambda msgs: ref[next(m["content"] for m in msgs if m["role"] == "user")]


def test_reference_answers_score_correct(rows):
    res = EV.score_quantlab(_oracle(rows), rows, model="oracle")
    assert all(r["correct"] for r in res), [r for r in res if not r["correct"]][:2]
    ab = EV.abstention_metrics(res)
    assert ab["abstention_recall"] == 1.0 and ab["false_abstention_rate"] == 0.0


def test_abstain_everything_and_wrong_answers_are_penalized(rows):
    res = EV.score_quantlab(lambda m: "ANSWER: INSUFFICIENT", rows, model="abstainer")
    ab = EV.abstention_metrics(res)
    assert ab["abstention_recall"] == 1.0 and ab["false_abstention_rate"] > 0.9
    res2 = EV.score_quantlab(lambda m: "working\nANSWER: 123456789", rows, model="wrong")
    assert EV.breakdown(res2)["kind"]["base"]["acc"] < 0.05


def _scored(rows_, good_ids, model):
    out = []
    for r in rows_:
        m = r["meta"]
        out.append({"model": model, "id": m["id"], "family": m["family"], "kind": m.get("kind", "base"),
                    "difficulty": m.get("difficulty"), "holdout": bool(m.get("holdout_variant")),
                    "correct": m["id"] in good_ids, "status": "correct" if m["id"] in good_ids else "wrong_value",
                    "abstained": False})
    return out


def test_promotion_requires_every_check(rows):
    ids = [r["meta"]["id"] for r in rows]
    base = _scored(rows, set(ids[::3]), "base")
    better = _scored(rows, set(ids[::3]) | set(ids[1::3]), "cand")
    gate_ok = {"promote": True}
    dec = EV.promotion_decision(base, better, frozen_gate=gate_ok)
    assert dec["promote"], {k: v["ok"] for k, v in dec["checks"].items()}
    assert dec["axes"]["trading_performance"].startswith("NOT MEASURED")
    assert not EV.promotion_decision(base, better, frozen_gate=None)["promote"]
    assert not EV.promotion_decision(base, better, frozen_gate={"promote": False})["promote"]
    same = EV.promotion_decision(base, base, frozen_gate=gate_ok)
    assert not same["checks"]["ood_gain"]["ok"]
    # a candidate that wins overall but wrecks one family is refused
    fam = rows[0]["meta"]["family"]
    fam_ids = {r["meta"]["id"] for r in rows if r["meta"]["family"] == fam}
    base2 = _scored(rows, set(ids[::3]) | fam_ids, "base")
    cand2 = _scored(rows, (set(ids) - fam_ids), "cand")
    d2 = EV.promotion_decision(base2, cand2, frozen_gate=gate_ok)
    assert not d2["checks"]["no_family_regression"]["ok"] and not d2["promote"]


def test_compare_models_handles_many_models(rows):
    ids = [r["meta"]["id"] for r in rows]
    res = {"original": _scored(rows, set(ids[::2]), "o"), "adapted": _scored(rows, set(ids[::3]) | set(ids[::2]), "a"),
           "fused": _scored(rows, set(ids[1::2]), "f")}
    c = EV.compare_models(res, "original")
    assert set(c["paired_vs_reference"]) == {"adapted", "fused"}
    assert c["paired_vs_reference"]["adapted"]["lost"] == 0
    lo, hi = c["paired_vs_reference"]["adapted"]["delta_ci95"]
    assert lo <= c["paired_vs_reference"]["adapted"]["delta"] <= hi
    with pytest.raises(ValueError):
        EV.paired(res["original"][:10], res["fused"][:11])


def test_save_dense_writes_every_tensor_and_reloads_identically(tmp_path, tiny_ckpt):
    """Regression: transformers 5.8 reverses the MXFP4 load converters on save and drops dense expert weights."""
    from transformers import GptOssForCausalLM
    m = PL.load_model(tiny_ckpt, "bf16", dtype=torch.float32).eval()
    info = PL.save_dense(m, tmp_path / "dense")
    assert info["tensors"] >= len(m.state_dict()) - 1
    re = GptOssForCausalLM.from_pretrained(tmp_path / "dense", attn_implementation="eager", dtype=torch.float32).eval()
    ids = torch.randint(3, 300, (2, 10), generator=torch.Generator().manual_seed(3))
    assert torch.equal(m(input_ids=ids).logits, re(input_ids=ids).logits)


def test_save_dense_refuses_silent_tensor_loss(tmp_path, tiny_ckpt, monkeypatch):
    m = PL.load_model(tiny_ckpt, "bf16", dtype=torch.float32)
    real = type(m).save_pretrained

    def lossy(self, d, **kw):  # simulate a writer that drops expert weights
        real(self, d, **kw)
        from safetensors.torch import load_file, save_file
        f = PL.Path(d) / "model.safetensors"
        sd = {k: v for k, v in load_file(str(f)).items() if not k.endswith("experts.gate_up_proj")}
        save_file(sd, str(f), metadata={"format": "pt"})

    monkeypatch.setattr(type(m), "save_pretrained", lossy)
    with pytest.raises(RuntimeError, match="dropped"):
        PL.save_dense(m, tmp_path / "lossy")


def test_batched_prefetch_equals_one_at_a_time_and_serves_from_cache():
    """Left-padded batches (prompts longer than the sliding window) give the same greedy replies as batch-1,
    for the adapted model and, through ``context``, for the base model with adapters disabled."""
    from transformers import GptOssForCausalLM
    torch.manual_seed(0)
    m = GptOssForCausalLM(tiny_config(vocab=300)).eval()
    plain = GptOssForCausalLM(tiny_config(vocab=300)).eval()
    plain.load_state_dict(m.state_dict())
    A.apply_adapters(m, A.AdapterConfig(scope="combined", rank=4, expert_rank=2))
    with torch.no_grad():
        for p in m.parameters():
            if p.requires_grad:
                p.normal_(0, 0.05)
    convs = [[{"role": "user", "content": "x" * n}] for n in (1, 13, 4, 29, 7, 13)]
    one = EV.harmony_generate(m, ByteTok(), max_new_tokens=6, special_ids=SMALL_SPECIALS)
    expect = [one(c) for c in convs]
    base_expect = [EV.harmony_generate(plain, ByteTok(), max_new_tokens=6, special_ids=SMALL_SPECIALS)(c) for c in convs]
    calls = {"n": 0}
    real = m.generate

    def counting(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    m.generate = counting
    gen = EV.harmony_generate(m, ByteTok(), max_new_tokens=6, special_ids=SMALL_SPECIALS, batch_size=4)
    base = EV.harmony_generate(m, ByteTok(), max_new_tokens=6, special_ids=SMALL_SPECIALS, batch_size=4,
                               context=lambda: A.adapters_disabled(m))
    info = gen.prefetch(convs)
    assert info == {"generated": 5, "cached": 5, "batches": 2}         # duplicate conversation generated once
    assert calls["n"] == 2
    assert [gen(c) for c in convs] == expect and calls["n"] == 2       # served from the cache
    base.prefetch(convs)
    assert [base(c) for c in convs] == base_expect
    assert expect != base_expect                                        # the adapters change the replies


# ---------------- merge verification: routing replay, exact checks, sensitivity ----------------

def _merge_model(tiny_ckpt, dtype, std=0.02, scope="combined"):
    m = PL.load_model(tiny_ckpt, "bf16", dtype=dtype).eval()
    A.apply_adapters(m, A.AdapterConfig(scope=scope, rank=4, expert_rank=2))
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for _, p in sorted(m.named_parameters()):
            if p.requires_grad:
                p.copy_(torch.randn(p.shape, generator=g) * std)
    return m


_PROBE = [{"input_ids": torch.randint(3, 300, (1, 256), generator=torch.Generator().manual_seed(1))}]


def test_bf16_merge_verified_with_replayed_routing(tiny_ckpt):
    """Regression for CI run 48688621292: a correct BF16 merge whose plain logit comparison is dominated by
    near-tie expert-routing flips (a CPU-kernel-dependent jump, 0.097 on the CI runner) must pass at the
    notebook tolerance 0.05, with the flips and the natural-routing difference reported."""
    res = PL.verify_merge(_merge_model(tiny_ckpt, torch.bfloat16), _PROBE, atol=5e-2)
    assert res["passed"], res
    assert res["max_abs_diff_merge"] <= 5e-2
    assert res["untouched_changed"] == [] and res["untouched_tensors"] > 10
    assert res["routing_flips"]["decisions"] == 2 * 256
    assert set(res["merge"]["delta_lost"]) == {"attention", "experts"}
    # replay is what removes the jump: without flips the two differences coincide
    if res["routing_flips"]["flips"] == 0:
        assert res["max_abs_diff_natural_routing"] == res["max_abs_diff_merge"]


def test_fp32_merge_is_exact_under_replay(tiny_ckpt):
    res = PL.verify_merge(_merge_model(tiny_ckpt, torch.float32), _PROBE, atol=1e-4)
    assert res["passed"] and res["max_abs_diff_merge"] <= 1e-5 and res["routing_flips"]["flips"] == 0


def _square_transposed(orig):
    def f(self):
        d = orig(self)
        return d.T.contiguous() if d.shape[0] == d.shape[1] else d
    return f


_BUGS = {
    "attention delta applied twice": (A.LoRALinear, "delta_weight", lambda o: (lambda self: 2 * o(self))),
    "attention delta transposed": (A.LoRALinear, "delta_weight", _square_transposed),
    "expert delta dropped": (A.ExpertLoRA, "delta",
                             lambda o: (lambda self, k, e: None if o(self, k, e) is None else 0 * o(self, k, e))),
}


@pytest.mark.parametrize("dtype,atol", [(torch.float32, 1e-4), (torch.bfloat16, 5e-2)])
@pytest.mark.parametrize("bug", sorted(_BUGS))
def test_merge_verification_catches_wrong_merges(tiny_ckpt, monkeypatch, bug, dtype, atol):
    cls, attr, make = _BUGS[bug]
    monkeypatch.setattr(cls, attr, make(getattr(cls, attr)))
    res = PL.verify_merge(_merge_model(tiny_ckpt, dtype), _PROBE, atol=atol)
    assert not res["passed"] and res["max_abs_diff_merge"] > 2 * atol, res


def test_merge_verification_catches_changes_to_untouched_tensors(tiny_ckpt, monkeypatch):
    real = A.merge_adapters

    def merge_and_touch_router(model):
        out = real(model)
        with torch.no_grad():
            model.model.layers[1].mlp.router.bias.add_(1e-3)
        return out

    monkeypatch.setattr(PL, "merge_adapters", merge_and_touch_router)
    res = PL.verify_merge(_merge_model(tiny_ckpt, torch.float32), _PROBE, atol=1e-4)
    assert not res["passed"] and res["untouched_changed"] == ["model.layers.1.mlp.router.bias"]


def test_routing_replay_forces_recorded_experts_and_checks_alignment(tiny_ckpt):
    from vincent.gptoss import routing as RT
    m = PL.load_model(tiny_ckpt, "bf16", dtype=torch.float32).eval()
    ids = _PROBE[0]["input_ids"]
    with torch.no_grad():
        with RT.RoutingReplay(m) as rec:
            ref = m(input_ids=ids).logits
        m.model.layers[0].mlp.router.bias[3] += 50.0          # expert 3 now wins every token in layer 0
        with RT.RoutingReplay(m) as moved:
            m(input_ids=ids)
        assert RT.routing_flips(rec.recording, moved.recording)["flips"] > 0
        with RT.RoutingReplay(m, rec.recording) as rp:
            m(input_ids=ids)
        assert rp.disagreements > 0
        m.model.layers[0].mlp.router.bias[3] -= 50.0
        with RT.RoutingReplay(m, rec.recording) as rp2:
            assert torch.equal(m(input_ids=ids).logits, ref)  # replaying a run's own routing is exact
        assert rp2.disagreements == 0
        with pytest.raises(RuntimeError, match="used 0 of"):
            with RT.RoutingReplay(m, rec.recording):
                pass
        with pytest.raises(RuntimeError, match="mismatch"):
            with RT.RoutingReplay(m, rec.recording[1:] + rec.recording[:1]):
                m(input_ids=ids)


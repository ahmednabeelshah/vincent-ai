"""Workstream 4: training efficiency on real HF Qwen3 code paths (tiny random-init models, CPU, no downloads)."""
import copy
import json
import random
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("peft")
from helpers import make_tiny_hf  # noqa: E402

from vincent.training import algos, efficiency as E  # noqa: E402
from vincent.training.checkpoint import merge_lora_hf  # noqa: E402
from vincent.training.hf import HFCodec, HFTrainConfig, load_model  # noqa: E402
from vincent.training.trainer import Trainer, TrainerConfig  # noqa: E402

torch.set_num_threads(2)
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return make_tiny_hf(tmp_path_factory.mktemp("tiny_eff"))


def _model(path, attn="eager", ckpt=False, dropout=0.0, seed=0):
    torch.manual_seed(seed)
    cfg = HFTrainConfig(base_model=path, spec="Qwen3-0.6B", method="lora", lora_r=4, lora_alpha=8, lora_dropout=dropout,
                        max_len=96, grad_ckpt=ckpt, precision="fp32", attn_impl=attn, lora_targets=TARGETS)
    m, tok = load_model(cfg, device_map=None)
    with torch.no_grad():               # non-zero B so LoRA paths carry gradient signal through the whole network
        for n, p in m.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.05, generator=torch.Generator().manual_seed(hash(n) % 2 ** 31))
    return m, tok


def _pairs(n, seed=0):
    r = random.Random(seed)
    out = []
    for _ in range(n):
        a, b = r.randint(0, 29), r.randint(0, 29)
        out.append((f"{a}+{b}=" + " hello" * r.randint(0, 6), f"{a + b}" + " world" * r.randint(0, 4)))
    return out


def _grads(model):
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}


# ------------------------------------------------------------------ packing correctness
@pytest.mark.parametrize("attn", ["eager", "sdpa"])
def test_packing_isolates_documents_logits_equal_unpacked(tiny, attn):
    model, tok = _model(tiny, attn)
    model.eval()
    rows = E.tokenize_pairs(HFCodec(tok, 96, chat=False), _pairs(9))
    packed = E.pack_rows(rows, 64, tok.pad_token_id)
    assert len(packed.doc_index) < len(rows)                     # really packed (several docs per row)
    logits = E.packed_forward(model, packed)
    for b, members in enumerate(packed.doc_index):
        for k, i in enumerate(members):
            sel = packed.seq_ids[b] == k
            alone = model.hf(input_ids=torch.tensor([rows[i][0]]), use_cache=False).logits[0]
            assert torch.allclose(logits[b, sel], alone, atol=1e-5), (b, i)
    # hazard: a plain causal mask over the packed row (what you get without seq_ids) lets doc 2 see doc 1
    two = [b for b, mem in enumerate(packed.doc_index) if len(mem) > 1][0]
    plain = E.Packed(packed.input_ids[two:two + 1], packed.loss_mask[two:two + 1], packed.position_ids[two:two + 1],
                     (packed.seq_ids[two:two + 1] >= 0).long() - 1 + (packed.seq_ids[two:two + 1] >= 0).long(), [[0]])
    leak = E.packed_forward(model, plain)[0]
    second = packed.seq_ids[two] == 1
    assert not torch.allclose(leak[second], logits[two, second], atol=1e-3)


def test_packed_loss_equals_unpacked_per_example_and_in_aggregate(tiny):
    model, tok = _model(tiny, "sdpa")
    codec = HFCodec(tok, 96, chat=False)
    pairs = _pairs(12, seed=1)
    rows = E.tokenize_pairs(codec, pairs)
    packed = E.pack_rows(rows, 80, tok.pad_token_id)
    per = E.packed_per_example_losses(model, packed)
    for i, p in enumerate(pairs):
        ref = algos.sft_loss(model, *codec.collate([p]))[0].item()
        assert per[i] == pytest.approx(ref, abs=1e-5)
    # whole-batch token-mean objective and its gradients are identical to the right-padded batch
    model.zero_grad()
    lp, mp = E.packed_sft_loss(model, packed)
    lp.backward()
    gp = _grads(model)
    model.zero_grad()
    lu = algos.sft_loss(model, *codec.collate(pairs))[0]
    lu.backward()
    gu = _grads(model)
    assert lp.item() == pytest.approx(lu.item(), abs=1e-5)
    assert mp["target_tokens"] == float(codec.collate(pairs)[1][:, 1:].sum())
    assert all(torch.allclose(gp[k], gu[k], atol=1e-5, rtol=1e-4) for k in gu)


def test_pack_plan_ffd_properties():
    lengths = [50, 10, 40, 30, 20, 60, 5]
    bins = E.plan_packs(lengths, 64)
    assert sorted(i for b in bins for i in b) == list(range(len(lengths)))
    assert all(sum(lengths[i] for i in b) <= 64 for b in bins)
    assert len(bins) == 4                                        # lower bound ceil(215/64)=4 reached
    with pytest.raises(ValueError):
        E.plan_packs([65], 64)
    rows = [([1, 2, 3], [0, 1, 1]), ([4, 5], [1, 1])]
    p = E.pack_rows(rows, 8, 0)
    assert p.position_ids.tolist() == [[0, 1, 2, 0, 1]] and p.seq_ids.tolist() == [[0, 0, 0, 1, 1]]
    assert p.loss_mask.tolist() == [[0, 1, 1, 0, 1]]             # first token of every document is never a target


# ------------------------------------------------------------------ gradient checkpointing / attention
@pytest.mark.parametrize("attn", ["eager", "sdpa"])
def test_gradient_checkpointing_same_grads_on_packed_batch(tiny, attn):
    rows = None
    grads = []
    for ckpt in (False, True):
        model, tok = _model(tiny, attn, ckpt=ckpt)
        model.train()
        rows = rows or E.tokenize_pairs(HFCodec(tok, 96, chat=False), _pairs(8, seed=2))
        loss, _ = E.packed_sft_loss(model, E.pack_rows(rows, 64, tok.pad_token_id))
        loss.backward()
        grads.append((loss.item(), _grads(model)))
        assert model.hf.is_gradient_checkpointing == ckpt
    (l0, g0), (l1, g1) = grads
    assert l0 == pytest.approx(l1, abs=1e-6) and g0.keys() == g1.keys() and len(g0) > 0
    assert all(torch.allclose(g0[k], g1[k], atol=1e-6, rtol=1e-5) for k in g0)


def test_attention_selection_and_sdpa_matches_eager(tiny):
    assert E.choose_attn_impl(None, False) == "sdpa"
    assert E.choose_attn_impl((8, 6), True) == "sdpa"                        # sdpa is the default even with flash-attn
    assert E.choose_attn_impl((8, 6), True, prefer_flash=True) == "flash_attention_2"
    assert E.choose_attn_impl((7, 5), True, prefer_flash=True) == "sdpa"     # pre-Ampere: no FA2
    assert E.choose_attn_impl((12, 0), False, prefer_flash=True) == "sdpa"   # sm120: flash-attn not installed -> sdpa
    m1, tok = _model(tiny, "eager")
    m2, _ = _model(tiny, "sdpa")
    assert m2.hf.config._attn_implementation == "sdpa"
    p = E.pack_rows(E.tokenize_pairs(HFCodec(tok, 96, chat=False), _pairs(6)), 64, tok.pad_token_id)
    assert torch.allclose(E.packed_forward(m1.eval(), p), E.packed_forward(m2.eval(), p), atol=1e-5)


# ------------------------------------------------------------------ precision
def test_precision_policy_and_fp32_master_lora_under_bf16_autocast(tiny):
    assert E.precision_policy((8, 6)) == E.PrecisionPolicy("bf16", "fp32", False, E.precision_policy((8, 6)).reason)  # A10G
    assert E.precision_policy((12, 0)).compute_dtype == "bf16" and not E.precision_policy((12, 0)).loss_scaling
    assert E.precision_policy((7, 5)).loss_scaling and E.precision_policy(None).compute_dtype == "fp32"
    model, tok = _model(tiny, "sdpa")
    for n, p in model.named_parameters():          # bf16 storage everywhere, as a bf16 base load would give
        p.data = p.data.to(torch.bfloat16)
    counts = E.apply_precision(model, E.precision_policy((8, 6)))
    assert set(counts) == {"torch.float32"}
    assert all(p.dtype == torch.bfloat16 for n, p in model.named_parameters() if not p.requires_grad)
    rows = E.tokenize_pairs(HFCodec(tok, 96, chat=False), _pairs(8))
    batch = E.pack_rows(rows, 64, tok.pad_token_id)
    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    tr = Trainer(model, E.packed_sft_loss, lambda s: batch, TrainerConfig(steps=4, lr=1e-3, warmup=1, precision="bf16", log_every=1))
    assert tr._make_scaler() is None                                         # no loss scaling for bf16
    out = tr.train()
    assert out["final_loss"] == out["final_loss"] and out["final_loss"] < 20
    after = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert all(p.dtype == torch.float32 for p in after.values())             # master weights stayed fp32
    assert all(st["exp_avg"].dtype == torch.float32 for st in tr.opt.state.values())
    assert any(not torch.equal(before[n], after[n]) for n in before)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        lb = E.packed_sft_loss(model, batch)[0].item()
    model32 = copy.deepcopy(model).float()
    l32 = E.packed_sft_loss(model32, batch)[0].item()
    assert abs(lb - l32) / l32 < 0.03


# ------------------------------------------------------------------ optimizer memory
def test_optimizer_state_bytes_measured_and_8bit_path_explicit(tiny):
    model, tok = _model(tiny, "sdpa")
    params = [p for p in model.parameters() if p.requires_grad]
    n = sum(p.numel() for p in params)
    batch = E.pack_rows(E.tokenize_pairs(HFCodec(tok, 96, chat=False), _pairs(4)), 64, tok.pad_token_id)
    measured = {}
    for kind in ("adamw", "sgd"):
        opt, info = E.make_optimizer(params, kind, lr=1e-4)
        E.packed_sft_loss(model, batch)[0].backward()
        opt.step()
        opt.zero_grad()
        measured[kind] = E.optimizer_state_bytes(opt)
    assert measured["adamw"] == 8 * n + 4 * len(params) or measured["adamw"] == 8 * n + 8 * len(params)   # m, v fp32 + step
    assert measured["adamw"] / n == pytest.approx(E.OPT_STATE_BYTES_PER_PARAM["adamw"], rel=0.01)
    assert measured["sgd"] == 0
    try:
        import bitsandbytes  # noqa: F401
        has_bnb = torch.cuda.is_available()
    except ImportError:
        has_bnb = False
    if not has_bnb:
        with pytest.raises(E.OptimizerUnavailable):
            E.make_optimizer(params, "paged_adamw_8bit")
        opt, info = E.make_optimizer(params, "paged_adamw_8bit", fallback="adamw")
        assert info["used"] == "adamw" and info["fallback_reason"] and isinstance(opt, torch.optim.AdamW)
    with pytest.raises(ValueError):
        E.make_optimizer(params, "lion")
    # 8-bit AdamW state is 1/4 of fp32 AdamW (2 vs 8 bytes / param): the saving the A10G 8B config relies on
    assert E.OPT_STATE_BYTES_PER_PARAM["paged_adamw_8bit"] * 4 == E.OPT_STATE_BYTES_PER_PARAM["adamw"]


# ------------------------------------------------------------------ gradient accumulation with packing
def test_grad_accumulation_over_packed_micro_batches_equals_full_batch(tiny):
    model, tok = _model(tiny, "sdpa")
    rows = E.tokenize_pairs(HFCodec(tok, 96, chat=False), _pairs(16, seed=3))
    full = E.pack_rows(rows, 48, tok.pad_token_id)
    assert full.input_ids.shape[0] >= 4
    model.zero_grad()
    E.packed_sft_loss(model, full)[0].backward()
    g_full = _grads(model)
    model.zero_grad()
    parts = E.split_packed(full, 3)
    W = sum(p.n_target_tokens for p in parts)
    for p in parts:                                  # token-weighted accumulation, as Trainer(weight_fn=...) does
        (E.packed_sft_loss(model, p)[0] * (p.n_target_tokens / W)).backward()
    g_acc = _grads(model)
    assert all(torch.allclose(g_full[k], g_acc[k], atol=1e-6, rtol=1e-4) for k in g_full)


# ------------------------------------------------------------------ adaptive batch sizing
def _sim_oom(limit, calls):
    def step(b):
        calls.append(b)
        if b > limit:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return b
    return step


def test_oom_backoff_search_finds_exact_limit_with_few_trials():
    for limit in (1, 2, 7, 37, 64, 255):
        calls = []
        r = E.find_max_micro_batch(_sim_oom(limit, calls), start=4, limit=256)
        assert r["micro_batch"] == limit
        assert len(calls) <= 2 * 8 + 2
    calls = []
    assert E.find_max_micro_batch(_sim_oom(0, calls), start=8)["micro_batch"] == 0
    assert calls == [8, 4, 2, 1]
    assert E.find_max_micro_batch(_sim_oom(1000, []), start=1, limit=48)["micro_batch"] == 48
    with pytest.raises(ValueError):                                  # non-OOM errors are not swallowed
        E.find_max_micro_batch(lambda b: (_ for _ in ()).throw(ValueError("bug")))
    assert E.is_oom(RuntimeError("CUDA error: out of memory")) and not E.is_oom(RuntimeError("shape mismatch"))


def test_runtime_oom_backoff_keeps_global_batch():
    seen = []

    def step(micro, accum):
        seen.append((micro, accum))
        if micro > 4:
            raise RuntimeError("CUDA out of memory")
        return micro * accum
    g = E.OOMBackoff(micro_batch=16, accum=2)
    assert g.run(step) == 32 and g.micro_batch == 4 and g.accum == 8 and g.global_batch == 32
    assert seen == [(16, 2), (8, 4), (4, 8)] and len(g.events) == 2
    g2 = E.OOMBackoff(micro_batch=1, accum=4)
    with pytest.raises(RuntimeError):
        g2.run(lambda m, a: (_ for _ in ()).throw(RuntimeError("out of memory")))


def test_token_budget_batching_respects_budget():
    r = random.Random(0)
    lengths = [r.randint(5, 300) for _ in range(500)]
    for padded in (True, False):
        bs = E.token_budget_batches(lengths, 1024, padded=padded)
        assert sorted(i for b in bs for i in b) == list(range(500))
        for b in bs:
            cost = max(lengths[i] for i in b) * len(b) if padded else sum(lengths[i] for i in b)
            assert cost <= 1024
    assert len(E.token_budget_batches(lengths, 1024, padded=False)) <= len(E.token_budget_batches(lengths, 1024, padded=True))
    assert all(len(b) <= 3 for b in E.token_budget_batches(lengths, 4096, max_batch=3))
    with pytest.raises(ValueError):
        E.token_budget_batches([2000], 1024)


def test_padding_stats_exact_on_small_case():
    s = E.padding_stats([10, 30, 20, 40], max_len=64, micro_batch=2)
    assert s["real_tokens"] == 100
    assert s["pad_to_max_len"]["slots"] == 256
    assert s["padded_sorted"]["slots"] == 2 * 20 + 2 * 40
    assert s["packed_ffd"]["slots"] == 2 * 64
    assert s["packed_ffd"]["padding_waste_pct"] == pytest.approx(100 * (1 - 100 / 128), abs=0.01)


# ------------------------------------------------------------------ recovery / early stopping / export with packing
def _packed_batch_fn(tok, rows, per=6):
    def bf(step):
        idx = random.Random(step).sample(range(len(rows)), per)
        return E.pack_rows([rows[i] for i in idx], 64, tok.pad_token_id)
    return bf


def test_packed_training_interrupt_and_resume_is_bitwise_identical(tiny, tmp_path):
    cfg = TrainerConfig(steps=8, lr=2e-3, warmup=2, accum=2, ckpt_every=3, log_every=1, keep_last=5)
    ref_model, tok = _model(tiny, "sdpa", dropout=0.1, seed=5)
    rows = E.tokenize_pairs(HFCodec(tok, 96, chat=False), _pairs(40, seed=4))
    wf = lambda b: b.n_target_tokens  # noqa: E731
    torch.manual_seed(11)
    ref = Trainer(ref_model, E.packed_sft_loss, _packed_batch_fn(tok, rows), cfg, tmp_path / "ref", weight_fn=wf,
                  lineage={"packing": {"max_len": 64}})
    ref.train()
    m1, _ = _model(tiny, "sdpa", dropout=0.1, seed=5)
    torch.manual_seed(11)
    t1 = Trainer(m1, E.packed_sft_loss, _packed_batch_fn(tok, rows), cfg, tmp_path / "run", weight_fn=wf,
                 lineage={"packing": {"max_len": 64}})
    t1.train(stop_at=3)                                   # "pre-empted" after the step-3 checkpoint
    (tmp_path / "run" / "garbage.pt").write_bytes(b"x")
    m2, _ = _model(tiny, "sdpa", dropout=0.1, seed=99)    # fresh process: different init RNG
    t2 = Trainer(m2, E.packed_sft_loss, _packed_batch_fn(tok, rows), cfg, tmp_path / "run", weight_fn=wf,
                 lineage={"packing": {"max_len": 64}})
    t2.train()
    assert [h["loss"] for h in t2.history if "loss" in h] == [h["loss"] for h in ref.history if "loss" in h]
    sd_ref, sd2 = ref._trainable_state(), t2._trainable_state()
    assert all(torch.equal(sd_ref[k], sd2[k]) for k in sd_ref)
    # changing the packing config is a different run: refuse to resume into it
    from vincent.training.trainer import ConfigMismatch
    m3, _ = _model(tiny, "sdpa")
    with pytest.raises(ConfigMismatch):
        Trainer(m3, E.packed_sft_loss, _packed_batch_fn(tok, rows), cfg, tmp_path / "run",
                lineage={"packing": {"max_len": 128}}).resume()


@pytest.mark.parametrize("metric", ["eval_loss", "verifier_score"])
def test_early_stopping_with_patience_restores_best_adapter(tiny, tmp_path, metric):
    model, tok = _model(tiny, "sdpa")
    rows = E.tokenize_pairs(HFCodec(tok, 96, chat=False), _pairs(30, seed=6))
    script = {"eval_loss": [3.0, 2.0, 1.5, 1.6, 1.55, 1.7, 1.0], "verifier_score": [0.1, 0.3, 0.5, 0.5, 0.49, 0.4, 0.9]}[metric]
    snaps, calls = [], []

    def ev(m):
        calls.append(1)
        snaps.append({k: v.clone() for k, v in m.state_dict().items() if "lora_" in k})
        return script[len(calls) - 1]
    mode = "min" if metric == "eval_loss" else "max"
    cfg = TrainerConfig(steps=50, lr=2e-3, warmup=1, eval_every=2, patience=3, mode=mode, min_delta=1e-3, ckpt_every=1000,
                        log_every=1000)
    out = Trainer(model, E.packed_sft_loss, _packed_batch_fn(tok, rows), cfg, tmp_path / metric, eval_fn=ev).train()
    assert out["stopped_early"] and out["step"] == 12 and len(calls) == 6     # best at round 3, then 3 bad rounds
    assert out["best"] == script[2]
    final = {k: v for k, v in model.state_dict().items() if "lora_" in k}
    assert all(torch.equal(final[k], snaps[2][k]) for k in final)              # best adapter restored, not the last


def test_merge_export_after_packed_training_matches_adapter_and_records_packing(tiny, tmp_path):
    model, tok = _model(tiny, "sdpa")
    rows = E.tokenize_pairs(HFCodec(tok, 96, chat=False), _pairs(30, seed=7))
    Trainer(model, E.packed_sft_loss, _packed_batch_fn(tok, rows), TrainerConfig(steps=5, lr=3e-3, warmup=1, log_every=10)).train()
    model.hf.save_pretrained(str(tmp_path / "adapter"))
    packing = {"enabled": True, "max_len": 64, "algorithm": "ffd", "attention": "block_causal_mask(sdpa)", "position_ids": "reset"}
    sha = merge_lora_hf(Path(tiny), tmp_path / "adapter", tmp_path / "merged", {"packing": packing})
    man = json.loads((tmp_path / "merged" / "manifest.json").read_text())
    assert man["training"]["packing"] == packing and len(sha) == 64
    import transformers
    merged = transformers.AutoModelForCausalLM.from_pretrained(str(tmp_path / "merged"), attn_implementation="sdpa").eval()
    batch = E.pack_rows(rows[:8], 64, tok.pad_token_id)
    model.eval()
    assert torch.allclose(E.packed_forward(model, batch), E.packed_forward(merged, batch), atol=1e-4)

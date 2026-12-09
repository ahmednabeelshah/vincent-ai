"""vincent.quant.training.v5_offload: the validated V5 disk-offload path as the V6 runtime. CPU only (tiny Qwen3).

The GPU load (NF4 32B) cannot run here; everything after it does: FP32 disk endpoints (2 MiB chunks, SHA-256 readback,
private mapping), prepare_model_for_kbit_training + LoRA all-linear, CPU endpoint routes, per-parameter gradient offload,
CPU master AdamW, KV-cache greedy decoding, block-diagonal packing. The offload step must match plain PEFT training."""
import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("peft")
from helpers import make_tiny_hf  # noqa: E402

from vincent.quant.training import a10g_offload_spec as S  # noqa: E402
from vincent.quant.training import adapter_store as AS  # noqa: E402
from vincent.quant.training import data as D  # noqa: E402
from vincent.quant.training import v5_offload as V  # noqa: E402

torch.set_num_threads(2)
RANK, ALPHA = 4, 8


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return make_tiny_hf(tmp_path_factory.mktemp("tiny_v5"))


def _base(path):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(path, attn_implementation="eager")


def _runtime(tiny, tmp_path, dropout=0.0, **kw):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tiny)
    base = _base(tiny)
    base.is_loaded_in_4bit = True     # take prepare_model_for_kbit_training's quantized branch, as the NF4 model does
    expected = {n: tuple(p.shape) for n, p in base.named_parameters()}
    ep = base.get_input_embeddings().weight.numel() + base.get_output_embeddings().weight.numel()
    rec = {}
    rt = V.V5OffloadRuntime(S.LOCKED, device="cpu", record=rec, max_seq=128, step_timeout_s=600, **kw)
    model, tok = rt.prepare(base, tok, dropout, expected=expected, rank=RANK, alpha=ALPHA,
                            endpoint_dtype=torch.float32, endpoint_parameters=ep, compute_dtype=torch.float32,
                            scratch=str(tmp_path))
    return rt, model, tok, rec


def _reference(tiny, seed=8401):
    from peft import LoraConfig, get_peft_model
    base = _base(tiny)
    for p in base.parameters():
        p.requires_grad_(False)
    torch.manual_seed(seed)
    m = get_peft_model(base, LoraConfig(r=RANK, lora_alpha=ALPHA, lora_dropout=0.0, target_modules="all-linear",
                                        task_type="CAUSAL_LM"))
    return m


def _encoded(tok, n=6):
    rows = [{"messages": [{"role": "user", "content": f"{a}+{a + 3}=?"},
                          {"role": "assistant", "content": f"{a + a + 3}"}]} for a in range(1, n + 1)]
    return [D.encode_chat(tok, r["messages"], 128) for r in rows]


def test_verbatim_v5_functions_match_pinned_notebook():
    chk = V.verbatim_check()
    assert chk["ok"], chk
    assert chk["sha256"] == V.V5_NOTEBOOK_SHA256 and not chk["mismatched"] and len(chk["functions"]) == 7


def test_verbatim_check_detects_an_edit(tmp_path):
    nb = json.loads(V.V5_NOTEBOOK.read_text())
    nb["cells"][12]["source"] = [s.replace("2*2**20", "4*2**20") for s in nb["cells"][12]["source"]]
    p = tmp_path / "v5.ipynb"
    p.write_text(json.dumps(nb))
    chk = V.verbatim_check(p)
    assert not chk["ok"] and "write_frozen_fp32" in chk["mismatched"]


def test_prepare_offloads_endpoints_to_private_fp32_disk_mapping(tiny, tmp_path):
    rt, model, tok, rec = _runtime(tiny, tmp_path)
    assert rt.embed.weight.device.type == "cpu" and rt.embed.weight.dtype == torch.float32
    assert not rt.embed.weight.requires_grad and not rt.head.weight.requires_grad
    files = rec["offloaded"]["files"]
    assert [f["name"] for f in files] == ["embedding", "output"] and all(f["readback_verified"] for f in files)
    ref = _base(tiny)
    assert torch.equal(rt.embed.weight, ref.get_input_embeddings().weight)       # FP32 copy is exact
    assert torch.equal(rt.head.weight, ref.get_output_embeddings().weight)
    assert rec["adapter"]["target_count"] == 7 * 2 and rec["adapter"]["rank"] == RANK
    exp = S.expected_lora_parameters({"layers": 2, "hidden": 32, "intermediate": 64, "heads": 2, "kv_heads": 1,
                                      "head_dim": 16}, RANK)
    assert rec["adapter"]["trainable_parameters"] == exp == rt.expected_lora
    assert model.is_gradient_checkpointing and Path(rt.backing_dir.name).is_dir()
    d = rt.backing_dir.name
    rt.close()
    assert not Path(d).exists()


def test_offload_step_matches_plain_peft_training(tiny, tmp_path):
    rt, model, tok, _ = _runtime(tiny, tmp_path)
    ref = _reference(tiny)
    for (n1, p1), (n2, p2) in zip(rt.named_params, [(n, p) for n, p in ref.named_parameters() if p.requires_grad]):
        assert n1 == n2 and torch.equal(p1, p2)                                   # same LoRA initialisation
    opt = rt.v5_make_optimizer(model, 5e-3, 0.01)
    ref_opt = torch.optim.AdamW([p for p in ref.parameters() if p.requires_grad], lr=5e-3, betas=(0.9, 0.999),
                                eps=1e-8, weight_decay=0.01, foreach=False)
    for ids, labels in _encoded(tok, 3):
        loss = rt.v5_train_step(model, opt, ids, labels)
        ref.train()
        rl = ref(input_ids=torch.tensor([ids]), labels=torch.tensor([labels])).loss
        ref_opt.zero_grad(set_to_none=True)
        rl.backward()
        torch.nn.utils.clip_grad_norm_([p for p in ref.parameters() if p.requires_grad], 1.0)
        ref_opt.step()
        assert loss == pytest.approx(float(rl), rel=1e-5, abs=1e-6)
    for (_, p1), (_, p2) in zip(rt.named_params, [(n, p) for n, p in ref.named_parameters() if p.requires_grad]):
        assert torch.allclose(p1, p2, atol=1e-6)
    assert all(p.grad is None for _, p in rt.named_params)                       # gradients never stay on the model
    assert rt.last_step["changed_tensors"] == len(rt.named_params) and rt.last_step["state_entries"] == len(rt.named_params)
    # CPU masters equal the live adapter
    assert all(torch.equal(rt.cpu_params[n], p) for n, p in rt.named_params)
    ids, labels = _encoded(tok, 4)[3]
    with torch.no_grad():
        ref.eval()
        rv = float(ref(input_ids=torch.tensor([ids]), labels=torch.tensor([labels])).loss)
    assert rt.v5_eval_loss(model, ids, labels) == pytest.approx(rv, rel=1e-5)
    rt.close()


def test_block_packing_equals_separate_conversations(tiny, tmp_path):
    rt, model, tok, _ = _runtime(tiny, tmp_path)
    with torch.no_grad():                         # non-zero B so the adapter matters
        for n, p in rt.named_params:
            if "lora_B" in n:
                p.normal_(0, 0.05)
    enc = _encoded(tok, 3)
    packs = V.pack_sequential(enc, 128)
    assert len(packs) == 1 and len(set(packs[0][2])) == 3
    ids, labels, seg = packs[0]
    packed = rt.v5_eval_loss(model, ids, labels, seg)
    num = den = 0.0
    for i, l in enc:
        n = V.supervised_tokens(l)
        num += rt.v5_eval_loss(model, i, l) * n
        den += n
    assert packed == pytest.approx(num / den, rel=1e-5)
    # without the block mask the conversations would see each other: the loss differs
    assert rt.v5_eval_loss(model, ids, labels) != pytest.approx(packed, rel=1e-6)
    rt.close()


def test_pack_sequential_preserves_order_and_masks_boundaries():
    enc = [([1, 2, 3], [-100, 2, 3]), ([4, 5], [-100, 5]), ([6, 7, 8, 9], [-100, -100, 8, 9]), ([10], [10])]
    packs = V.pack_sequential(enc, 6)
    assert [p[0] for p in packs] == [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]
    assert packs[1][1] == [-100, -100, 8, 9, -100] and packs[1][2] == [0, 0, 0, 0, 1]
    with pytest.raises(ValueError):
        V.pack_sequential([([1] * 7, [1] * 7)], 6)
    s = V.stress_sequence(enc, 8)
    assert len(s[0]) == 8 and s[2] == [0, 0, 0, 1, 1, 2, 2, 2] and V.supervised_tokens(s[1]) > 0
    with pytest.raises(ValueError):
        V.stress_sequence(enc, 50)
    bi = V.block_inputs([0, 0, 1, 1, 1], "cpu", torch.float32)
    assert bi["position_ids"].tolist() == [[0, 1, 0, 1, 2]]
    assert bi["attention_mask"][0, 0, 3, 1] < -1e30 and bi["attention_mask"][0, 0, 3, 2] == 0


def test_generate_matches_hf_greedy(tiny, tmp_path):
    rt, model, tok, _ = _runtime(tiny, tmp_path)
    msgs = [{"role": "user", "content": "3+4=?"}]
    out = rt.v5_generate(model, tok, msgs, 12)
    ref = _reference(tiny)
    ref.eval()
    prefix = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=False)
    with torch.no_grad():
        g = ref.generate(input_ids=torch.tensor([prefix]), attention_mask=torch.ones(1, len(prefix), dtype=torch.long),
                         max_new_tokens=12, do_sample=False, pad_token_id=tok.eos_token_id,
                         eos_token_id=tok.eos_token_id)
    assert out == tok.decode(g[0, len(prefix):], skip_special_tokens=True).strip()
    # the base arm of the quality gate: adapter disabled through the same path
    with torch.no_grad():
        for n, p in rt.named_params:
            if "lora_B" in n:
                p.normal_(0, 0.5)
    with model.disable_adapter():
        assert rt.v5_generate(model, tok, msgs, 12) == out
    rt.close()


def test_checkpoint_roundtrip_with_cpu_masters(tiny, tmp_path):
    rt, model, tok, _ = _runtime(tiny, tmp_path)
    opt = rt.v5_make_optimizer(model, 5e-3, 0.0)
    keys = rt.v5_optimizer_param_keys(model, opt)
    assert keys == [AS.peft_key(n) for n, _ in rt.named_params]
    store = AS.AdapterCheckpointStore(tmp_path / "ck", keep_last=2)
    e0 = store.save(model, step=0, config_hash="c", dataset_sha256="d", metrics={"validation_loss": 1.0})
    ids, labels = _encoded(tok, 1)[0]
    rt.v5_train_step(model, opt, ids, labels)
    e1 = store.save(model, step=1, config_hash="c", dataset_sha256="d", metrics={"validation_loss": 0.5},
                    optimizer=opt, param_keys=keys)
    after = {n: p.detach().clone() for n, p in rt.named_params}
    store.load_adapter(store.get(e0["id"]), model)                    # reset to the shared initial adapter
    assert not all(torch.equal(after[n], p) for n, p in rt.named_params)
    rt.sync_masters(model, opt)
    assert all(torch.equal(rt.cpu_params[n], p) for n, p in rt.named_params) and len(opt.state) == 0
    m = store.get(e1["id"])
    store.load_adapter(m, model)
    store.load_optimizer(m, opt, model, param_keys=keys)
    rt.sync_masters(model, opt, reset_state=False)
    assert all(torch.equal(after[n], p) for n, p in rt.named_params) and len(opt.state) == len(keys)
    with pytest.raises(RuntimeError, match="not created by"):
        rt.v5_optimizer_param_keys(model, torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))]))
    rt.close()


def test_stress_runs_full_steps_and_guards_limits(tiny, tmp_path):
    rt, model, tok, _ = _runtime(tiny, tmp_path)
    enc = _encoded(tok, 12)
    seq = V.stress_sequence(enc, 96)
    st = rt.stress(model, seq, steps=2, lr=1e-3, weight_decay=0.01)
    assert st["passed"] and st["sequence_tokens"] == 96 and len(st["steps"]) == 2
    assert st["steps"][0]["documents"] > 1 and st["eval_loss"] > 0 and rt.opt is None
    opt = rt.v5_make_optimizer(model, 1e-3, 0.0)
    with pytest.raises(RuntimeError, match="recipe limit"):                 # training is capped at max_seq
        rt.v5_train_step(model, opt, list(range(1, 130)), list(range(1, 130)))
    with pytest.raises(RuntimeError, match="recipe limit"):                 # no-grad forwards at max_gen_seq
        rt.v5_eval_loss(model, list(range(1, 130)), list(range(1, 130)))
    rt.minutes_left = lambda: 0.5
    with pytest.raises(RuntimeError, match="time budget"):
        rt.v5_train_step(model, opt, *enc[0])
    rt.close()


def test_runtime_refuses_mismatched_spec_and_foreign_model(tiny, tmp_path):
    with pytest.raises(ValueError):
        V.V5OffloadRuntime(S.LOCKED, device="cpu", vram_stop_fraction=0.95)
    rt, model, tok, _ = _runtime(tiny, tmp_path)
    other = dict(S.LOCKED, revision="x")
    with pytest.raises(RuntimeError, match="locked spec differs"):
        rt.v5_load_tokenizer(other)
    with pytest.raises(RuntimeError, match="GPU-only"):
        rt.v5_load_model(S.LOCKED, 0.0)
    with pytest.raises(RuntimeError, match="not prepared"):
        rt.v5_make_optimizer(_reference(tiny), 1e-3, 0.0)
    rt.close()

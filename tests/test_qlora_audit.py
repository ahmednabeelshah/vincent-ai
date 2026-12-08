"""Phase-6 audit of the Qwen3 (Q)LoRA pipeline on CPU with a tiny random Qwen3 + peft (no downloads, no GPU).

Numerics (codec masking/EOS/truncation/padding, accumulation, bf16, LR, clipping, DPO reference), checkpoint recovery
(RNG, integrity, SIGTERM, config hash, GRPO resume, Databricks retries), adapter merge/export/serve, contamination
guard on the training path, lock file + config hash lineage.
"""
import copy
import json
import os
import random
import signal
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("transformers")
pytest.importorskip("peft")
from helpers import make_tiny_hf  # noqa: E402

from vincent.datafactory import train_guard  # noqa: E402
from vincent.training import algos, jobs, lockfile, tasks  # noqa: E402
from vincent.training import staged_qlora as SQ  # noqa: E402
from vincent.training.checkpoint import CheckpointError, merge_lora_hf, verify, vllm_serving  # noqa: E402
from vincent.training.hf import HFCodec, HFTrainConfig, SequenceTooLong, load_model  # noqa: E402
from vincent.training.tinylm import seq_logprob  # noqa: E402
from vincent.training.trainer import ConfigMismatch, Trainer, TrainerConfig, lr_at  # noqa: E402

torch.set_num_threads(1)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return make_tiny_hf(tmp_path_factory.mktemp("tiny_qwen_audit"))


def _cfg(path, dropout=0.0, r=8):
    return HFTrainConfig(base_model=path, spec="Qwen3-0.6B", method="lora", lora_r=r, lora_alpha=2 * r, lora_dropout=dropout,
                         max_len=64, grad_ckpt=False, precision="fp32", attn_impl="eager")


def _model(tiny, seed=0, **kw):
    torch.manual_seed(seed)
    return load_model(_cfg(tiny, **kw), device_map=None)


def _randomize_lora(model, seed=1, scale=0.05):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator=g) * scale)


# ================================================================== 1. numerics: codec
def test_sft_labels_mask_prompt_and_pad_and_loss_matches_manual(tiny):
    m, tok = _model(tiny)
    codec = HFCodec(tok, 64, chat=True)
    pairs = [("1+2=", "3"), ("hello world this is", "12+15=27")]
    ids, mask = codec.collate(pairs)
    for r, (p, c) in enumerate(pairs):
        pl = len(codec._prompt_ids(p))
        cl = len(tok(c, add_special_tokens=False)["input_ids"]) + 1
        assert mask[r, :pl].sum() == 0 and mask[r, pl:pl + cl].sum() == cl and mask[r, pl + cl:].sum() == 0
        assert ids[r, pl + cl - 1] == tok.eos_token_id and (ids[r, pl + cl:] == tok.pad_token_id).all()   # right padding
    loss, _ = algos.sft_loss(m, ids, mask)
    logits = m(ids)[:, :-1]
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="none").view(ids.shape[0], -1)
    labels = torch.where(mask[:, 1:] > 0, ids[:, 1:], torch.full_like(ids[:, 1:], -100))     # HF convention
    ref = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100)
    assert torch.allclose(loss, ref, atol=1e-6) and torch.allclose(loss, (ce * mask[:, 1:]).sum() / mask[:, 1:].sum(), atol=1e-6)


def test_right_padding_does_not_change_a_rows_loss(tiny):
    m, tok = _model(tiny)
    m.eval()
    codec = HFCodec(tok, 64, chat=False)
    short = [("1+2=", "3")]
    alone = seq_logprob(m, *codec.collate(short))
    batched = seq_logprob(m, *codec.collate(short + [("hello world this is a tiny tokenizer", "1+1=2 hello")]))
    assert torch.allclose(alone[0], batched[0], atol=1e-5)


def test_eos_appended_exactly_once(tiny):
    _, tok = _model(tiny)
    codec = HFCodec(tok, 64, chat=True)
    ids, mask = codec.collate([("1+2=", "3"), ("1+2=", "3" + tok.eos_token), ("1+2=", "3" + tok.eos_token * 2)])
    n_eos = [int(((ids[r] == tok.eos_token_id) & (mask[r] > 0)).sum()) for r in range(3)]
    assert n_eos == [1, 1, 1]
    assert torch.equal(ids[0], ids[1]) and torch.equal(mask[0], mask[2])


def test_no_double_bos_with_bos_in_chat_template(tiny):
    _, tok = _model(tiny)
    tok = copy.deepcopy(tok)
    tok.add_special_tokens({"bos_token": "<s>"})
    tok.chat_template = "{{ bos_token }}" + tok.chat_template
    codec = HFCodec(tok, 64, chat=True)
    pi = codec._prompt_ids("1+2=")
    assert pi.count(tok.bos_token_id) == 1 and pi[0] == tok.bos_token_id
    ids, _ = codec.collate([("1+2=", "3")])
    assert int((ids[0] == tok.bos_token_id).sum()) == 1


def test_truncation_never_silently_drops_the_answer(tiny):
    _, tok = _model(tiny)
    long_prompt = "hello world this is a tiny tokenizer " * 6
    codec = HFCodec(tok, 24, chat=False)
    with pytest.raises(SequenceTooLong):
        codec.collate([(long_prompt, "3")])                 # before the fix: all-zero mask, trained on nothing silently
    kept, dropped = codec.filter_pairs([("1+2=", "3"), (long_prompt, "3")])
    assert kept == [("1+2=", "3")] and dropped == [1]
    tp = HFCodec(tok, 24, chat=False, overflow="truncate_prompt")
    ids, mask = tp.collate([(long_prompt, "12+15=27")])
    cl = len(tok("12+15=27", add_special_tokens=False)["input_ids"]) + 1
    assert ids.shape[1] == 24 and mask[0].sum() == cl and ids[0, -1] == tok.eos_token_id
    with pytest.raises(SequenceTooLong):
        tp.collate([("1+2=", "hello world " * 30)])          # the completion alone does not fit: never cut the label


def test_batched_left_padded_generation_equals_single(tiny):
    m, tok = _model(tiny)
    _randomize_lora(m)
    codec = HFCodec(tok, 64, chat=True)
    ps = ["1+2=", "hello world this is a tiny tokenizer 4+5="]
    batched = codec.generate(m, ps, max_new=5)
    single = [codec.generate(m, [p], max_new=5)[0] for p in ps]
    assert batched == single


# ================================================================== 1. numerics: optimisation
def _var_len_batches(codec):
    data = [("1+2=", "3"), ("12+15=", "27 hello world this is"), ("4+4=", "8"), ("hello world", "1+1=2 a tiny tokenizer")]
    return [codec.collate(data[:2]), codec.collate(data[2:])], codec.collate(data)


def test_grad_accumulation_token_weighted_equals_full_batch(tiny):
    _, tok = _model(tiny)
    codec = HFCodec(tok, 64, chat=False)
    micro, full = _var_len_batches(codec)
    assert micro[0][1][:, 1:].sum() != micro[1][1][:, 1:].sum()            # unequal target-token counts

    def run(accum, bf, weight_fn=None):
        m, _ = _model(tiny)
        _randomize_lora(m)
        cfg = TrainerConfig(steps=1, lr=1e-2, warmup=1, accum=accum, grad_clip=0, log_every=1)
        tr = Trainer(m, lambda mm, b: algos.sft_loss(mm, *b), bf, cfg, weight_fn=weight_fn)
        grads = []
        tr.opt.step = lambda *a, **k: grads.extend(p.grad.detach().clone() for p in tr.params)   # gradient fed to AdamW
        tr.train()
        return torch.cat([g.flatten() for g in grads])
    big = run(1, lambda s: full)
    w = run(2, lambda s: micro[s % 2], weight_fn=lambda b: float(b[1][:, 1:].sum()))
    plain = run(2, lambda s: micro[s % 2])
    assert torch.allclose(big, w, rtol=1e-4, atol=1e-7)
    assert (big - plain).norm() > 1e-2 * big.norm()                  # plain 1/k averaging is biased here


def test_bf16_autocast_loss_close_to_fp32(tiny):
    m, tok = _model(tiny)
    _randomize_lora(m)
    ids, mask = HFCodec(tok, 64, chat=False).collate([("1+2=", "3"), ("12+15=", "27")])
    l32 = algos.sft_loss(m, ids, mask)[0]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        l16 = algos.sft_loss(m, ids, mask)[0]
    assert l16.dtype == torch.float32                              # logits upcast before log-softmax
    assert abs(float(l16) - float(l32)) / float(l32) < 0.02


def test_lr_warmup_cosine_and_logged_lr():
    c = TrainerConfig(steps=20, lr=1.0, warmup=4, min_lr_frac=0.1)
    assert [lr_at(s, c) for s in range(4)] == [0.25, 0.5, 0.75, 1.0]
    assert lr_at(4, c) == pytest.approx(1.0) and lr_at(20, c) == pytest.approx(0.1)
    assert all(lr_at(s, c) >= lr_at(s + 1, c) for s in range(4, 25))
    m = torch.nn.Linear(2, 1)
    tr = Trainer(m, lambda mm, b: ((mm(b) ** 2).mean(), {}), lambda s: torch.ones(1, 2), TrainerConfig(steps=6, lr=1.0, warmup=4, log_every=1))
    tr.train()
    assert [h["lr"] for h in tr.history] == [lr_at(s, tr.cfg) for s in range(6)]


def test_grad_clipping_bounds_global_norm_before_step(tiny):
    m, tok = _model(tiny)
    _randomize_lora(m)
    ids, mask = HFCodec(tok, 64, chat=False).collate([("1+2=", "3")])
    tr = Trainer(m, lambda mm, b: (algos.sft_loss(mm, *b)[0] * 1000, {}), lambda s: (ids, mask),
                 TrainerConfig(steps=1, lr=1e-3, warmup=1, grad_clip=0.5, log_every=1))
    seen = []
    orig = tr.opt.step

    def spy(*a, **k):
        seen.append(float(torch.norm(torch.stack([p.grad.norm() for p in tr.params if p.grad is not None]))))
        return orig(*a, **k)
    tr.opt.step = spy
    tr.train()
    assert tr.history[-1]["gnorm"] > 0.5 and seen[0] == pytest.approx(0.5, rel=1e-4)


# ================================================================== 1. numerics: preference / RFT
def test_dpo_reference_is_base_model_and_loss_sign(tiny):
    m, tok = _model(tiny)
    codec = HFCodec(tok, 64, chat=False)
    batch = [("1+2=", "3", "4"), ("2+2=", "4", "5")]
    ref = jobs._AdapterOffRef(m)
    # at init LoRA B == 0: policy == reference -> margin 0 and loss == log 2 exactly
    loss, met = algos.dpo_step_loss(m, ref, batch, beta=0.1, codec=codec)
    assert loss.item() == pytest.approx(torch.log(torch.tensor(2.0)).item(), abs=1e-6) and met["margin"] == pytest.approx(0, abs=1e-6)
    _randomize_lora(m)
    from transformers import AutoModelForCausalLM
    base = AutoModelForCausalLM.from_pretrained(tiny, torch_dtype=torch.float32).eval()
    ids, _ = codec.collate([("1+2=", "3")])
    m.eval()
    with torch.no_grad():
        assert torch.allclose(ref(ids), base(input_ids=ids).logits, atol=1e-5)       # adapter-off == plain base weights
        assert not torch.allclose(m(ids), base(input_ids=ids).logits, atol=1e-4)
    # sign: lowering the margin raises the loss; and minimising it raises chosen relative to rejected
    pc, pr, rc, rr = torch.tensor([-1.0]), torch.tensor([-2.0]), torch.tensor([-1.5]), torch.tensor([-1.5])
    assert algos.dpo_loss(pc, pr, rc, rr)[0] < algos.dpo_loss(pr, pc, rc, rr)[0]
    m.train()
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=0.5)
    ids_c, m_c = codec.collate([(p, c) for p, c, _ in batch])
    ids_r, m_r = codec.collate([(p, r) for p, _, r in batch])
    with torch.no_grad():
        before = (seq_logprob(m, ids_c, m_c) - seq_logprob(m, ids_r, m_r)).mean()
    for _ in range(5):
        loss, _ = algos.dpo_step_loss(m, ref, batch, beta=0.5, codec=codec)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        after = (seq_logprob(m, ids_c, m_c) - seq_logprob(m, ids_r, m_r)).mean()
    assert after > before


class _StubCodec:
    """generate returns fixed samples; collate delegates (lets RFT filtering be tested exactly)."""

    def __init__(self, samples):
        self.samples = samples

    def generate(self, model, prompts, max_new, temperature, n, gen=None):
        return [self.samples[p][:n] for p in prompts]


def test_rft_filtering_keeps_shortest_verified_and_drops_unsolved():
    samples = {"1+2=": ["4", "3 ", "3", "03"], "2+2=": ["5", "6", "7", "8"], "3+3=": ["6", "6", "x", "06"]}
    verify = lambda p, c: c.strip() == str(eval(p[:-1]))      # noqa: E731
    kept = algos.rejection_sample(None, list(samples), verify, n=4, codec=_StubCodec(samples))
    assert kept == [("1+2=", "3"), ("3+3=", "6")]


# ================================================================== 2. checkpoint recovery
def _sft_trainer(tiny, d, steps=8, dropout=0.3, lineage=None, **cfgkw):
    m, tok = _model(tiny, dropout=dropout)
    _randomize_lora(m)
    codec = HFCodec(tok, 64, chat=False)
    data = tasks.make("+", 64, 0, hi=9)
    bf = lambda s: codec.collate(random.Random(s).sample(data, 8))       # noqa: E731
    cfg = TrainerConfig(**{**dict(steps=steps, lr=3e-3, warmup=2, ckpt_every=2, log_every=1, keep_last=3), **cfgkw})
    return Trainer(m, lambda mm, b: algos.sft_loss(mm, *b), bf, cfg, d, lineage=lineage or {"run": "audit"})


def test_resume_after_sigterm_reproduces_losses_bitwise_with_dropout(tiny, tmp_path):
    full = _sft_trainer(tiny, tmp_path / "full")
    full.train()
    ref_losses = [h["loss"] for h in full.history if "loss" in h]
    tr = _sft_trainer(tiny, tmp_path / "pre")
    orig = tr.batch_fn

    def bf(s):                                  # pre-emption notice arrives in the middle of step 3
        if s == 3:
            os.kill(os.getpid(), signal.SIGTERM)
        return orig(s)
    tr.batch_fn = bf
    old = signal.getsignal(signal.SIGTERM)
    try:
        out = tr.train()
    finally:
        signal.signal(signal.SIGTERM, old)
    assert out["step"] == 4 and (tmp_path / "pre" / "step_00000004.pt").exists()     # SIGTERM -> emergency save
    torch.manual_seed(12345)                    # a restarted process has unrelated RNG state
    random.seed(999)
    tr2 = _sft_trainer(tiny, tmp_path / "pre")
    tr2.train()
    resumed = [h["loss"] for h in tr2.history if "loss" in h]
    assert resumed == ref_losses                # bitwise: RNG (LoRA dropout) + optimizer + data position restored
    sd_a = {k: v for k, v in full.model.state_dict().items() if "lora_" in k}
    sd_b = {k: v for k, v in tr2.model.state_dict().items() if "lora_" in k}
    assert all(torch.equal(sd_a[k], sd_b[k]) for k in sd_a)
    ck = torch.load(tmp_path / "pre" / "step_00000008.pt", weights_only=True)
    assert ck["data_position"] == 8 and ck["config_hash"] == tr2.config_hash and ck["lineage"] == {"run": "audit"}


def test_bitflipped_newest_checkpoint_falls_back_to_previous(tiny, tmp_path):
    tr = _sft_trainer(tiny, tmp_path, steps=6)
    tr.train()
    p = tmp_path / "step_00000006.pt"
    b = bytearray(p.read_bytes())
    b[len(b) // 2] ^= 0xFF                      # still a loadable zip in many cases; only the hash can tell
    p.write_bytes(bytes(b))
    (tmp_path / ".step_00000008.tmp").write_bytes(b"partial")       # an interrupted write leaves only a tmp file
    tr2 = _sft_trainer(tiny, tmp_path, steps=6)
    assert tr2.resume() and tr2.step == 4


def test_resume_refuses_a_different_config(tiny, tmp_path):
    _sft_trainer(tiny, tmp_path, steps=4).train()
    with pytest.raises(ConfigMismatch):
        _sft_trainer(tiny, tmp_path, steps=4, lr=1e-3).resume()
    with pytest.raises(ConfigMismatch):
        _sft_trainer(tiny, tmp_path, steps=4, lineage={"run": "other-data"}).resume()


def test_staged_grpo_resume_matches_uninterrupted(tmp_path):
    from vincent.training.algolab.core import fresh
    from vincent.training.tinylm import DEFAULT_CODEC
    gold, prompts = tasks.make("+", 64, 0, hi=9), [p for p, _ in tasks.make("+", 12, 1, hi=9)]
    cfg = {"student": "s", "seed": 0, "stages": {"grpo": {"iters": 6, "lr": 1e-4, "beta": 0.05, "P": 2, "G": 2, "max_new": 4,
                                                          "band": (0.0, 1.0), "ckpt_every": 2, "refilter_every": 4}}}
    gates = {"all_pass": True}
    a = fresh(0)
    torch.manual_seed(0)
    SQ.run_staged(cfg, a, DEFAULT_CODEC, gold, prompts, tasks.correct, lambda m: {"acc": 0.5}, tmp_path / "a", gates, dry_run=False)
    b = fresh(0)
    torch.manual_seed(0)
    with pytest.raises(KeyboardInterrupt):
        SQ.run_staged(cfg, b, DEFAULT_CODEC, gold, prompts, tasks.correct, lambda m: {"acc": 0.5}, tmp_path / "b", gates,
                      dry_run=False, _stop_after={"grpo": 3})
    torch.manual_seed(777)
    rep = SQ.run_staged(cfg, fresh(0), DEFAULT_CODEC, gold, prompts, tasks.correct, lambda m: {"acc": 0.5}, tmp_path / "b", gates,
                        dry_run=False)
    assert rep["stages"]["grpo"]["resumed_from"] == 2
    sa, sb = SQ.Checkpointer(tmp_path / "a").latest("grpo"), SQ.Checkpointer(tmp_path / "b").latest("grpo")
    assert sa["step"] == sb["step"] == 6
    assert all(torch.equal(sa["trainable"][k], sb["trainable"][k]) for k in sa["trainable"])


def test_staged_restart_is_idempotent_and_refuses_changed_config(tmp_path):
    from vincent.training.algolab.core import fresh
    from vincent.training.tinylm import DEFAULT_CODEC
    gold, prompts = tasks.make("+", 32, 0, hi=9), [p for p, _ in tasks.make("+", 8, 1, hi=9)]
    cfg = {"student": "s", "seed": 0, "stages": {"sft": {"steps": 2, "lr": 1e-3, "bs": 8, "ckpt_every": 1}}}
    run = lambda c: SQ.run_staged(c, fresh(0), DEFAULT_CODEC, gold, prompts, tasks.correct, lambda m: {"acc": 0.5},  # noqa: E731
                                  tmp_path, {"all_pass": True}, dry_run=False)
    r1 = run(cfg)
    assert r1["config_hash"] and r1["environment"]["sha256"]
    assert "skipped" in run(cfg)["stages"]["sft"]                    # a Databricks retry of a finished task is a no-op
    changed = {**cfg, "stages": {"sft": {**cfg["stages"]["sft"], "lr": 5e-3}}}
    with pytest.raises(ConfigMismatch):
        run(changed)


def test_databricks_job_retry_policy():
    cfg = {"stages": {"sft": {}, "rft": {}, "grpo": {}}}
    j = SQ.databricks_job(cfg)
    assert j["max_concurrent_runs"] == 1                             # no two runs writing the same checkpoint dir
    for t in j["tasks"]:
        assert t["max_retries"] >= 1 and t["retry_on_timeout"] is True and t["min_retry_interval_millis"] >= 60000
        assert 0 < t["timeout_seconds"] <= j["timeout_seconds"]
        assert t["notebook_task"]["base_parameters"]["DRY_RUN"] == "true"


# ================================================================== 3. merge + export + serve
def _trained_adapter(tiny, out, r=8):
    m, tok = _model(tiny, r=r)
    _randomize_lora(m, scale=0.2)
    m.hf.save_pretrained(out)
    return m, tok


def test_merged_logits_equal_adapter_logits_and_manifest(tiny, tmp_path):
    m, tok = _trained_adapter(tiny, tmp_path / "adapter")
    sha = merge_lora_hf(Path(tiny), tmp_path / "adapter", tmp_path / "merged", {"note": "audit"})
    from transformers import AutoModelForCausalLM
    merged = AutoModelForCausalLM.from_pretrained(str(tmp_path / "merged"), torch_dtype=torch.float32).eval()
    m.eval()
    ids, _ = HFCodec(tok, 64, chat=True).collate([("1+2=", "3"), ("hello world", "1+1=2")])
    with torch.no_grad():
        a, b = m(ids), merged(input_ids=ids).logits
    assert torch.allclose(a, b, atol=1e-4) and not any("lora" in k for k in merged.state_dict())
    man = verify(tmp_path / "merged", sha, "hf")
    assert any(k.endswith(".safetensors") for k in man["files"]) and man["config"]["lora"]["r"] == 8
    assert set(man["training"]["adapter_files"]) >= {"adapter_config.json", "adapter_model.safetensors"}
    st = next((tmp_path / "merged").glob("*.safetensors"))
    data = bytearray(st.read_bytes())
    data[-1] ^= 1
    st.write_bytes(bytes(data))
    with pytest.raises(CheckpointError):
        verify(tmp_path / "merged", sha)


def test_merged_export_serves_through_transformers_backend(tiny, tmp_path):
    _trained_adapter(tiny, tmp_path / "adapter")
    merge_lora_hf(Path(tiny), tmp_path / "adapter", tmp_path / "merged")
    from vincent.serve.backends import TransformersBackend
    be = TransformersBackend(str(tmp_path / "merged"), device="cpu")
    out = be.generate([{"role": "user", "content": "1+2="}], max_tokens=4, temperature=0)
    assert isinstance(out, dict) and isinstance(out.get("text", out.get("content", "")), str)


def test_vllm_lora_config_consistent_with_adapter(tiny, tmp_path):
    _trained_adapter(tiny, tmp_path / "a64", r=64)
    cmd = vllm_serving(tiny, "vincent", adapter_dir=str(tmp_path / "a64"))["command"]
    assert cmd[cmd.index("--max-lora-rank") + 1] == "64"            # vLLM default 16 would reject an r=64 adapter
    assert f"vincent-lora={tmp_path / 'a64'}" in cmd
    cmd = vllm_serving(tiny, "vincent", adapter_dir="/remote/adapter", lora_rank=12)["command"]
    assert cmd[cmd.index("--max-lora-rank") + 1] == "16"
    with pytest.raises(CheckpointError):
        vllm_serving(tiny, "vincent", adapter_dir=str(tmp_path / "missing"))
    with pytest.raises(CheckpointError):
        vllm_serving(tiny, "vincent", adapter_dir="/x", lora_rank=1024)
    import yaml
    cfg = yaml.safe_load((Path(__file__).resolve().parent.parent / "configs/staged_qlora_rtxpro6000.yaml").read_text())
    cmd = vllm_serving("/m", "v", adapter_dir="/a", lora_rank=cfg["lora_r"])["command"]
    assert int(cmd[cmd.index("--max-lora-rank") + 1]) >= cfg["lora_r"]


# ================================================================== 4. contamination guard on the training path
def _eval_text():
    return train_guard.reference_texts(reasoning=True)[3][1]


def test_guard_refuses_rows_matching_eval_sets():
    clean = [{"prompt": "1+2=", "response": "3"}]
    assert train_guard.guard_training_rows(clean)["clean"]
    with pytest.raises(train_guard.ContaminationError):
        train_guard.guard_training_rows(clean + [{"prompt": "Solve this: " + _eval_text(), "response": "ok"}])
    with pytest.raises(train_guard.ContaminationError):
        train_guard.guard_training_rows(clean, holdout=[{"prompt": "1+2="}])


def test_run_staged_refuses_contaminated_gold_before_any_step(tmp_path):
    from vincent.training.algolab.core import fresh
    from vincent.training.tinylm import DEFAULT_CODEC
    m = fresh(0)
    w0 = {k: v.clone() for k, v in m.state_dict().items()}
    cfg = {"student": "s", "seed": 0, "stages": {"sft": {"steps": 2, "lr": 1e-3, "bs": 4, "ckpt_every": 1}}}
    gold = tasks.make("+", 8, 0, hi=9) + [(_eval_text(), "answer")]
    with pytest.raises(train_guard.ContaminationError):
        SQ.run_staged(cfg, m, DEFAULT_CODEC, gold, ["1+2="], tasks.correct, lambda m: {"acc": 0.5}, tmp_path,
                      {"all_pass": True}, dry_run=False)
    with pytest.raises(train_guard.ContaminationError):
        SQ.run_staged(cfg, m, DEFAULT_CODEC, gold[:8], ["1+2="], tasks.correct, lambda m: {"acc": 0.5}, tmp_path,
                      {"all_pass": True}, dry_run=False, holdout_rows=[{"prompt": gold[0][0]}])
    assert all(torch.equal(w0[k], v) for k, v in m.state_dict().items()) and not list(tmp_path.iterdir())


@pytest.mark.parametrize("job,row", [("run_sft", {"response": "ok"}), ("run_dpo", {"chosen": "a", "rejected": "b"}),
                                     ("run_grpo", {"verifier": "exact", "gold": "x"})])
def test_jobs_refuse_contaminated_rows_before_loading_weights(tmp_path, monkeypatch, job, row):
    data = tmp_path / "train.jsonl"
    data.write_text(json.dumps({"prompt": "1+2=", **row}) + "\n" + json.dumps({"prompt": _eval_text(), **row}) + "\n")
    monkeypatch.setattr(jobs, "_gate", lambda cfg, enforce=True: {"blocked": []})
    monkeypatch.setattr(jobs, "_plan", lambda cfg: {})
    monkeypatch.setattr(jobs, "load_model", lambda *a, **k: pytest.fail("weights loaded before the contamination guard"))
    with pytest.raises(train_guard.ContaminationError):
        getattr(jobs, job)({"model": {"base_model": "x"}, "data": str(data), "out_dir": str(tmp_path / "o")}, dry_run=False)


# ================================================================== 5. reproducible configs
def test_lock_template_fails_closed_and_roundtrip():
    root = Path(__file__).resolve().parent.parent
    tmpl = (root / "requirements-gpu-train.lock").read_text()
    rep = lockfile.check(tmpl)
    assert not rep["ok"] and set(rep["unpinned"]) >= {"torch", "bitsandbytes", "transformers", "peft"}
    floors = {l.split(">=")[0].split("#")[0].strip().lower() for l in (root / "requirements-gpu-train.txt").read_text().splitlines()
              if l.strip() and not l.startswith("#")}
    assert floors <= set(lockfile.parse(tmpl))                        # every training requirement has a lock line
    pins = lockfile.freeze(["torch", "transformers", "peft"])
    text = lockfile.render(pins)
    assert lockfile.check(text)["ok"] and lockfile.parse(text) == pins
    bad = lockfile.check(text, installed={**pins, "torch": "0.0.1"})
    assert not bad["ok"] and "torch" in bad["mismatch"]
    with pytest.raises(ValueError):
        lockfile.parse("torch>=2.0\n")                                 # ranges are not a lock
    fp = lockfile.fingerprint(pins)
    assert fp["sha256"] == lockfile.fingerprint(pins)["sha256"] and fp["packages"]["torch"] == pins["torch"]

"""vincent.quant.training: locked A10G 32B rank-64 spec, training-quality controls, persistent adapter checkpoints,
long-context harness, reproducible plan and the V6 notebook. CPU only, tiny random-init Qwen3 + peft, no downloads."""
import copy
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

pytest.importorskip("transformers")
pytest.importorskip("peft")
from helpers import make_tiny_hf  # noqa: E402

from vincent.quant.training import a10g_offload_spec as S  # noqa: E402
from vincent.quant.training import adapter_store as AS  # noqa: E402
from vincent.quant.training import data as D  # noqa: E402
from vincent.quant.training import long_context as LC  # noqa: E402
from vincent.quant.training import manifest as MF  # noqa: E402
from vincent.quant.training import quality as Q  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
V5 = ROOT / "runs/gpu_smoke/quant_32b_a10_v5_all_20261209.json"
NB = ROOT / "notebooks/vincent_quant_32b_a10_v6_quality.ipynb"
TINY_ARCH = {"layers": 2, "hidden": 32, "intermediate": 64, "heads": 2, "kv_heads": 1, "head_dim": 16, "vocab": 0}
torch.set_num_threads(2)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return make_tiny_hf(tmp_path_factory.mktemp("tiny_quant"))


def _peft(path, dropout=0.0, seed=0, rank=4, targets="all-linear", max_pos=None):
    from peft import get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    kw = {"max_position_embeddings": max_pos} if max_pos else {}
    torch.manual_seed(seed)
    base = AutoModelForCausalLM.from_pretrained(path, attn_implementation="eager", **kw)
    model = get_peft_model(base, Q.lora_config(rank=rank, alpha=2 * rank, dropout=dropout, target_modules=targets))
    with torch.no_grad():   # non-zero B so the adapter changes logits
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.05, generator=torch.Generator().manual_seed(abs(hash(n)) % 2 ** 31))
    return model, AutoTokenizer.from_pretrained(path)


def _chat(i, fam="net_return", extra=""):
    a, b = (i * 7) % 29, (i * 3) % 23
    return {"id": f"r{i}", "family": fam, "difficulty": i % 5,
            "messages": [{"role": "user", "content": f"{a}+{b}=" + extra},
                         {"role": "assistant", "content": f"{a + b}"}]}


def _rows(n=24):
    fams = ["net_return", "funding", "risk_sizing"]
    return [_chat(i, fams[i % 3]) for i in range(n)]


# ================================================================== 1. locked spec
def test_locked_spec_matches_yaml_v5_evidence_and_arithmetic():
    spec = S.load_spec()
    assert spec["locked"] == S.LOCKED
    lk, a = S.LOCKED, S.LOCKED["architecture"]
    assert S.expected_lora_parameters(a, 64) == lk["lora"]["trainable_parameters"] == 536_870_912
    assert lk["lora"]["target_count"] == 7 * a["layers"] == 448 and lk["lora"]["alpha"] == 128
    assert lk["offload"]["frozen_endpoint_parameters"] == 2 * a["vocab"] * a["hidden"] == 1_555_824_640
    assert lk["offload"]["endpoint_file_bytes"] == 4 * a["vocab"] * a["hidden"]
    assert lk["offload"]["endpoint_write_chunk_bytes"] == 2 * 2 ** 20
    v5 = json.loads(V5.read_text())
    assert (v5["rank"], v5["target_modules"], v5["trainable_parameters"], v5["revision"]) == (
        64, 448, lk["lora"]["trainable_parameters"], lk["revision"])
    assert v5["optimizer"]["device"] == lk["offload"]["optimizer_device"] and v5["optimizer"]["micro_batch"] == 1
    v3 = json.loads((ROOT / "runs/gpu_smoke/quant_32b_a10_disk_v3_adapter_pass.json").read_text())
    assert all(f["bytes"] == lk["offload"]["endpoint_file_bytes"] for f in v3["frozen_endpoint_files"])
    assert spec["measured_v5"]["peak_training_reserved_gib"] == v5["peak_training_reserved_gib"]
    sizes = S.checkpoint_sizes()
    assert sizes["adapter_fp32_bytes"] == 2_147_483_648 <= v5["checkpoint"]["bytes"]
    assert sizes["optimizer_state_bytes"] == 4_294_967_296


def test_yaml_drift_is_detected(tmp_path):
    data = yaml.safe_load(S.SPEC_YAML.read_text())
    data["locked"]["lora"]["rank"] = 32
    p = tmp_path / "drift.yaml"
    p.write_text(yaml.safe_dump(data))
    with pytest.raises(S.SpecDrift, match="lora.rank"):
        S.load_spec(p)


def test_default_run_config_is_accepted_with_warnings():
    rep = S.validate_run_config(S.default_run_config())
    assert rep["ok"] and rep["spec_sha256"] == S.LOCKED_SHA256
    assert any("lora_dropout" in w for w in rep["warnings"])
    assert any("1e-4" in w for w in S.validate_run_config(S.default_run_config(lr=1e-4))["warnings"])


def _set(cfg, path, value):
    d = cfg
    for k in path[:-1]:
        d = d[k]
    if value is _DEL:
        del d[path[-1]]
    else:
        d[path[-1]] = value


_DEL = object()
REFUSED = [
    (("locked", "lora", "rank"), 16, "lora.rank"),
    (("locked", "lora", "rank"), 128, "lora.rank"),
    (("locked", "lora", "alpha"), 64, "lora.alpha"),
    (("locked", "lora", "target_modules"), ["q_proj", "v_proj"], "target_modules"),
    (("locked", "lora", "target_count"), 224, "target_count"),
    (("locked", "lora", "trainable_parameters"), 268435456, "trainable_parameters"),
    (("locked", "lora", "adapter_dtype"), "bfloat16", "adapter_dtype"),
    (("locked", "quantization", "quant_type"), "fp4", "quant_type"),
    (("locked", "quantization", "compute_dtype"), "float16", "compute_dtype"),
    (("locked", "quantization", "double_quant"), False, "double_quant"),
    (("locked", "revision"), "main", "revision"),
    (("locked", "offload", "endpoint_storage"), "host_ram_fp32", "endpoint_storage"),
    (("locked", "offload", "optimizer_device"), "cuda", "optimizer_device"),
    (("locked", "offload", "optimizer"), "paged_adamw_8bit", "offload.optimizer"),
    (("locked", "offload", "gradient_offload"), "none", "gradient_offload"),
    (("locked", "offload", "endpoint_write_chunk_bytes"), 64 * 2 ** 20, "looser"),
    (("locked", "memory_guards", "vram_stop_fraction"), 0.95, "looser"),
    (("locked", "batching", "micro_batch"), 2, "micro_batch"),
    (("locked", "gradient_checkpointing"), False, "gradient_checkpointing"),
    (("locked", "lora", "rank"), _DEL, "missing"),
    (("locked", "lora", "use_dora"), True, "unknown locked override"),
    (("training", "lora_r"), 16, "shadows"),
    (("training", "optimizer"), "adamw_8bit", "shadows"),
    (("training", "curriculum", "dtype"), "float16", "shadows"),
    (("training", "seq_len"), 512, "below the validated"),
    (("training", "seq_len"), 2048, "long_context_validation"),
    (("spec_version",), "v4", "spec_version"),
]


@pytest.mark.parametrize("path,value,msg", REFUSED, ids=lambda x: str(x)[:40])
def test_validator_refuses_architecture_changes(path, value, msg):
    cfg = S.default_run_config()
    _set(cfg, path, value)
    with pytest.raises(S.SpecViolation) as e:
        S.validate_run_config(cfg)
    assert any(msg in v for v in e.value.violations), e.value.violations


def test_validator_accepts_only_stricter_guards_and_ladder_long_context():
    cfg = S.default_run_config()
    cfg["locked"]["memory_guards"]["vram_stop_fraction"] = 0.85
    cfg["locked"]["offload"]["endpoint_write_chunk_bytes"] = 2 ** 20
    assert S.validate_run_config(cfg)["ok"]
    cfg = S.default_run_config(seq_len=2048, long_context_validation=True)
    assert any("UNVALIDATED" in w for w in S.validate_run_config(cfg)["warnings"])
    with pytest.raises(S.SpecViolation, match="ladder"):
        S.validate_run_config(S.default_run_config(seq_len=3000, long_context_validation=True))
    cfg = S.default_run_config()
    cfg["locked"]["lora"]["rank"] = 64.0          # same value, different type: still refused (no coercion)
    with pytest.raises(S.SpecViolation):
        S.validate_run_config(cfg)


def test_validate_peft_model_counts_targets(tiny):
    arch = {**TINY_ARCH}
    m, _ = _peft(tiny)
    c = S.validate_peft_model(m, arch=arch, rank=4, alpha=8)
    assert c["targets"] == 14 and c["trainable_parameters"] == S.expected_lora_parameters(arch, 4)
    sub, _ = _peft(tiny, targets=["q_proj", "v_proj"])
    with pytest.raises(S.SpecViolation, match="all-linear"):
        S.validate_peft_model(sub, arch=arch, rank=4, alpha=8)
    with pytest.raises(S.SpecViolation, match="r/alpha"):
        S.validate_peft_model(m, arch=arch, rank=4, alpha=16)


# ================================================================== 2. data, splits, curriculum
def test_encode_chat_assistant_only_multi_turn(tiny):
    _, tok = _peft(tiny)
    msgs = [{"role": "system", "content": "be exact"}, {"role": "user", "content": "1+2="},
            {"role": "assistant", "content": "3"}, {"role": "user", "content": "4+5="},
            {"role": "assistant", "content": "9"}]
    ids, labels = D.encode_chat(tok, msgs)
    trained = [i for i, l in zip(ids, labels) if l != D.IGNORE]
    assert all(l in (D.IGNORE, i) for i, l in zip(ids, labels))
    text = tok.decode(trained)
    assert text.replace("\n", "").replace("<eos>", "") == "39"          # only the two answers (+ turn end, EOS)
    assert ids[-1] == tok.eos_token_id and labels[-1] == tok.eos_token_id
    full = tok.apply_chat_template(msgs, tokenize=False)
    assert tok.decode(ids[:-1]) == full                                  # nothing dropped or truncated
    masked = tok.decode([i for i, l in zip(ids, labels) if l == D.IGNORE])
    assert "1+2=" in masked and "be exact" in masked and "assistant:" in masked
    row = D.to_row(ids, labels)
    assert sum(row[1]) == len(trained)
    with pytest.raises(D.SequenceTooLong):
        D.encode_chat(tok, msgs, max_len=5)
    with pytest.raises(D.ChatFormatError):
        D.encode_chat(tok, [{"role": "user", "content": "x"}])


def test_encode_chat_refuses_prefix_unstable_template(tiny):
    _, tok = _peft(tiny)
    tok = copy.deepcopy(tok)
    tok.chat_template = ("{{ messages|length }}|{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}"
                         "{% if add_generation_prompt %}assistant: {% endif %}")
    with pytest.raises(D.ChatTemplateMismatch):
        D.encode_chat(tok, [{"role": "user", "content": "1+2="}, {"role": "assistant", "content": "3"}])


def test_splits_are_disjoint_stratified_and_deterministic():
    rows = _rows(60) + [{**_chat(3, "net_return"), "id": "dup-of-r3"}]       # same prompt as r3
    sp = D.make_splits(rows, 0.2, 0.2, seed=1)
    assert sum(len(v) for v in sp.values()) == len(rows)
    D.assert_disjoint(sp)
    where = {r["id"]: k for k, v in sp.items() for r in v}
    assert where["r3"] == where["dup-of-r3"]
    for k in ("validation", "test"):
        assert {r["family"] for r in sp[k]} == {"net_return", "funding", "risk_sizing"}
    again = D.make_splits(list(reversed(rows)), 0.2, 0.2, seed=1)
    assert {k: [r["id"] for r in v] for k, v in again.items()} == {k: [r["id"] for r in v] for k, v in sp.items()}
    assert D.make_splits(rows, 0.2, 0.2, seed=2) != sp
    pinned = D.make_splits([{**_chat(0), "split": "test"}] + _rows(9)[1:], 0.2, 0.2)
    assert "r0" in {r["id"] for r in pinned["test"]}
    with pytest.raises(ValueError, match="share"):
        D.SplitGuard(_rows(4), _rows(4)[:1], [])


def test_split_guard_records_test_access_in_selection_log(tmp_path):
    sp = D.make_splits(_rows(30), 0.2, 0.2)
    g = D.SplitGuard(sp["train"], sp["validation"], sp["test"])
    st = Q.EarlyStopper(patience=2)
    log = Q.SelectionLog(g)
    for step, v in ((0, 1.0), (4, 0.8), (8, 0.85), (12, 0.9)):
        log.consider(step, v, {"id": f"c{step}"})
        st.update(step, v, f"c{step}")
    out = log.write(tmp_path / "selection_log.json", st)
    disk = json.loads((tmp_path / "selection_log.json").read_text())
    assert disk["split_used_for_selection"] == "validation" and disk["test_accessed"] is False
    assert disk["chosen"]["step"] == 4 and len(disk["checkpoints_considered"]) == 4 and out["stopped_early"]
    _ = g.test                                                  # final evaluation after selection: allowed
    assert log.to_dict(st)["test_accessed"] is False and log.to_dict(st)["test_accesses_after_selection"] == 1
    g2 = D.SplitGuard(sp["train"], sp["validation"], sp["test"])
    _ = g2.test                                                 # peeking before selection is recorded
    log2 = Q.SelectionLog(g2)
    log2.consider(0, 1.0)
    st2 = Q.EarlyStopper()
    st2.update(0, 1.0)
    assert log2.write(tmp_path / "s2.json", st2)["test_accessed"] is True


def test_curriculum_easy_to_hard_family_balanced_with_replay():
    rows = []
    for i in range(36):
        fam = ["a", "b", "c"][i % 3]
        rows.append({"id": f"x{i}", "family": fam, "difficulty": i // 3,
                     "messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": "y"}]})
    order = D.curriculum_order(rows, n_buckets=3, replay_fraction=0.25, seed=5)
    assert {r["id"] for r in order} == {r["id"] for r in rows}
    assert len(order) == 36 + 2 * 3                                   # replay = round(0.25 * 12) per later phase
    first = {}
    for k, r in enumerate(order):
        first.setdefault(r["id"], k)
    by_first = sorted(rows, key=lambda r: first[r["id"]])
    diffs = [r["difficulty"] for r in by_first]
    assert diffs[:12] == sorted(diffs[:12]) or max(diffs[:12]) < min(diffs[12:])   # bucket 1 entirely easier
    assert max(diffs[:12]) < min(diffs[12:24]) and max(diffs[12:24]) < min(diffs[24:])
    phase1 = order[:12]
    assert all(phase1[i]["family"] != phase1[i + 1]["family"] for i in range(11))    # round-robin mixing
    later = order[12:]
    seen_early = {r["id"] for r in phase1}
    assert sum(r["id"] in seen_early for r in later) >= 3                 # replay of earlier buckets
    assert D.curriculum_order(rows, 3, 0.25, seed=5) == order
    assert [r["id"] for r in D.curriculum_order(rows, 3, 0.25, seed=6)] != [r["id"] for r in order]


def test_stratified_subset_is_family_balanced_and_deterministic():
    rows = [_chat(i, ["net_return", "funding", "risk_sizing"][i % 3] if i < 30 else "funding") for i in range(60)]
    a = D.stratified_subset(rows, 12, seed=3, salt="train")
    assert a == D.stratified_subset(rows, 12, seed=3, salt="train") and len({r["id"] for r in a}) == 12
    assert {f: sum(r["family"] == f for r in a) for f in ("net_return", "funding", "risk_sizing")} == \
        {"net_return": 4, "funding": 4, "risk_sizing": 4}
    assert a != D.stratified_subset(rows, 12, seed=4, salt="train")
    assert len(D.stratified_subset(rows, 0, seed=3)) == 60 and len(D.stratified_subset(rows, 999, seed=3)) == 60


def test_selection_log_chooses_by_checkpoint_id_across_an_lr_grid():
    sp = D.make_splits(_rows(30), 0.2, 0.2, seed=4)
    log = Q.SelectionLog(D.SplitGuard(sp["train"], sp["validation"], sp["test"]))
    for lr, losses in ((1e-5, (0.9, 0.8)), (2e-5, (0.7, 0.75))):      # both candidates have steps 2 and 4
        for step, v in zip((2, 4), losses):
            log.consider(step, v, {"id": f"ck-{lr}-{step}"}, lr=lr)
    st = Q.EarlyStopper(patience=3)
    st.update(2, 0.7, "ck-2e-05-2")
    st.update(4, 0.75, "ck-2e-05-4")
    d = log.to_dict(st)
    assert d["chosen"]["checkpoint"]["id"] == "ck-2e-05-2" and d["chosen"]["lr"] == 2e-5


# ================================================================== 3. quality controls
def test_v5_diagnosis_from_report():
    d = Q.diagnose_v5(V5)
    assert d["verdict"].startswith("quality_not_improved")
    assert d["loss_ratio"] == pytest.approx(0.2539126787924033 / 0.09713707778428216)
    assert d["tokens_per_trainable_param"] == pytest.approx(1444 / 536870912)
    text = " ".join(d["findings"])
    assert "constant lr 0.0001 without warmup" in text and "</think>" in text and "already low" in text


def test_lr_schedule_warmup_cosine_and_apply():
    s = Q.LRSchedule.from_fraction(2e-5, 100, 0.1, 0.1)
    assert s.warmup_steps == 10
    lrs = [s.lr_at(i) for i in range(100)]
    assert lrs[0] == pytest.approx(2e-6) and lrs[9] == pytest.approx(2e-5) and lrs[10] == pytest.approx(2e-5)
    assert all(a < b for a, b in zip(lrs[:9], lrs[1:10]))
    assert all(a >= b for a, b in zip(lrs[10:], lrs[11:]))
    assert s.lr_at(100) == pytest.approx(2e-6) and min(lrs) >= 2e-6 - 1e-18
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2))], lr=1.0)
    assert s.apply(opt, 5) == opt.param_groups[0]["lr"] == pytest.approx(1.2e-5)
    assert Q.LR_GRID == (1e-5, 2e-5, 5e-5) and max(Q.LR_GRID) < json.loads(V5.read_text())["optimizer"]["lr"]
    with pytest.raises(ValueError):
        Q.LRSchedule(1e-5, 10, 11)


def test_lr_range_test_on_tiny_model_restores_weights(tiny):
    model, tok = _peft(tiny)
    rows = [D.encode_chat(tok, r["messages"]) for r in _rows(8)]
    params = [p for p in model.parameters() if p.requires_grad]
    before = [p.detach().clone() for p in params]

    def step_loss(i):
        ids, labels = rows[i % len(rows)]
        return model(input_ids=torch.tensor([ids]), labels=torch.tensor([labels])).loss
    rep = Q.lr_range_test(params, step_loss, lambda ps, lr: torch.optim.AdamW(ps, lr=lr), 1e-6, 10.0, steps=30)
    assert all(torch.equal(a, b) for a, b in zip(before, params))
    assert rep["suggested_lr"] is not None and 1e-6 <= rep["suggested_lr"] < 10.0
    assert rep["suggested_lr"] <= rep["lr_at_min_loss"] and len(rep["losses"]) == len(rep["lrs"])
    # divergence detection (least squares with SGD diverges once lr > 2 / largest curvature)
    w = torch.nn.Parameter(torch.zeros(4))
    x = torch.randn(64, 4, generator=torch.Generator().manual_seed(0)) * 3
    y = x @ torch.tensor([1.0, -2.0, 0.5, 3.0])
    rep2 = Q.lr_range_test([w], lambda i: ((x @ w - y) ** 2).mean(), lambda ps, lr: torch.optim.SGD(ps, lr=lr),
                           1e-5, 10.0, steps=40)
    assert rep2["diverged"] and rep2["diverged_at_lr"] < 10.0 and rep2["suggested_lr"] < rep2["diverged_at_lr"]
    assert torch.equal(w.detach(), torch.zeros(4))
    assert Q.pick_from_grid(3e-5) == [1e-5, 2e-5] and Q.pick_from_grid(1e-7) == [1e-5]


def test_early_stopper_patience_min_delta_nonfinite_and_state():
    st = Q.EarlyStopper(patience=2, min_delta=0.01)
    assert not st.update(0, 1.0, "a") and st.best_ref == "a"
    assert not st.update(1, 0.995, "b") and st.best_ref == "a"          # below min_delta: not an improvement
    assert st.update(2, 0.999, "c") and st.stopped and st.best_step == 0
    st2 = Q.EarlyStopper.from_state(json.loads(json.dumps(st.state())))
    assert st2.best_ref == "a" and st2.bad_rounds == 2
    assert Q.EarlyStopper(patience=3).update(0, float("nan"))
    mx = Q.EarlyStopper(patience=1, mode="max")
    mx.update(0, 0.5)
    assert mx.update(1, 0.4) and mx.best == 0.5


def test_small_data_guard_refuses_v5_scale_and_records_override():
    with pytest.raises(Q.SmallDataRefused, match="overfitting"):
        Q.small_data_guard(1444, 536_870_912)
    fe = Q.small_data_guard(1444, 536_870_912, allow_feasibility_only=True)
    assert fe["verdict"] == "feasibility_only" and not fe["quality_claim_allowed"] and fe["refuse_below"] == 53688
    assert Q.small_data_guard(100_000, 536_870_912)["verdict"] == "warn"
    assert Q.small_data_guard(1_000_000, 536_870_912)["verdict"] == "ok"
    w = Q.small_data_guard(1_000_000, 536_870_912, planned_token_passes=5)
    assert w["verdict"] == "warn" and any("epochs" in x for x in w["warnings"])


def test_regularisation_param_groups_and_dropout(tiny):
    model, _ = _peft(tiny, dropout=0.1)
    pc = model.peft_config["default"]
    assert pc.lora_dropout == 0.1 and pc.r == 4 and pc.lora_alpha == 8
    groups = Q.param_groups(model, 0.01)
    assert groups[0]["weight_decay"] == 0.01 and all(p.ndim == 2 for p in groups[0]["params"])
    opt = Q.make_adamw(model, 1e-3, 0.01)
    p = groups[0]["params"][0]
    with torch.no_grad():
        p.fill_(1.0)
    p.grad = torch.zeros_like(p)
    opt.step()
    assert torch.allclose(p, torch.full_like(p, 1 - 1e-3 * 0.01))        # decoupled decay with zero gradient


# ================================================================== 4. persistent adapter checkpoints
def test_streaming_safetensors_writer_bounded_chunks(tmp_path):
    from safetensors.torch import load_file
    g = torch.Generator().manual_seed(0)
    base = torch.randn(40, 30, generator=g)
    tensors = [("a.fp32", torch.randn(17, 13, generator=g)), ("b.bf16", torch.randn(9, 33, generator=g).bfloat16()),
               ("c.noncontig", base.t()), ("d.scalar", torch.tensor(3.0)), ("e.int", torch.arange(7))]
    st = AS.StreamStats()
    info = AS.write_safetensors_streaming(tmp_path / "x.safetensors", tensors, chunk_bytes=64, stats=st)
    back = load_file(str(tmp_path / "x.safetensors"))
    for n, t in tensors:
        assert back[n].dtype == t.dtype and torch.equal(back[n], t), n
    assert st.max_chunk_bytes <= 64 and st.chunks > 50               # bounded, also for the non-contiguous tensor
    assert info["sha256"] == AS._sha_file(tmp_path / "x.safetensors")[0]
    assert info["bytes"] == (tmp_path / "x.safetensors").stat().st_size
    assert AS.plan_shards([5, 5, 5, 20, 1], 10) == [[0, 1], [2], [3], [4]]


def test_resolve_destination_paths():
    assert str(AS.resolve_destination("dbfs:/Volumes/main/quant/ckpt/v6")) == "/Volumes/main/quant/ckpt/v6"
    assert str(AS.resolve_destination("dbfs:/FileStore/vincent")) == "/dbfs/FileStore/vincent"
    assert str(AS.resolve_destination("/Volumes/c/s/v/x")) == "/Volumes/c/s/v/x"
    assert str(AS.resolve_destination("/local/ckpt")) == "/local/ckpt"


def _train_steps(model, opt, rows, start, stop, sched=None):
    model.train()
    for s in range(start, stop):
        if sched:
            sched.apply(opt, s)
        ids, labels = rows[s % len(rows)]
        loss = model(input_ids=torch.tensor([ids]), labels=torch.tensor([labels])).loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()


def test_save_load_roundtrip_sharded_manifest_lineage(tiny, tmp_path):
    from peft import get_peft_model_state_dict
    from safetensors import safe_open

    from vincent.improve.lineage import LineageLedger
    model, tok = _peft(tiny)
    store = AS.AdapterCheckpointStore(tmp_path / "ckpt", shard_bytes=4096, chunk_bytes=256)
    e = store.save(model, step=3, config_hash="c" * 64, dataset_sha256="d" * 64, metrics={"validation_loss": 1.5},
                   spec_sha256=S.LOCKED_SHA256, lineage={"base_model": "tiny"})
    m = store.verify(e["path"])
    assert len(m["adapter"]["shards"]) > 1 and m["adapter"]["parameters"] == sum(
        p.numel() for p in model.parameters() if p.requires_grad)
    stored_keys = set()
    for sh in m["adapter"]["shards"]:
        assert m["files"][sh]["sha256"] == AS._sha_file(Path(e["path"]) / sh)[0]
        with safe_open(str(Path(e["path"]) / sh), framework="pt") as f:
            stored_keys |= set(f.keys())
    assert stored_keys == set(get_peft_model_state_dict(model))           # PEFT-compatible key names
    assert (Path(e["path"]) / "COMMITTED").read_text() == e["manifest_sha256"] and m["config_hash"] == "c" * 64
    assert store.stats.max_chunk_bytes <= 256 and not list((tmp_path / "ckpt").glob(".tmp-*"))
    fresh, _ = _peft(tiny, seed=1)
    x = torch.tensor([[5, 6, 7, 8]])
    assert not torch.allclose(fresh(input_ids=x).logits, model(input_ids=x).logits)
    store.load_adapter(store.latest_valid(), fresh)
    assert torch.equal(fresh(input_ids=x).logits, model(input_ids=x).logits)
    led = LineageLedger()
    row = led.append("candidate", "vincent-quant", "v6-test", evidence_sha256="e" * 64,
                     **AS.AdapterCheckpointStore.lineage_fields(m))
    assert row["manifest_sha256"] == e["manifest_sha256"] and led.verify_chain() == 1


def test_consolidated_export_loads_with_peft(tiny, tmp_path):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    model, _ = _peft(tiny)
    store = AS.AdapterCheckpointStore(tmp_path / "ckpt", shard_bytes=2048, chunk_bytes=128)
    cfg = json.loads(json.dumps(model.peft_config["default"].to_dict(),
                                default=lambda o: sorted(o) if isinstance(o, set) else str(o)))
    e = store.save(model, step=1, config_hash="c" * 64, dataset_sha256="d" * 64, adapter_config=cfg)
    out = store.consolidate_to_peft(store.get(e["id"]), tmp_path / "export")
    loaded = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(tiny, attn_implementation="eager"), str(out))
    x = torch.tensor([[1, 2, 3, 9, 10]])
    model.eval()
    loaded.eval()
    assert torch.allclose(loaded(input_ids=x).logits, model(input_ids=x).logits, atol=1e-6)


def test_resume_with_optimizer_and_rng_is_bit_identical(tiny, tmp_path):
    rows_src = _rows(10)
    total, cut = 8, 3

    def setup(seed=0):
        m, tok = _peft(tiny, dropout=0.2, seed=seed)                   # dropout makes RNG restore matter
        rows = [D.encode_chat(tok, r["messages"]) for r in rows_src]
        opt = Q.make_adamw(m, 5e-3, 0.01)
        return m, opt, rows
    sched = Q.LRSchedule.from_fraction(5e-3, total, 0.25, 0.1)
    ref, ropt, rows = setup()
    torch.manual_seed(123)
    _train_steps(ref, ropt, rows, 0, total, sched)

    a, aopt, rows = setup()
    torch.manual_seed(123)
    _train_steps(a, aopt, rows, 0, cut, sched)
    store = AS.AdapterCheckpointStore(tmp_path / "ckpt", chunk_bytes=512)
    e = store.save(a, step=cut, config_hash="h" * 64, dataset_sha256="d" * 64, optimizer=aopt,
                   trainer_state={"data_position": cut})
    m = store.verify(e["path"])
    assert m["optimizer"]["parameters_with_state"] == sum(1 for p in a.parameters() if p.requires_grad)
    assert m["optimizer"]["state_bytes"] >= 8 * sum(p.numel() for p in a.parameters() if p.requires_grad)
    random.random()
    torch.rand(5)                                                       # disturb RNG: resume must restore it

    b, bopt, rows = setup(seed=99)                                      # different init: everything comes from disk
    ts = store.resume(b, bopt, expect_config_hash="h" * 64)
    assert ts["step"] == cut and ts["data_position"] == cut and ts["checkpoint"]["optimizer_restored"]
    _train_steps(b, bopt, rows, ts["step"], total, sched)
    for (n1, p1), (_, p2) in zip(ref.named_parameters(), b.named_parameters()):
        if p1.requires_grad:
            assert torch.equal(p1, p2), n1
    with pytest.raises(AS.CheckpointCorrupt, match="config_hash"):
        store.resume(b, bopt, expect_config_hash="x" * 64)


def test_corruption_fallback_retention_and_selected_restore(tiny, tmp_path):
    model, _ = _peft(tiny)
    store = AS.AdapterCheckpointStore(tmp_path / "ckpt", keep_last=2, chunk_bytes=1024)
    vals = {1: 0.9, 2: 0.5, 3: 0.7, 4: 0.8, 5: 0.75}
    snaps = {}
    for step, v in vals.items():
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.add_(0.01)
        snaps[step] = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        store.save(model, step=step, config_hash="c" * 64, dataset_sha256="d" * 64, metrics={"validation_loss": v})
    assert [m["step"] for m in store.entries()] == [2, 4, 5]          # best (step 2) + last 2
    newest = store.entries()[-1]                                      # corrupt the newest shard: fall back
    shard = Path(newest["_path"]) / newest["adapter"]["shards"][0]
    raw = bytearray(shard.read_bytes())
    raw[-1] ^= 0xFF
    shard.write_bytes(bytes(raw))
    assert store.latest_valid()["step"] == 4 and store.skipped[-1]["id"] == newest["id"]
    torn = tmp_path / "ckpt" / "ckpt-00000009-deadbeef0000"            # uncommitted (torn) directory: ignored
    torn.mkdir()
    (torn / "manifest.json").write_text("{}")
    assert all(m["step"] != 9 for m in store.entries())
    best = [m for m in store.entries() if m["step"] == 2][0]           # corrupt the best: next best valid is step 4
    (Path(best["_path"]) / "trainer_state.json").write_text("{}")
    assert store.best_valid()["step"] == 4
    fresh, _ = _peft(tiny, seed=3)
    got = store.restore_selected(best["id"], fresh)
    assert got["fallback"] and got["step"] == 4
    for n, p in fresh.named_parameters():
        if p.requires_grad:
            assert torch.equal(p, snaps[4][n])
    store.protected = {store.entries()[0]["id"]}                       # protected ids survive retention
    for step in (6, 7, 8):
        store.save(model, step=step, config_hash="c" * 64, dataset_sha256="d" * 64, metrics={"validation_loss": 1.0})
    assert best["id"] in {m["id"] for m in store.entries()}


def test_early_stopping_restores_best_adapter_end_to_end(tiny, tmp_path):
    model, tok = _peft(tiny)
    sp = D.make_splits(_rows(40), 0.2, 0.2, seed=3)
    guard = D.SplitGuard(sp["train"], sp["validation"], sp["test"])
    enc_train = [D.encode_chat(tok, r["messages"]) for r in D.curriculum_order(guard.train, seed=3)]
    enc_val = [D.encode_chat(tok, r["messages"]) for r in guard.validation]
    opt = Q.make_adamw(model, 0.3, 0.0)                                  # deliberately aggressive
    sched = Q.LRSchedule.from_fraction(0.3, 40, 0.1, 0.1)
    store = AS.AdapterCheckpointStore(tmp_path / "v6", keep_last=1)
    stopper = Q.EarlyStopper(patience=2, min_delta=0.0)
    log = Q.SelectionLog(guard, run={"lr": 0.3})

    def val_loss():
        model.eval()
        with torch.no_grad():
            v = [float(model(input_ids=torch.tensor([i]), labels=torch.tensor([l])).loss) for i, l in enc_val]
        model.train()
        return sum(v) / len(v)
    vl = val_loss()
    e = store.save(model, step=0, config_hash="c" * 64, dataset_sha256=guard.train_sha256, metrics={"validation_loss": vl})
    log.consider(0, vl, {"id": e["id"]})
    stopper.update(0, vl, e["id"])
    store.protected = {stopper.best_ref}
    for step in range(40):
        _train_steps(model, opt, enc_train, step, step + 1, sched)
        if (step + 1) % 4 == 0:
            vl = val_loss()
            e = store.save(model, step=step + 1, config_hash="c" * 64, dataset_sha256=guard.train_sha256,
                           metrics={"validation_loss": vl})
            log.consider(step + 1, vl, {"id": e["id"]})
            halt = stopper.update(step + 1, vl, e["id"])
            store.protected = {stopper.best_ref}
            if halt:
                break
    store.restore_selected(stopper.best_ref, model)
    assert val_loss() == pytest.approx(stopper.best, abs=1e-6)          # the restored adapter IS the selected one
    sel = log.write(tmp_path / "v6" / "selection_log.json", stopper)
    assert sel["test_accessed"] is False and sel["split_used_for_selection"] == "validation"
    assert sel["chosen"]["checkpoint"]["id"] == stopper.best_ref
    assert len(sel["checkpoints_considered"]) >= 2 and sel["validation_sha256"] == guard.validation_sha256
    assert any(m["id"] == stopper.best_ref for m in store.entries())


# ================================================================== 5. long context
def test_memory_projection_is_labelled_estimate_and_monotone():
    ps = [LC.memory_projection(s) for s in LC.LADDER]
    assert all(p["ESTIMATE"] for p in ps)
    hi = [p["gpu"]["high"]["reserved_gib"] for p in ps]
    lo = [p["gpu"]["low"]["reserved_gib"] for p in ps]
    assert hi == sorted(hi) and lo == sorted(lo) and all(a <= b for a, b in zip(lo, hi))
    assert lo[0] >= 19.224609375 and ps[0]["guard_limit_gib"] == pytest.approx(0.9 * 22.06, abs=1e-3)
    assert ps[0]["verdict"] in ("uncertain_straddles_guard", "projected_within_guard", "projected_exceeds_guard")
    assert ps[-1]["verdict"] in ("projected_exceeds_guard", "projected_exceeds_device")
    pt = LC.per_token_bytes()
    assert pt["checkpoint_bytes"] == 64 * 5120 * 2
    assert ps[1]["host_logits_and_grad_gib"] == pytest.approx(2 * 4 * 151936 * 2048 / 2 ** 30, rel=1e-3)
    assert LC.memory_projection(1024, sdpa_math_fallback=True)["gpu"]["low"]["allocated_gib"] > lo[0]


def test_rung_evaluation_and_ladder_stop():
    ok = {"peak_reserved_gib": 19.5, "tokens": 1000, "loss_finite": True, "grad_finite": True, "step_seconds": 30,
          "step_timeout_s": 180, "host_headroom_gib": 4.0}
    assert LC.evaluate_rung_result(1024, ok)["pass"]
    r = LC.evaluate_rung_result(2048, {**ok, "tokens": 1500, "peak_reserved_gib": 20.1})
    assert not r["pass"] and len(r["reasons"]) == 2
    assert not LC.evaluate_rung_result(1024, {"tokens": 1024})["pass"]          # missing measurements fail closed
    assert LC.next_rung([]) == 1024
    assert LC.next_rung([{"seq_len": 1024, "pass": True}]) == 2048
    assert LC.next_rung([{"seq_len": 1024, "pass": True}, {"seq_len": 2048, "pass": False}]) is None
    plan = LC.plan()
    assert plan["ladder"] == [1024, 2048, 4096] and len(plan["stop_conditions"]) >= 6


def test_long_inputs_flow_through_masking_and_packing(tiny):
    from vincent.training import efficiency as E
    model, tok = _peft(tiny, max_pos=4096)
    model.eval()
    words = "hello world this is a tiny tokenizer".split()
    docs = []
    for i in range(6):
        body = " ".join(words[(i + k) % len(words)] for k in range(300 + 40 * i))
        docs.append(LC.long_document_row(body, f"{i}+{i}=", f"{2 * i} hello", doc_id=f"doc{i}"))
    enc = [D.encode_chat(tok, d["messages"]) for d in docs]
    lengths = [len(i) for i, _ in enc]
    assert min(lengths) > 300
    packed, rep = LC.build_rung(enc, 2048, tok.pad_token_id, mode="packed", min_fill=0.9)
    assert rep["windows"] >= 1 and all(t >= 0.9 * 2048 for t in rep["tokens_per_window"])
    assert packed.input_ids.shape[1] == 2048
    used = [k for b in packed.doc_index for k in b]
    assert rep["tokens_per_window"] == [sum(lengths[k] for k in b) for b in packed.doc_index]
    for b, members in enumerate(packed.doc_index):          # only assistant tokens are targets; first token never
        o = 0
        for k in members:
            ids, labels = enc[k]
            m = packed.loss_mask[b, o:o + len(ids)]
            assert [bool(x) for x in m] == [l != D.IGNORE for l in labels]
            o += len(ids)
    assert rep["target_tokens"] == sum(sum(1 for l in enc[k][1] if l != D.IGNORE) for k in used)
    with torch.no_grad():                                    # packed per-document loss == the document alone
        per = E.packed_per_example_losses(model, packed)
        for k in used[:3]:
            ids, labels = enc[k]
            alone = float(model(input_ids=torch.tensor([ids]), labels=torch.tensor([labels])).loss)
            assert per[k] == pytest.approx(alone, rel=1e-4, abs=1e-5)
    longest = max(lengths)
    _, rep1 = LC.build_rung(enc, longest, tok.pad_token_id, mode="long", min_fill=0.9)
    assert rep1["windows"] >= 1 and all(t >= 0.9 * longest for t in rep1["tokens_per_window"])
    assert rep1["dropped_rows"] == [k for k, n in enumerate(lengths) if n < 0.9 * longest]
    with pytest.raises(ValueError, match="exceed"):
        LC.build_rung(enc, 256, tok.pad_token_id)
    with pytest.raises(ValueError, match="no packed window"):
        LC.build_rung(enc[:1], 4096, tok.pad_token_id)


# ================================================================== 6. reproducibility, plan CLI
def test_run_manifest_and_deterministic_order():
    rows = _rows(20)
    o1 = D.deterministic_order(rows, 7)
    o2 = D.deterministic_order(list(reversed(rows)), 7)
    assert [r["id"] for r in o1] == [r["id"] for r in o2] != [r["id"] for r in D.deterministic_order(rows, 8)]
    cfg = S.default_run_config()
    m = MF.run_manifest(cfg, splits={"train": rows}, train_order=o1, include_environment=False)
    assert m["config_hash"] == MF.config_hash(S.default_run_config()) and m["spec_sha256"] == S.LOCKED_SHA256
    assert m["model"]["revision"] == S.LOCKED["revision"] and m["seeds"]["training"] == 8401
    assert m["datasets"]["train"]["sha256"] == D.dataset_sha256(rows)
    assert m["data_order_sha256"] == MF.data_order_sha256(o2)
    assert len(m["git"]["commit"]) == 40 or m["git"]["commit"] == "unknown"
    assert m["lockfile"]["ok"] is False and m["lockfile"]["unpinned"]       # template lock file fails closed
    assert MF.config_hash(S.default_run_config(lr=1e-5)) != m["config_hash"]


def _cli(*args):
    return subprocess.run([sys.executable, "-m", "vincent.quant.training", *args], capture_output=True, text=True,
                          cwd=ROOT, timeout=120, env={**os.environ, "PYTHONPATH": str(ROOT)})


def test_plan_cli_prints_plan_and_refuses_deviation(tmp_path):
    r = _cli("plan")
    assert r.returncode == 0, r.stderr
    assert "NOT executed" in r.stdout and "PASS" in r.stdout and "ESTIMATE" in r.stdout
    r = _cli("plan", "--json", "--config", str(S.SPEC_YAML), "--data", str(ROOT / "data/quant/rupaiyya_seed_v1/draft.jsonl"))
    assert r.returncode == 0, r.stderr
    plan = json.loads(r.stdout)
    assert plan["executes"] is False and plan["spec_check"]["ok"]
    assert plan["training"]["lr_grid"] == [1e-5, 2e-5, 5e-5] and plan["small_data_guard"]["verdict"] == "refused"
    assert plan["checkpoints"]["optimizer_state_bytes"] == 4_294_967_296
    bad = S.default_run_config()
    bad["locked"]["lora"]["rank"] = 16
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(bad))
    r = _cli("plan", "--config", str(p))
    assert r.returncode == 2 and "REFUSED" in r.stdout and "lora.rank" in r.stdout


# ================================================================== 7. V6 notebook (owner-run; dry run + CPU end-to-end)
# The CPU run replaces exactly two cells: the A10G hardware check and the GPU NF4 load. Everything else is the notebook
# as committed, including the REAL V5 offload runtime (disk FP32 endpoints, CPU routes, gradient offload, CPU AdamW),
# the 1024-token stress stage, the LR grid, validation selection and the frozen-test gate on the repository's set.
CPU_HARDWARE_CELL = '''
STATE["stages"]["hardware"] = {"test": "cpu stand-in for the A10G check"}
'''
CPU_RUNTIME_CELL = '''
# TEST-ONLY: V5OffloadRuntime on CPU; only the GPU NF4 32B load is replaced by a tiny Qwen3 load.
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
_TINY = os.environ["TINY_PATH"]
_ARCH = {"layers": 2, "hidden": 32, "intermediate": 64, "heads": 2, "kv_heads": 1, "head_dim": 16, "vocab": 0}
_orig_validate = SPEC.validate_peft_model
SPEC.validate_peft_model = lambda m: _orig_validate(m, arch=_ARCH, rank=4, alpha=8)
RT = None
if go("runtime"):
    RT = V5.V5OffloadRuntime(SPEC.LOCKED, device="cpu", minutes_left=minutes_left, step_timeout_s=STEP_TIMEOUT_S,
                             seed=SEED, record=STATE["stages"], max_seq=SEQ_LEN,
                             max_gen_seq=16384)   # the tiny byte-level test tokenizer makes frozen-test prompts long
    def v5_load_tokenizer(locked):
        return AutoTokenizer.from_pretrained(_TINY)
    def v5_load_model(locked, lora_dropout):
        base = AutoModelForCausalLM.from_pretrained(_TINY, attn_implementation="eager")
        base.is_loaded_in_4bit = True
        exp = {n: tuple(p.shape) for n, p in base.named_parameters()}
        ep = base.get_input_embeddings().weight.numel() + base.get_output_embeddings().weight.numel()
        return RT.prepare(base, v5_load_tokenizer(locked), lora_dropout, expected=exp, rank=4, alpha=8,
                          endpoint_dtype=torch.float32, endpoint_parameters=ep, compute_dtype=torch.float32,
                          scratch=os.environ["SCRATCH_DIR"])
    v5_make_optimizer = RT.v5_make_optimizer
    v5_optimizer_param_keys = RT.v5_optimizer_param_keys
    v5_train_step = RT.v5_train_step
    v5_eval_loss = RT.v5_eval_loss
    v5_generate = RT.v5_generate
    _CRASH = int(os.environ.get("CRASH_AFTER_TRAIN_STEPS", "0"))     # TEST-ONLY: simulated cluster loss
    if _CRASH:
        _orig_step, _calls = RT.v5_train_step, [0]
        def _crashing_step(*a, **k):
            _calls[0] += 1
            if _calls[0] > _CRASH:
                raise RuntimeError("simulated cluster loss")
            return _orig_step(*a, **k)
        RT.v5_train_step = _crashing_step
'''


def _nb_code(replace=None):
    nb = json.loads(NB.read_text())
    out = []
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            src = "".join(c["source"])
            for marker, new in (replace or {}).items():
                if f"# V6-CELL: {marker}" in src:
                    src = new
            out.append("\n".join(l for l in src.splitlines()
                                 if not l.startswith("%") and "dbutils.library.restartPython" not in l))
    return nb, out


def _run_nb(tmp_path, env, cpu=False):
    _, cells = _nb_code({"hardware": CPU_HARDWARE_CELL, "runtime": CPU_RUNTIME_CELL} if cpu else None)
    script = tmp_path / "v6.py"
    script.write_text("\n\n".join(cells) + "\nprint('REPORT=' + json.dumps(REPORT, default=str))\n")
    scratch = tmp_path / "scratch"
    scratch.mkdir(exist_ok=True)
    p = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=900, cwd=tmp_path,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "REPO_ROOT": str(ROOT), "PYTHONPATH": str(ROOT),
                            "SCRATCH_DIR": str(scratch), **env})
    assert p.returncode == 0, p.stderr[-3000:]
    line = [l for l in p.stdout.splitlines() if l.startswith("REPORT=")][-1]
    return json.loads(line[len("REPORT="):]), p.stdout


GPU_PHRASE = "I-RUN-THIS-ON-ONE-A10G"


def test_v6_notebook_valid_current_and_self_contained():
    nb, cells = _nb_code()
    assert nb["nbformat"] == 4 and "application/vnd.databricks.v1+notebook" in nb["metadata"]
    for src in cells:
        compile(src, "cell", "exec")
    assert subprocess.run([sys.executable, str(ROOT / "scripts/build_quant_v6_notebook.py"), "--check"]).returncode == 0
    text = NB.read_text()
    assert 'widget(\\"RUN\\", \\"no\\")' in text or 'flag(\\"RUN\\")' in text
    for needed in ("v5_offload as V5", "V5.verbatim_check()", "RT.stress(", "SEQ_LEN = 1024", "selection_log.json",
                   "test_evaluation_lock.json", "notebook_api", "disable_adapter", "LR_GRID"):
        assert needed in text, needed
    for gone in ("PASTE", "V5_OFFLOAD_PATH", "exec(compile"):      # no manual pasting, no unpinned code loading
        assert gone not in text, gone
    for forbidden in ("LORA_RANK", "lora_alpha=", "load_in_8bit", "TARGET_MODULES"):   # locked knobs are not widgets
        assert forbidden not in text, forbidden
    assert (ROOT / "notebooks/vincent_quant_32b_a10_v5_all_remaining.ipynb").exists()


def test_v6_notebook_default_dry_run_touches_nothing(tmp_path):
    report, out = _run_nb(tmp_path, {})
    assert report["verdict"] == "DRY_RUN" and "RUN is not 'yes'" in report["stopped_reason"]
    assert report["spec_check"]["ok"] and report["v5_verbatim"]["ok"] and report["stages"] == {}
    assert report["promotion_allowed"] is False and not report["quality_claim_allowed"]
    for stage in ("runtime", "data", "load", "stress_1024", "lr_grid", "selection"):
        assert f"skip {stage}" in out


def _write_splits(tmp_path, n=150):
    sp = D.make_splits(_rows(n), 0.2, 0.2, seed=4)
    paths = {}
    for k, v in sp.items():
        p = tmp_path / f"{k}.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in v))
        paths[k] = str(p)
    return paths


def test_v6_notebook_cpu_end_to_end_stress_grid_selection_gate(tiny, tmp_path):
    d = _write_splits(tmp_path)
    ck = tmp_path / "ck"
    base = {"RUN": "yes", "CONFIRM_GPU": GPU_PHRASE, "LICENSE_ACK": "Test Owner 2026-12-09", "TRAIN_JSONL": d["train"],
            "VALIDATION_JSONL": d["validation"], "TEST_JSONL": d["test"], "TINY_PATH": tiny, "CKPT_DEST": str(ck),
            "TRAIN_ROWS": "0", "VAL_ROWS": "0", "LR_GRID": "5e-4,1e-3", "MAX_STEPS": "4", "EVAL_EVERY": "2",
            "PATIENCE": "5", "LORA_DROPOUT": "0.0", "GEN_MAX_NEW_TOKENS": "2", "STRESS_STEPS": "1"}
    report, _ = _run_nb(tmp_path, base, cpu=True)                     # 536M-parameter small-data guard refuses
    assert report["verdict"] == "FAIL" and "small-data guard refused" in report["stopped_reason"]
    assert not ck.exists()
    feas = {**base, "ALLOW_SMALL_DATA_FEASIBILITY": "yes"}

    # 1) STAGES=stress: exactly 1024 tokens, full steps through the offload path, adapter reset verified
    report, _ = _run_nb(tmp_path, {**feas, "STAGES": "stress"}, cpu=True)
    assert report["verdict"] == "STRESS_PASSED", report["stopped_reason"]
    st = report["stages"]["stress_1024"]
    assert st["sequence_tokens"] == 1024 and st["passed"] and st["adapter_reset_verified"] and st["documents"] > 1
    assert st["steps"][0]["changed_tensors"] > 0 and report["stages"]["offloaded"]["files"][0]["readback_verified"]
    assert "lr_grid" not in report["stages"] and json.loads((ck / "grid_state.json").read_text())["completed"] == {}

    # 2) the destination now holds a run: with RESUME=no it is refused, never overwritten
    report, _ = _run_nb(tmp_path, {**feas, "RESUME": "no"}, cpu=True)
    assert report["verdict"] == "FAIL" and "RESUME=auto" in report["stopped_reason"]
    assert report["resume_plan"]["existing_run"] and report["resume_plan"]["config_hash_matches"]

    # 3) full run (resuming the stress-only run's initial adapter): grid -> validation selection -> one test gate
    report, _ = _run_nb(tmp_path, {**feas, "RESUME": "yes"}, cpu=True)
    assert report["verdict"] == "GATE_EVALUATED", report["stopped_reason"]
    grid = report["stages"]["lr_grid"]
    assert set(grid) == {"0.0005", "0.001"} and all(g["steps_run"] == 4 for g in grid.values())
    sel = json.loads((ck / "selection_log.json").read_text())
    assert sel["split_used_for_selection"] == "validation" and sel["test_accessed"] is False
    assert [c["step"] for c in sel["checkpoints_considered"]] == [0, 2, 4, 2, 4]
    lr_dec = [x for x in sel["decisions"] if x.get("kind") == "lr_selection"]
    assert len(lr_dec) == 1 and lr_dec[0]["split"] == "validation"
    assert lr_dec[0]["dataset_sha256"] == sel["validation_set_id"]
    best = min(lr_dec[0]["candidates"], key=lambda c: (c["best_validation_loss"], c["lr"]))
    assert lr_dec[0]["chosen_lr"] == best["lr"] and sel["run"]["chosen_lr"] == best["lr"]
    chosen = report["stages"]["selection"]
    assert sel["chosen"]["checkpoint"]["id"] == chosen["checkpoint"] and chosen["lr"] == best["lr"]
    assert sel["chosen"]["validation_loss"] == pytest.approx(best["best_validation_loss"])
    qg = report["quality_gate"]
    assert qg["status"] == "ran" and isinstance(qg["result"], dict) and "promotable" in qg["result"]
    assert qg["result"]["checks"]["test_set_independent"]["passed"] is True, qg["result"]["checks"]["test_set_independent"]
    assert report["quality_claim_allowed"] is False                    # feasibility-only data never claims quality
    lock = json.loads((ck / "quality_gate" / "test_evaluation_lock.json").read_text())
    assert lock["checkpoint"] == chosen["checkpoint"]
    n_items = len((ROOT / "data/quant/eval/frozen_test_v1/items.jsonl").read_text().splitlines())
    assert len((ck / "quality_gate" / "candidate_replies.jsonl").read_text().splitlines()) == n_items

    # 4) resume after completion: nothing retrained, same selection, the single test evaluation is reused
    report2, _ = _run_nb(tmp_path, {**feas, "RESUME": "yes"}, cpu=True)
    assert report2["verdict"] == "GATE_EVALUATED", report2["stopped_reason"]
    assert "skipped" in report2["stages"]["stress_1024"]
    assert report2["stages"]["selection"]["checkpoint"] == chosen["checkpoint"]
    assert len((ck / "quality_gate" / "candidate_replies.jsonl").read_text().splitlines()) == n_items

    # 5) a different selection may not be test-evaluated into the same destination
    lock["checkpoint"] = "ckpt-00000000-tampered"
    (ck / "quality_gate" / "test_evaluation_lock.json").write_text(json.dumps(lock))
    report3, _ = _run_nb(tmp_path, {**feas, "RESUME": "yes"}, cpu=True)
    assert report3["quality_gate"]["status"] == "error" and "different selection" in report3["quality_gate"]["reason"]
    assert report3["verdict"] == "FAIL"

    # 6) a different run config must not resume from these checkpoints
    report4, _ = _run_nb(tmp_path, {**feas, "RESUME": "yes", "MAX_STEPS": "6"}, cpu=True)
    assert report4["verdict"] == "FAIL" and "config_hash" in report4["stopped_reason"]

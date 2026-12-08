"""vincent.quant.training: locked A10G 32B rank-64 spec, training-quality controls, persistent adapter checkpoints,
long-context harness, reproducible plan and the V6 notebook. CPU only, tiny random-init Qwen3 + peft, no downloads."""
import copy
import json
import math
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

"""G15: notebook runtime end to end on CPU (simulation receipts only; never GPU evidence)."""
from tests.gptoss_stack import require_gptoss_stack

require_gptoss_stack()

import copy
import hashlib

import pytest
import torch

from vincent.gptoss import adapters as AD
from vincent.gptoss import harmony as HM
from vincent.gptoss import notebook_runtime as NR
from vincent.gptoss import pipeline as PL
from vincent.gptoss import profiles as PR
from vincent.gptoss import receipts as RC
from vincent.gptoss.checkpoint import CheckpointStore
from vincent.gptoss.spec import tiny_config
from vincent.gpu_readiness import hardware as HWM

ROOT = PL.Path(__file__).resolve().parents[1]
DATA = "data/gptoss/quant_v1"
SMALL_SPECIALS = {k: 259 + i for i, k in enumerate(HM.SPECIAL_TOKENS)}
FAKE_HW = HWM.fake_facts("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 95.0, (12, 0))


class ByteTok:
    def encode(self, s, add_special_tokens=False):
        return [b + 3 for b in s.encode()]

    def decode(self, ids):
        return bytes(i - 3 for i in ids if 3 <= i < 259).decode(errors="replace")


_REAL_LOAD = PR.load


def _tiny_profile(name):
    p = copy.deepcopy(_REAL_LOAD(name))
    p["train"].update(seq_len=1024, micro_batch=1, grad_accum=2, lr=3e-3, warmup=1, eval_every=2, patience=5)
    p["adapters"].update(rank=4, expert_rank=2)
    return p


@pytest.fixture()
def tiny_profiles(monkeypatch):
    monkeypatch.setattr(NR.PR, "load", lambda n, *a, **k: _tiny_profile(n) if n in PR.PROFILES else _REAL_LOAD(n, *a, **k))


def test_preflight_blocks_without_gpu_model_or_confirmation(tmp_path):
    s = NR.Settings(repo_root=str(ROOT), mode="train", dry_run=True, model_dir=str(tmp_path / "none"))
    pf = NR.preflight(s, None, {})
    assert pf["status"] == "BLOCKED"
    text = " ".join(pf["blockers"])
    for needle in ("no CUDA", "model:", "DRY_RUN", "confirmation", "signing key", "RECEIPTS_DIR", "OUT_DIR"):
        assert needle in text, needle
    pins = {"vincent/gptoss/spec.py": "0" * 64}
    assert any("pinned sources differ" in b for b in NR.preflight(s, None, pins)["blockers"])
    s2 = NR.Settings(repo_root=str(ROOT), mode="report", repo_commit="deadbeef")
    assert any("REPO_COMMIT" in b for b in NR.preflight(s2, None, {}, commit="abc123")["blockers"])
    a10g = HWM.fake_facts("NVIDIA A10G", 22.5, (8, 6))
    s3 = NR.Settings(repo_root=str(ROOT), mode="report", profile="gptoss_rtx6000_optimized")
    assert any("does not match profile platform" in b for b in NR.preflight(s3, a10g, {})["blockers"])


def test_preflight_ready_with_everything_present(tmp_path):
    d = tmp_path / "model"
    import shutil
    shutil.copytree(PL.SPEC_DIR, d)
    (d / "tokenizer.json").write_text("{}")
    import json
    for shard in set(json.loads((d / "model.safetensors.index.json").read_text())["weight_map"].values()):
        (d / shard).write_bytes(b"")
    pins = {"vincent/gptoss/spec.py": hashlib.sha256((ROOT / "vincent/gptoss/spec.py").read_bytes()).hexdigest()}
    s = NR.Settings(repo_root=str(ROOT), mode="validate", model_dir=str(d), receipts_dir=str(tmp_path / "r"))
    pf = NR.preflight(s, FAKE_HW, pins, commit="c" * 40)
    assert pf["status"] == "READY", pf["blockers"]


def test_batch_schedule_is_pure_and_covers_rows():
    at = NR.batch_schedule(10, 2, 2, seed=3)
    assert at(0) == at(0) and at(1) != at(0)
    epoch0 = [i for k in range(2) for mb in at(k) for i in mb]
    assert len(set(epoch0)) == 8


def _setup(tmp_path):
    from transformers import GptOssForCausalLM
    torch.manual_seed(0)
    base = GptOssForCausalLM(tiny_config(vocab=300)).eval()
    ck = PL.save_official_layout(base, tmp_path / "ck")
    model = PL.load_model(ck, "bf16", dtype=torch.float32)
    rows = PL.read_jsonl(ROOT / DATA / "train.jsonl")[:60]
    enc = PL.encode_rows(rows, ByteTok(), seq_len=1024, special_ids=SMALL_SPECIALS)
    packed = NR.packed_rows(enc["examples"][:24], 1024, pad_id=0)
    val = NR.packed_rows(enc["examples"][24:30], 1024, pad_id=0)
    return model, packed, val


def test_validate_gate_train_resume_end_to_end(tmp_path, tiny_profiles):
    model, packed, val = _setup(tmp_path)
    prof = NR.PR.load("gptoss_rtx6000_conservative")
    AD.apply_adapters(model, AD.AdapterConfig(**prof["adapters"]))
    dataset = PL.dataset_binding(ROOT / DATA / "manifest.json")
    tcfg = PR.training_config(prof, dataset)
    hw = HWM.fingerprint(FAKE_HW)
    sw = model.config.sliding_window
    real = NR.micro_batch(packed, [0], sw)
    s = NR.Settings(repo_root=str(ROOT), profile=prof["profile"], receipts_dir=str(tmp_path / "rc"),
                    out_dir=str(tmp_path / "out"), device="cpu", allow_simulation=True, mode="validate")
    v = NR.validate(s, model, prof, tcfg, real, hw, vocab=300, commit="c" * 40, peak_fn=lambda: 10.0)
    assert v["equivalence"]["passed"], v["equivalence"]["evidence"]["real_samples"]["problems"]
    assert v["stress"]["passed"] and v["equivalence"]["simulation"] is True
    eqr = v["equivalence"]["evidence"]["real_samples"]
    assert eqr["rel_l2"] < 1e-5                       # checkpointed packed path == per-document reference
    # simulation receipts are never evidence outside tests
    assert any("simulation" in p for p in RC.verify(v["equivalence"], v["binding"]))
    inputs_for = lambda name, cfg: NR.evidence_inputs(prof, cfg, real, 300, s.seed, sw)[1]
    gate = NR.required_receipts(s, prof, dataset, hw, inputs_for, commit="c" * 40)
    assert gate["ok"], gate["missing"]
    # a different training config (LR changed) has no receipt
    prof2 = copy.deepcopy(prof); prof2["train"]["lr"] = 1e-4
    orig = NR.PR.load
    NR.PR.load = lambda n, *a, **k: prof2 if n == prof["profile"] else orig(n, *a, **k)
    try:
        gate2 = NR.required_receipts(s, prof2, dataset, hw, inputs_for, commit="c" * 40)
    finally:
        NR.PR.load = orig
    assert not gate2["ok"] and any("config.train.lr" in " ".join(v_) for d in gate2["missing"].values() for v_ in d.values())
    # train 4 steps, then "restart" and continue to 6: resumes from the checkpoint
    s.max_steps = 4
    r1 = NR.run_training(s, model, prof, tcfg, packed, val, routing_batch={"input_ids": real["input_ids"]})
    assert r1["resumed_from"] is None and r1["best_step"] is not None
    s.max_steps = 6
    tcfg6 = tcfg  # same run config -> same checkpoint directory is accepted
    r2 = NR.run_training(s, model, prof, tcfg6, packed, val)
    assert r2["resumed_from"] is not None


def test_threshold_tampering_in_profile_is_refused(tiny_profiles):
    p = NR.PR.load("gptoss_rtx6000_conservative")
    p["thresholds"]["max_relative_l2"] = 5e-3
    with pytest.raises(PR.ProfileError):
        PR.validate(p)


def _train_setup(tmp_path, sub):
    model, packed, val = _setup(tmp_path)
    prof = NR.PR.load("gptoss_rtx6000_conservative")
    AD.apply_adapters(model, AD.AdapterConfig(**prof["adapters"]))
    tcfg = PR.training_config(prof, PL.dataset_binding(ROOT / DATA / "manifest.json"))
    s = NR.Settings(repo_root=str(ROOT), profile=prof["profile"], receipts_dir=str(tmp_path / "rc"),
                    out_dir=str(tmp_path / sub), device="cpu", allow_simulation=True, mode="train", max_steps=6)
    return model, packed, val, prof, tcfg, s


def test_memory_stop_halts_at_checkpoint_and_restores_best_state(tmp_path, tiny_profiles):
    model, packed, val, prof, tcfg, s = _train_setup(tmp_path, "mem")
    stop = prof["limits"]["vram_stop_fraction"]
    r = NR.run_training(s, model, prof, tcfg, packed, val, memory_fraction=lambda: stop + 0.01)
    assert r["stopped_early"] and "memory fraction" in r["stop_reason"]
    assert len(r["events"]) == 1 and r["events"][0]["memory_fraction"] > stop
    # the checkpoint was written before the stop, and the model holds its best adapter state
    ck = CheckpointStore(PL.Path(s.out_dir) / "checkpoints", tcfg).latest()
    assert ck is not None and ck["manifest"]["step"] == r["events"][0]["step"]
    best = torch.load(PL.Path(ck["dir"]) / "trainer.pt", weights_only=False)["best_state"]
    live = AD.adapter_state_dict(model)
    assert best.keys() == live.keys() and all(torch.equal(best[k], live[k]) for k in best)
    # at the limit (not above it) training continues to the end
    model2, packed2, val2, prof2, tcfg2, s2 = _train_setup(tmp_path, "mem_ok")
    r2 = NR.run_training(s2, model2, prof2, tcfg2, packed2, val2, memory_fraction=lambda: stop)
    assert not r2["stop_reason"]


def test_routing_collapse_stop_is_relative_to_base(tmp_path, tiny_profiles, monkeypatch):
    real_diag = NR.RT.diagnose
    calls = {"n": 0}

    def collapsing_after_base(model, batches, *a, **k):
        out = real_diag(model, batches, *a, **k)
        calls["n"] += 1
        if calls["n"] > 1:  # simulate collapse appearing during training
            out["summary"] = dict(out["summary"], any_collapse=True, collapsed_layers=[0])
        return out

    monkeypatch.setattr(NR.RT, "diagnose", collapsing_after_base)
    model, packed, val, prof, tcfg, s = _train_setup(tmp_path, "rt")
    rb = {"input_ids": NR.micro_batch(packed, [0], model.config.sliding_window)["input_ids"]}
    r = NR.run_training(s, model, prof, tcfg, packed, val, routing_batch=rb)
    assert r["stopped_early"] and "routing collapse" in r["stop_reason"]
    assert r["base_routing"]["any_collapse"] is False

    # collapse already present in the base model is reported, not treated as a new failure
    def always_collapsed(model, batches, *a, **k):
        out = real_diag(model, batches, *a, **k)
        out["summary"] = dict(out["summary"], any_collapse=True, collapsed_layers=[0])
        return out

    monkeypatch.setattr(NR.RT, "diagnose", always_collapsed)
    model2, packed2, val2, prof2, tcfg2, s2 = _train_setup(tmp_path, "rt_base")
    r2 = NR.run_training(s2, model2, prof2, tcfg2, packed2, val2, routing_batch=rb)
    assert not r2["stop_reason"] and r2["base_routing"]["any_collapse"] is True
    assert all(ev["routing_collapse"] == [0] for ev in r2["events"])


@pytest.mark.parametrize("versions,needle", [
    ({}, "not installed"),
    ({"transformers": "4.57.6", "has_gptoss": "True"}, "not a tested release"),
    ({"transformers": "5.30.0", "has_gptoss": "True"}, "not a tested release"),
    ({"transformers": "5.8.1", "has_gptoss": "False"}, "no GptOssForCausalLM"),
])
def test_untested_dependency_stack_blocks(versions, needle):
    assert any(needle in p for p in NR.stack_problems(versions))


def test_tested_stacks_and_installed_stack_pass():
    for v in NR.TESTED_TRANSFORMERS:
        assert NR.stack_problems({"transformers": v, "has_gptoss": "True"}) == []
    assert NR.stack_problems() == []  # this test environment runs a tested release


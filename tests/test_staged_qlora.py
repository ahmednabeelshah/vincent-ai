"""Staged QLoRA pipeline: dry-run guard, fail-closed gates, checkpoint integrity + resume, regression stop, job JSON,
memory estimates, and the CPU smoke through the HF/peft path (random tiny Qwen3, no download)."""
import json
import sys
from pathlib import Path

import pytest
import torch
import yaml

from vincent.training import staged_qlora as SQ
from vincent.training import tasks
from vincent.training.algolab.core import fresh
from vincent.training.tinylm import DEFAULT_CODEC

ROOT = Path(__file__).resolve().parent.parent
REG = {"s": {"training_use": "allowed", "license": "t", "verified_on": "2026-01-01"},
       "s-unverified": {"training_use": "allowed", "license": "t", "verified_on": None}}
GOLD = tasks.make("+", 64, 0, hi=9)
PROMPTS = [p for p, _ in tasks.make("+", 12, 1, hi=9)]


def _gates(**kw):
    base = dict(train_rows=[{"prompt": p, "response": c} for p, c in GOLD], holdout_rows=[{"prompt": "zz 91+92=", "response": "183"}],
                references=[], regression_evidence={"pass": True}, approval_token="ok", registry=REG)
    base.update(kw)
    return SQ.check_gates({"student": base.pop("student", "s")}, **base)


def _cfg():
    return {"student": "s", "seed": 0, "stages": {
        "sft": {"steps": 6, "lr": 3e-3, "bs": 16, "ckpt_every": 2},
        "rft": {"steps": 2, "lr": 1e-3, "bs": 16, "n": 2, "max_new": 4, "ckpt_every": 1},
        "grpo": {"iters": 2, "lr": 1e-4, "beta": 0.05, "P": 2, "G": 2, "max_new": 4, "band": (0.0, 1.0), "ckpt_every": 1}}}


def _ev(m):
    return {"acc": 0.5}


def test_gates_fail_closed():
    assert _gates()["all_pass"]
    assert not _gates(student="s-unverified")["licence_verified"]["pass"]
    assert not _gates(student="unknown-model")["all_pass"]
    assert not _gates(approval_token=None)["human_approval"]["pass"]
    assert not _gates(regression_evidence={"pass": "yes"})["regression_gate"]["pass"]
    assert not _gates(train_rows=None)["decontaminated_data"]["pass"]
    leak = _gates(holdout_rows=[{"prompt": GOLD[0][0], "response": GOLD[0][1]}])
    assert not leak["decontaminated_data"]["pass"] and not leak["all_pass"]


def test_dry_run_default_and_refusal_without_gates(tmp_path):
    m = fresh(0)
    w0 = {k: v.clone() for k, v in m.state_dict().items()}
    cfg = _cfg()
    cfg["stages"]["grpo"].update(P=8, G=8)
    out = SQ.run_staged(cfg, m, DEFAULT_CODEC, GOLD, PROMPTS, tasks.correct, _ev, tmp_path)
    assert out["dry_run"] and "grpo" in out["memory"]
    with pytest.raises(SQ.DryRunError):
        SQ.run_staged(cfg, m, DEFAULT_CODEC, GOLD, PROMPTS, tasks.correct, _ev, tmp_path, gates=_gates(approval_token=None), dry_run=False)
    assert all(torch.equal(w0[k], v) for k, v in m.state_dict().items())
    assert not list(tmp_path.iterdir())
    assert SQ.dry_run_flag("true") and SQ.dry_run_flag("TRUE") and SQ.dry_run_flag("") and SQ.dry_run_flag("garbage")
    assert not SQ.dry_run_flag("false") and not SQ.dry_run_flag("0")


def test_checkpoint_corrupt_newest_falls_back(tmp_path):
    m = fresh(0)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    ck = SQ.Checkpointer(tmp_path, keep_last=3)
    ck.save("sft", 1, m, opt)
    p2 = ck.save("sft", 2, m, opt)
    p2.write_bytes(p2.read_bytes()[:-10])          # torn write
    assert ck.latest("sft")["step"] == 1
    assert ck.restore("sft", fresh(1), None) == 1


def test_preempt_and_resume_matches_uninterrupted(tmp_path):
    torch.manual_seed(0)
    a = fresh(0)
    SQ.run_staged(_cfg(), a, DEFAULT_CODEC, GOLD, PROMPTS, tasks.correct, _ev, tmp_path / "a", _gates(), dry_run=False)
    b = fresh(0)
    with pytest.raises(KeyboardInterrupt):
        SQ.run_staged(_cfg(), b, DEFAULT_CODEC, GOLD, PROMPTS, tasks.correct, _ev, tmp_path / "b", _gates(), dry_run=False,
                      _stop_after={"sft": 4})
    b2 = fresh(0)
    rep = SQ.run_staged(_cfg(), b2, DEFAULT_CODEC, GOLD, PROMPTS, tasks.correct, _ev, tmp_path / "b", _gates(), dry_run=False)
    assert rep["stages"]["sft"]["resumed_from"] == 4
    sa, sb = SQ.Checkpointer(tmp_path / "a").latest("sft"), SQ.Checkpointer(tmp_path / "b").latest("sft")
    assert all(torch.allclose(sa["trainable"][k], sb["trainable"][k], atol=1e-6) for k in sa["trainable"])
    rep2 = SQ.run_staged(_cfg(), fresh(0), DEFAULT_CODEC, GOLD, PROMPTS, tasks.correct, _ev, tmp_path / "b", _gates(), dry_run=False)
    assert all("skipped" in v for v in rep2["stages"].values())


def test_regression_stops_pipeline_without_marking_done(tmp_path):
    scores = iter([0.5, 0.3])
    rep = SQ.run_staged(_cfg(), fresh(0), DEFAULT_CODEC, GOLD, PROMPTS, tasks.correct, lambda m: {"acc": next(scores)},
                        tmp_path, _gates(), dry_run=False)
    assert "regressed" in rep["stopped"] and "rft" not in rep["evals"]
    assert SQ.Checkpointer(tmp_path).done("sft") is None


def test_job_json_is_dry_run_by_default_and_chained():
    cfg = yaml.safe_load((ROOT / "configs/staged_qlora_rtxpro6000.yaml").read_text())
    j = SQ.databricks_job(cfg, n_gpus=4)
    assert [t["task_key"] for t in j["tasks"]] == ["stage_sft", "stage_rft", "stage_grpo"]
    assert all(t["notebook_task"]["base_parameters"]["DRY_RUN"] == "true" for t in j["tasks"])
    assert j["tasks"][2]["depends_on"] == [{"task_key": "stage_rft"}]


def test_memory_estimates_are_sane():
    rows = SQ.memory_grid(n_gpus=(1,), ranks=(64,), seqs=(4096, 16384), ckpts=("full", "none"), micro=(1,))
    get = {(r["seq_len"], r["grad_ckpt"]): r for r in rows}
    assert get[(4096, "full")]["fits"] and 17 < get[(4096, "full")]["gib"]["weights"] < 25
    assert get[(16384, "none")]["gib"]["total"] > get[(16384, "full")]["gib"]["total"]
    g = SQ.grpo_memory(max_new=4096, prompts_per_iter=8, group=8)
    assert g["rollout_kv_gib"] > 64 and not g["fits"]        # 64 x 5k-token KV of a 64-layer model does not fit 96 GB


def test_plan_cli_blocks_without_gates(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import staged_qlora as cli
    rc = cli.main(["plan", "--out", str(tmp_path)])
    assert rc == 2
    plan = json.loads((tmp_path / "plan.json").read_text())
    assert plan["launchable"] is False and not plan["gates"]["human_approval"]["pass"]
    assert json.loads((tmp_path / "databricks_job_1gpu.json").read_text())["tasks"][0]["notebook_task"]["base_parameters"]["DRY_RUN"] == "true"


def test_hf_peft_smoke_same_code_path(tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    sys.path.insert(0, str(ROOT / "scripts"))
    import staged_qlora as cli
    r = cli.smoke(tmp_path, steps=4)
    assert r["gates_all_pass"] and r["sft_resumed_from"] == 2
    assert set(r["report"]["evals"]) == {"base", "sft", "rft", "grpo"}


def test_only_stage_requires_earlier_done_and_restores(tmp_path):
    with pytest.raises(RuntimeError):
        SQ.run_staged(_cfg(), fresh(0), DEFAULT_CODEC, GOLD, PROMPTS, tasks.correct, _ev, tmp_path, _gates(), dry_run=False, only="rft")
    SQ.run_staged(_cfg(), fresh(0), DEFAULT_CODEC, GOLD, PROMPTS, tasks.correct, _ev, tmp_path, _gates(), dry_run=False, only="sft")
    ck = SQ.Checkpointer(tmp_path)
    assert ck.done("sft") and not ck.done("rft")
    rep = SQ.run_staged(_cfg(), fresh(0), DEFAULT_CODEC, GOLD, PROMPTS, tasks.correct, _ev, tmp_path, _gates(), dry_run=False, only="rft")
    assert "skipped" in rep["stages"]["sft"] and ck.done("rft") and not ck.done("grpo")


def test_notebook_has_dry_run_guard_before_any_weight_load():
    src = (ROOT / "notebooks/10_staged_qlora.py").read_text()
    assert 'dry_run_flag(nb.widget("DRY_RUN", "true"))' in src
    assert src.index("if DRY_RUN:") < src.index("load_model(hcfg)")

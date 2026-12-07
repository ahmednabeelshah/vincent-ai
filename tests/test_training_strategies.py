"""Training strategies: KD (licence-gated), band-filtered GRPO with KL/frac_pos monitoring, competence curriculum, RFT,
and the dry-run staged recipe plan."""
import json
from pathlib import Path

import pytest
import torch

from vincent import licensing
from vincent.training import strategies as S
from vincent.training import tasks
from vincent.training.algolab.core import fresh, sft_on
from vincent.training.tinylm import collate

ROOT = Path(__file__).resolve().parent.parent
REG = {"ok-teacher": {"output_distillation": "allowed", "training_use": "allowed", "license": "t", "verified_on": "2026-01-01"},
       "unverified": {"output_distillation": "allowed", "training_use": "allowed", "license": "t", "verified_on": None},
       "restricted": {"output_distillation": "restricted", "license": "t"}}
DATA = tasks.make("+", 64, 0, hi=9)


def test_band_filter_bounds():
    assert S.band_filter(["a", "b", "c", "d"], [0.0, 0.1, 0.8, 1.0]) == ["b", "c"]
    with pytest.raises(ValueError):
        S.band_filter(["a"], [0.5], 0.9, 0.1)


def _answer(p):
    a, b = p[:-1].split("+")
    return str(int(a) + int(b))


def test_seq_kd_is_licence_gated_before_any_teacher_call():
    calls = []

    def teacher(ps):
        calls.append(ps)
        return [_answer(p) if i % 2 == 0 else "x" for i, p in enumerate(ps)]
    for name, strict in (("restricted", False), ("unknown", False), ("unverified", True)):
        with pytest.raises(licensing.LicenseError):
            S.seq_kd_data(teacher, [p for p, _ in DATA], tasks.correct, name, registry=REG, strict=strict)
    assert calls == []
    r = S.seq_kd_data(teacher, [p for p, _ in DATA[:10]], tasks.correct, "ok-teacher", registry=REG, strict=True)
    assert len(r["pairs"]) == 5 and r["rejected"] == 5 and all(tasks.correct(p, c) for p, c in r["pairs"])


def test_logit_kd_moves_student_toward_teacher():
    torch.manual_seed(0)
    t = fresh(1)
    sft_on(t, DATA, 60, seed=1)
    s = fresh(2)
    ids, _ = collate(DATA[:16])

    def gap():
        with torch.no_grad():
            return float(torch.nn.functional.kl_div(torch.log_softmax(s(ids), -1), torch.softmax(t(ids), -1), reduction="batchmean"))
    g0 = gap()
    r = S.logit_kd(s, t, DATA, 40, seed=0, alpha=1.0)
    assert gap() < g0 and r["compute"]["grad_steps"] == 40
    assert all(not p.requires_grad for p in t.parameters())


def test_grpo_rlvr_reports_monitors_and_respects_kl_stop():
    base = fresh(0)
    sft_on(base, DATA, 40, seed=0)
    ps = [p for p, _ in DATA]
    r = S.grpo_rlvr(base, ps, tasks.reward, tasks.correct, iters=3, P=2, G=4, band=(0.0, 1.0), probe_n=2, seed=0)
    assert r["log"] and {"kl", "frac_pos", "reward"} <= set(r["log"][0]) and r["band_stats"][0]["total"] == len(ps)
    assert r["model"] is not base and r["compute"]["sampled_sequences"] >= len(ps) * 2
    r2 = S.grpo_rlvr(base, ps, tasks.reward, tasks.correct, iters=5, P=2, G=4, band=(0.0, 1.0), probe_n=2, kl_stop=-1.0, seed=0)
    assert len(r2["log"]) == 1 and "kl_stop" in r2["stopped"]


def test_grpo_rlvr_stops_when_band_is_empty():
    base = fresh(0)                                       # untrained: pass rate 0 everywhere -> nothing in [0.1, 0.8]
    r = S.grpo_rlvr(base, [p for p, _ in DATA], tasks.reward, tasks.correct, iters=5, P=2, G=4, probe_n=2, seed=0)
    assert r["compute"]["grad_steps"] == 0 and "band pool" in r["stopped"]


def test_competence_curriculum_tracks_frontier_and_replays():
    m = fresh(0)
    diff = [len(c) for _, c in DATA]
    r = S.competence_curriculum(m, DATA, diff, tasks.correct, 30, bs=16, probe_every=10, seed=0)
    h = r["history"]
    assert len(h) == 3 and h[0]["admitted"] <= h[-1]["admitted"] <= len(DATA)
    assert r["compute"]["probe_generations"] > 0


def test_rft_only_adds_verified_samples():
    m = fresh(0)
    sft_on(m, DATA, 60, seed=0)
    r = S.rft(m, DATA, [p for p, _ in tasks.make("+", 16, 5, hi=9)], tasks.correct, 5, n=4, seed=0)
    assert 0 <= r["accepted"] <= 16 and r["compute"]["sampled_sequences"] == 64


def test_staged_prep_is_gated_and_dry_run(tmp_path):
    from scripts import databricks_bench as D
    from tests.test_databricks_bench import _prepared
    p = _prepared(tmp_path / "p")
    cfg = str(ROOT / "configs/staged_recipe_qwen3_32b.yaml")
    rc = D.main(["staged-prep", "--prepared", str(p), "--config", cfg, "--out", str(tmp_path / "o")])
    plan = json.loads((tmp_path / "o/staged_plan.json").read_text())
    assert rc == 2 and plan["dry_run"] and not plan["launchable"]
    g = plan["gates"]
    assert g["decontaminated_data"]["pass"] and not g["licence_verified"]["pass"]
    assert not g["regression_gate"]["pass"] and not g["human_approval"]["pass"]
    assert [s["name"] for s in plan["stages"]] == ["sft_curriculum", "rft", "grpo_rlvr"]
    assert plan["stages"][2]["pass_rate_band"] == [0.1, 0.8]
    ev = tmp_path / "ev.json"
    ev.write_text(json.dumps({"pass": True}))
    D.main(["staged-prep", "--prepared", str(p), "--config", cfg, "--out", str(tmp_path / "o2"),
            "--regression-evidence", str(ev), "--approval-token", "tok"])
    plan2 = json.loads((tmp_path / "o2/staged_plan.json").read_text())
    assert plan2["gates"]["regression_gate"]["pass"] and plan2["gates"]["human_approval"]["pass"]
    assert not plan2["launchable"]                       # licence verified_on is still null: stays blocked
    leaky = _prepared(tmp_path / "leak", leak=True)
    D.main(["staged-prep", "--prepared", str(leaky), "--config", cfg, "--out", str(tmp_path / "o3")])
    assert not json.loads((tmp_path / "o3/staged_plan.json").read_text())["gates"]["decontaminated_data"]["pass"]

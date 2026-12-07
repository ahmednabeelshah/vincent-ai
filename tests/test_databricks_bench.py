"""Databricks benchmark / training preparation: everything dry-run, nothing launched, licence gate fail-closed."""
import hashlib
import json
from pathlib import Path

import pytest

from scripts import databricks_bench as D

ROOT = Path(__file__).resolve().parent.parent
PROFILE = ROOT / "configs/serve/qwen3_8b_awq_a10g_vllm.yaml"
SFT_CFG = ROOT / "configs/sft_qwen3_32b_qlora.yaml"
sh = lambda s: hashlib.sha256(s.encode()).hexdigest()  # noqa: E731


def test_bench_plan_is_blocked_while_verified_on_is_null(tmp_path, monkeypatch):
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: pytest.fail("network call in dry run"))
    rc = D.main(["bench", "--serve-profile", str(PROFILE), "--benchmarks", "gsm8k", "humaneval", "--out", str(tmp_path / "o"),
                 "--usd-per-gpu-hour", "2.0", "--items-cap", "200"])
    assert rc == 2
    plan = json.loads((tmp_path / "o/plan.json").read_text())
    assert plan["dry_run"] and not plan["launchable"]
    assert any("Qwen/Qwen3-8B" in b for b in plan["licence_gate"]["blocked"])          # AWQ checkpoint mapped to base licence
    assert {r["benchmark"] for r in plan["staging_manifest"]} == {"gsm8k", "humaneval"}
    assert all(r["uc_paths"]["data"].startswith("/Volumes/") and r["sha256"] is None for r in plan["staging_manifest"])
    est = plan["estimates"]
    assert est["spec"] == "Qwen3-8B" and est["gpu"] == "a10g" and est["gpu_hours"] > 0 and est["usd"] == pytest.approx(est["gpu_hours"] * 2, abs=0.01)
    assert [r["items"] for r in est["per_benchmark"]] == [200, 164]
    job = json.loads((tmp_path / "o/job.json").read_text())
    task = job["tasks"][0]
    assert task["notebook_task"]["base_parameters"]["DRY_RUN"] == "true" and task["new_cluster"]["node_type_id"] == "g5.xlarge"
    nb = (tmp_path / "o/bench_notebook.py").read_text()
    compile(nb.replace("dbutils", "_d"), "nb", "exec")
    assert nb.startswith("# Databricks notebook source") and 'plan["launchable"]' in nb


def test_licence_gate_passes_only_when_everything_verified():
    reg = {"Qwen/Qwen3-8B": {"training_use": "allowed", "output_distillation": "allowed", "verified_on": "2026-12-01", "license": "Apache-2.0"}}
    by = {"gsm8k": {"verified_on": "2026-12-01", "license": "MIT"}, "humaneval": {"verified_on": None}}
    assert D.licence_gate(["Qwen/Qwen3-8B"], ["gsm8k"], reg, by)["pass"]
    g = D.licence_gate(["Qwen/Qwen3-8B"], ["gsm8k", "humaneval"], reg, by)
    assert not g["pass"] and g["blocked"] == ["benchmark humaneval: benchmark terms not yet human-verified (verified_on is null)"]
    assert not D.licence_gate(["Unknown/Model"], [], reg, by)["pass"]


def test_unknown_benchmark_and_gpu_rejected(tmp_path):
    with pytest.raises(SystemExit):
        D.main(["bench", "--serve-profile", str(PROFILE), "--benchmarks", "nope", "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        D.gpu_of({"gpu": "TPU v5"})


def _prepared(tmp, leak=False, unverified=False):
    tr = [{"prompt": f"task {i}", "response": f"def f():\n    return {i}\n", "suite": "s"} for i in range(4)]
    ho = [{"prompt": "task 0" if leak else "task h", "response": "def f():\n    return 9\n", "suite": "s"}]
    res = [{"prompt_sha256": sh(r["prompt"]), "response_sha256": sh(r["response"]), "status": "passed"} for r in tr + ho]
    res.append({"prompt_sha256": "x", "response_sha256": "y", "status": "failed"})
    if unverified:
        res[1]["status"] = "failed"
    tmp.mkdir()
    for n, rows in (("results", res), ("train", tr), ("holdout", ho)):
        (tmp / f"{n}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp / "report.json").write_text(json.dumps({"ready_for_training": True, "rows": {"train": 4, "holdout": 1}, "statuses": {"passed": 5}}))
    return tmp


def test_train_prep_emits_gated_sft_plan(tmp_path):
    rc = D.main(["train-prep", "--prepared", str(_prepared(tmp_path / "p")), "--config", str(SFT_CFG), "--out", str(tmp_path / "o")])
    plan = json.loads((tmp_path / "o/sft_plan.json").read_text())
    assert rc == 2 and not plan["launchable"] and plan["dry_run"]                 # strict licence: verified_on null
    assert all("verified" in b for b in plan["blocked"])
    v = plan["data_verification"]
    assert v["ok"] and v["leak_proof"]["overlap"] == 0 and v["verifier_pass_rate"] == pytest.approx(5 / 6)
    assert plan["job_config"]["data"].endswith("/train.jsonl") and plan["job_config"]["strict_license"] is True
    assert plan["estimate"]["memory"]["fits"]
    assert json.loads((tmp_path / "o/sft_job.json").read_text())["tasks"][0]["notebook_task"]["base_parameters"]["DRY_RUN"] == "true"


@pytest.mark.parametrize("kw,needle", [({"leak": True}, "both train and holdout"), ({"unverified": True}, "no passing execution")])
def test_train_prep_rejects_leaky_or_unverified_data(tmp_path, kw, needle):
    v = D.verify_prepared(_prepared(tmp_path / "p", **kw))
    assert not v["ok"] and any(needle in p for p in v["problems"])


def test_train_prep_rejects_report_tampering(tmp_path):
    p = _prepared(tmp_path / "p")
    (p / "report.json").write_text(json.dumps({"ready_for_training": True, "rows": {"train": 40, "holdout": 1}}))
    assert "row counts differ from report.json" in D.verify_prepared(p)["problems"]

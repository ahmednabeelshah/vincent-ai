"""Unified eval suite: seeded fresh instances, executed checkers, CIs, journals/pairing, contamination, manifest,
budget gating and the effort-router measurement. Scripted backends only: harness validation, not intelligence."""
import json
import os
from pathlib import Path

import pytest

from vincent.benchmarks.realeval import harness as H
from vincent.code_checks import check_source
from vincent.evalsuite import backends as B
from vincent.evalsuite import contamination as C
from vincent.evalsuite import instances as I
from vincent.evalsuite import runner as R
from vincent.evalsuite.__main__ import _compare, main

FAST = ["math", "science", "planning", "instruction", "factual", "calibration", "longctx"]


def sandbox_or_skip():
    probe = check_source("def f(x):\n    return x\n", ("f", [{"args": [1], "expected": 1}], "s"), 5)
    if probe.status == "skipped":
        if os.environ.get("VINCENT_REQUIRE_NAMESPACE_TEST") == "1":
            pytest.fail(probe.detail)
        pytest.skip(probe.detail)


def test_instances_are_seeded_fresh_and_eval_reserved():
    a, b = I.build(FAST, 0, 4), I.build(FAST, 0, 4)
    assert [i.id for i in a] == [i.id for i in b] and [i.messages for i in a] == [i.messages for i in b]
    c = I.build(FAST, 1, 4)
    assert len({i.id for i in a} & {i.id for i in c}) <= 1
    for inst in a:
        if inst.check == "corpus":
            assert inst.meta["template"] in I.eval_reserved_templates(inst.family) or not I.eval_reserved_templates(inst.family)
            assert inst.fresh and all("verifier" not in m["content"] for m in inst.messages)
    assert {i.suite for i in a} == set(FAST)


def test_oracle_passes_and_wrong_fails_every_checker():
    for inst in I.build(FAST, 3, 4):
        assert I.score(inst, inst.oracle).ok, inst.id
        assert not I.score(inst, "Final answer: -424242\n\\boxed{-424242}").ok or inst.check == "factual"
    fact = I.factual_suite(0, 8)
    un = [i for i in fact if not i.payload["answerable"]]
    assert un and I.score(un[0], f"Final answer: {I.ABSTAIN}").ok and not I.score(un[0], "Final answer: 1901").ok
    ans = [i for i in fact if i.payload["answerable"]][0]
    v = I.score(ans, f"Final answer: {I.ABSTAIN}")
    assert not v.ok and v.extra["outcome"] == "abstained"


def test_code_suites_run_hidden_tests_in_sandbox():
    sandbox_or_skip()
    comp = I.build(["competitive"], 0, 2)
    assert all(I.score(i, i.oracle).ok for i in comp)
    entry = comp[0].payload["verifier"]["entry_point"]
    assert not I.score(comp[0], f"```python\ndef {entry}(*a, **k):\n    return None\n```").ok
    sc = I.selfcorrect_suite(0, 3)
    assert sc and all(len(i.messages) == 3 and i.messages[1]["role"] == "assistant" for i in sc)
    assert all(I.score(i, i.oracle).ok and not I.score(i, i.messages[1]["content"]).ok for i in sc)


def test_run_report_manifest_resume_and_paired_compare(tmp_path):
    lo = R.run(B.ScriptedBackend(0.2, id="before"), FAST, tmp_path / "a", seed=5, n=6)
    hi = R.run(B.ScriptedBackend(0.95, id="after"), FAST, tmp_path / "b", seed=5, n=6)
    assert lo["complete"] and hi["evidence"]["level"] == "L0" and "NOT a measure" in hi["evidence"]["statement"]
    md = (tmp_path / "b" / "report.md").read_text()
    assert "Evidence level L0" in md and "No claim of frontier-model equivalence" in md and C.CANARY in md
    m = hi["manifest"]
    assert m["seed"] == 5 and set(m["suite_hashes"]) >= {"evalsuite", "corpus_generators"} and m["instances_sha256"]
    assert m["instances_sha256"] == lo["manifest"]["instances_sha256"]
    s = hi["summary"]
    assert s["suites"]["calibration"]["stated_confidence"]["ece"] >= 0 and "brier" in s["suites"]["calibration"]["stated_confidence"]
    assert s["suites"]["factual"]["factual"]["answerable"] > 0 and s["efficiency"]["math"]["correct_per_1k_tokens"]
    assert s["overall"]["wilson95"][0] <= s["overall"]["accuracy"] <= s["overall"]["wilson95"][1]
    again = R.run(B.ScriptedBackend(0.95, id="after"), FAST, tmp_path / "b", seed=5, n=6)     # resume: nothing re-run
    assert again["summary"] == s
    res = _compare(str(tmp_path / "a" / "journal.jsonl"), str(tmp_path / "b" / "journal.jsonl"), "before", "after")
    assert res["paired"] == s["overall"]["n"] and res["verdict"] == "improved"
    with pytest.raises(H.ConfigError):
        R.run(B.ScriptedBackend(0.95, id="after"), FAST, tmp_path / "b", seed=6, n=6)     # different plan, same dir


def test_sample_agreement_calibration(tmp_path):
    rep = R.run(B.ScriptedBackend(0.6), ["math"], tmp_path, seed=0, n=6, samples=3, corpus=None)
    agr = rep["summary"]["suites"]["math"]["sample_agreement_calibration"]
    assert agr["n"] == 6 and 0 <= agr["ece"] <= 1


def test_openai_backend_requires_flag_and_respects_budget(tmp_path):
    spec = H.ModelSpec(id="m", base_url="http://127.0.0.1:9/v1", model="m", price_in=0, price_out=0, max_tokens=64)
    with pytest.raises(B.ProviderCallsRefused):
        B.OpenAIBackend(spec, H.Budget(1, 1, 0))
    sent = []

    def fake(spec, messages, seed):
        sent.append(seed)
        return {"text": "Final answer: 1", "prompt_tokens": 10, "completion_tokens": 5}
    be = B.OpenAIBackend(spec, H.Budget(3, 10 ** 6, 0.0), allow_provider_calls=True, transport=fake)
    rep = R.run(be, ["factual"], tmp_path, seed=0, n=6, corpus=None)
    assert len(sent) == 3 and not rep["complete"] and "request cap" in rep["stopped"]
    assert rep["evidence"]["level"] == "L1" and "frontier" in rep["evidence"]["statement"]
    assert rep["budget"]["requests"] == 3


def test_cli_refuses_without_allow_provider_calls(tmp_path, capsys):
    models = tmp_path / "m.yaml"
    models.write_text("models:\n  - id: local\n    base_url: http://127.0.0.1:8000/v1\n    model: x\n"
                      "    price_per_mtok: {input: 0, output: 0}\n")
    with pytest.raises(SystemExit) as e:
        main(["run", "--models", str(models), "--out", str(tmp_path / "o"), "--suites", "math", "--n", "1"])
    assert e.value.code == 2 and "refused" in capsys.readouterr().out and not (tmp_path / "o").exists()


def test_contamination_ngram_canary_and_perturbation(tmp_path):
    insts = I.build(["math", "longctx"], 0, 3)
    leaked = C.NgramIndex.from_texts([insts[0].text])
    rep = C.ngram_report(insts, leaked)
    assert any(r["item"] == insts[0].id for r in rep["flagged_items"]) and rep["suites"]["longctx"]["flagged"] == 0
    clean = C.ngram_report(insts, C.NgramIndex.from_texts(["unrelated text " * 20]))
    assert not clean["flagged_items"]
    f = tmp_path / "corpus.jsonl"
    f.write_text(json.dumps({"prompt": "x " + C.CANARY}) + "\n")
    assert C.scan_canary([f]) == [str(f)] and C.canary_probe("..." + C.CANARY_GUID)["leaked"]
    g = C.perturbation_gap([1.0] * 30, [0.0] * 10 + [1.0] * 20)
    assert g["suspect"] and g["gap"] > 0
    assert not C.perturbation_gap([1.0, 0.0] * 10, [1.0, 0.0] * 10)["suspect"]
    out = R.perturbation(lambda: B.ScriptedBackend(0.8), ["math", "instruction"], tmp_path / "p", n=4)
    assert set(out["suites"]) == {"math", "instruction"} and out["suites"]["math"]["n_original"] == 4


def test_repo_suite_through_workspace_editor(tmp_path):
    sandbox_or_skip()
    rep = R.run(B.ScriptedBackend(1.0), ["repo"], tmp_path / "good", seed=0, n=1, corpus=None)
    assert rep["summary"]["overall"]["correct"] == 1
    rep = R.run(B.ScriptedBackend(0.0), ["repo"], tmp_path / "bad", seed=0, n=1, corpus=None)
    assert rep["summary"]["overall"]["correct"] == 0
    assert rep["manifest"]["backend"]["kind"] == "scripted"


def test_effort_router_measurement_and_gate():
    from vincent.evalsuite.router_eval import evaluate
    res = evaluate(n=60, solver_seeds=(0,))
    assert set(res["policies"]) == {"none", "low", "medium", "high", "early_stop", "auto"}
    assert "simulated" in res["label"] and isinstance(res["justified"], bool)
    saved = json.loads((Path(__file__).resolve().parents[1] / "docs/results/effort_router_eval.json").read_text())
    assert saved["justified"] is False and saved["n_tasks"] >= 200

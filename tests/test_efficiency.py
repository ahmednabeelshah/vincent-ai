"""Compute-efficiency work: code-sample selection, probe-then-escalate, query-safe compression, latency."""
import json
import random
from pathlib import Path

import numpy as np
import pytest

from vincent.benchmarks import code_selection as cs
from vincent.benchmarks import difficulty as dif
from vincent.benchmarks import fact_retention as fr
from vincent.benchmarks import reasoning_bench as rb
from vincent.benchmarks.reasoning_bench import code_reply
from vincent.code_checks import _sandbox_python, run_outputs
from vincent.memory.compression import compress, needs_antecedent, protected_sentences

ROOT = Path(__file__).resolve().parents[1]
SUITE = rb.load_suite()
TASKS = SUITE.by_id()
needs_sandbox = pytest.mark.skipif(_sandbox_python() is None, reason="sandbox unavailable")


def test_generated_inputs_are_deterministic_and_never_hidden_cases():
    for task in SUITE.tasks:
        if task["domain"] != "code":
            continue
        a, b = cs.generated_inputs(task), cs.generated_inputs(task)
        assert a == b and len(a) >= 10
        hidden = [c["args"] for c in task["contract"]["cases"][1:]]
        assert not any(x in hidden for x in a if len(json.dumps(x)) > 30)


@needs_sandbox
def test_run_outputs_reports_results_errors_and_timeouts():
    code = "def f(x):\n    if x == 1:\n        raise ValueError\n    while x == 2:\n        pass\n    return [x, x]\n"
    out = run_outputs(code, "f", [[0], [1], [2]], seconds=1.0)
    assert out == ["[0,0]", "!error", "!timeout"]
    assert run_outputs("def f(:", "f", [[0]]) == ["!error"]


@needs_sandbox
def test_selection_separates_known_wrong_programs_and_picks_plurality():
    prober = cs.Prober()
    for tid in ("merge_intervals", "balanced"):
        task = TASKS[tid]
        ref = prober.profile(task["reference"], task)
        assert ref.valid
        for c in task["cheats"]:
            p = prober.profile(c["code"], task)
            assert not p.valid or p.signature != ref.signature, c["name"]
    task = TASKS["balanced"]
    wrong = code_reply(task["cheats"][1]["code"])        # valid but behaves differently
    good = code_reply(task["reference"])
    assert cs.select([wrong, good, good], task, prober)["index"] == 1
    assert cs.select([wrong, wrong, good], task, prober)["index"] == 0   # plurality, not an oracle
    out = cs.sample_until_agreement(iter([good] * 9).__next__, task, prober, 9)
    assert out["text"] == good and out["samples"] < 9


def test_protected_compression_keeps_query_facts_and_antecedents():
    filler = ["The weather report was long and uneventful today."] * 40
    sents = filler[:20] + ["Orion was reconfigured yesterday.", "Its port is now 8443."] + filler[20:] + \
        ["The port of Vega is 9000.", "Lyra handles 8443 requests per minute."]
    q = "Which service has a port of 8443?"
    pinned = protected_sentences(q, sents)
    assert 21 in pinned and 43 in pinned
    c = compress(q, sents, budget=5)
    assert {20, 21, 43} <= set(c.kept) and c.over_budget
    assert needs_antecedent("Its port is now 8443.") and not needs_antecedent("Orion is fine.")
    loose = compress(q, sents, budget=5, protect=False)
    assert not loose.over_budget and loose.tokens <= 5


def test_unprotected_compression_matches_previous_algorithm():
    rng = random.Random(1)
    item = fr.make_item(rng, "lookup", 150)
    s, q = item["sentences"], item["query"]
    for frac in (0.05, 0.2, 0.5):
        budget = int(frac * sum(len(x.split()) for x in s))
        assert compress(q, s, budget, protect=False).kept == fr._compress_reference(q, s, budget)


def test_fact_retention_protection_helps_and_reader_is_exact_on_full_context():
    res = fr.evaluate(n_items=8, ratios=(0.05, 0.2), n_sentences=150)
    assert res["reader_accuracy_uncompressed"] == 1.0
    for rho in ("0.05", "0.2"):
        prot, unprot = res["results"]["compress_protected"][rho], res["results"]["compress_unprotected"][rho]
        assert prot["retention"] >= unprot["retention"]
        assert prot["retention"] == 1.0
        assert res["results"]["head"][rho]["retention"] <= prot["retention"]


def test_estimator_helpers():
    assert dif.auc([0.9, 0.8, 0.1], [1, 1, 0]) == 1.0
    assert dif.auc([0.1, 0.9], [1, 0]) == 0.0
    assert dif.ece([0.5] * 4, [1, 0, 1, 0]) == 0.0
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 2))
    y = (X[:, 0] + 0.3 * rng.normal(size=400) > 0).astype(float)
    w = dif._logit_fit(X, y, l2=0.1)
    assert w[1] > 1 and abs(w[2]) < w[1] / 3
    assert len(dif.prompt_features("Compute 3 + 4", "math")) == 3


def test_engine_default_is_early_stop_without_routing():
    import inspect
    from vincent.engine.engine import IntelligenceEngine
    from vincent.engine.reasoning import EFFORT
    assert inspect.signature(IntelligenceEngine.solve).parameters["effort"].default == "early_stop"
    assert EFFORT["early_stop"]["max_samples"] == 9 and not EFFORT["early_stop"]["decompose"]


def test_published_efficiency_results_are_labelled():
    data = json.loads((ROOT / "docs" / "results" / "efficiency.json").read_text())
    assert "SIMULATED" in data["label"] and "REAL" in data["label"]
    assert data["suite_sha256"] == SUITE.digest
    assert data["code_selection_sandbox"]["kind"] == "REAL"
    assert data["latency"]["kind"] == "REAL"
    assert all(r["identical_output"] for r in data["latency"]["select_history"])
    assert all(r["identical_selection_unprotected"] for r in data["latency"]["compress"])
    assert "SIMULATED" in data["routing"]["kind"]

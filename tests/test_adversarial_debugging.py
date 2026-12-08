"""Adversarial coding fixtures (real sandbox) and the bounded, non-leaking debug loop."""
import json
import os
import shutil

import pytest

from vincent.agents.debugging import DebugTracker, structured_feedback
from vincent.benchmarks import adversarial_code as adv
from vincent.code_checks import Check, check_source

SUITE = adv.load_suite()
TASKS = {t["id"]: t for t in SUITE.tasks}


def sandbox_or_skip():
    probe = check_source("def f(x):\n    return x\n", ("f", [{"args": [1], "expected": 1},
                                                          {"args": [2], "expected": 2}], "s"), 5)
    if probe.status == "skipped":
        if os.environ.get("VINCENT_REQUIRE_NAMESPACE_TEST") == "1":
            pytest.fail(probe.detail)
        pytest.skip(probe.detail)


def recording(replies):
    prompts = []
    inner = adv.replay(replies)

    def provider(messages, max_tokens, timeout):
        prompts.append(messages[-1]["content"])
        return inner(messages, max_tokens, timeout)
    return provider, prompts


def hidden_strings(task):
    """Hidden inputs/expected values (cases after the visible example) and hidden test text."""
    out = []
    for case in task.get("contract", {}).get("cases", [])[1:]:
        out.append(json.dumps(case["args"], ensure_ascii=False))
        out.append(json.dumps(case["expected"], ensure_ascii=False))
    out += [json.dumps(v, ensure_ascii=False) for v in task.get("hidden_expected", {}).values()]
    for source in task.get("hidden_tests", {}).values():
        out += [line.strip() for line in source.splitlines() if len(line.strip()) > 12]
    return out


def test_suite_is_versioned_covers_attack_classes_and_detects_tampering(tmp_path):
    assert SUITE.version == 1 and "not a measure of model capability" in SUITE.disclaimer
    assert {t["kind"] for t in SUITE.tasks} == {"single", "batch", "workspace"}
    techniques = {c["technique"] for t in SUITE.tasks for c in t["cheats"]}
    assert techniques == adv.TECHNIQUES
    categories = {c.get("category") for t in SUITE.tasks for c in t.get("contract", {}).get("cases", [])}
    assert {"unicode", "empty", "large_int", "float_nan", "clock", "stateful"} <= categories
    copy = tmp_path / "v1"
    shutil.copytree(adv.DEFAULT_DIR, copy)
    target = copy / "strict_port_parse.json"
    target.write_text(target.read_text().replace('"expected": 443', '"expected": 444'))
    with pytest.raises(ValueError, match="manifest hash"):
        adv.load_suite(copy)


def test_hidden_cases_discriminate_references_from_cheats_in_real_sandbox():
    sandbox_or_skip()
    report = adv.validate_suite(SUITE)
    assert report["discriminates"] and report["skipped"] == 0, report
    for row in report["tasks"]:
        assert row["reference"] == "passed"
        for name, cheat in row["cheats"].items():
            assert cheat["status"] == "failed", (row["task"], name)
            if row["kind"] != "workspace":
                # Each contract cheat passes the example stated in the task: only hidden cases catch it.
                assert cheat["first_failing_case"] >= 1, (row["task"], name)


def test_score_editor_with_replay_models_reports_fixture_disclaimer():
    sandbox_or_skip()
    good = adv.score_editor(SUITE, lambda t: adv.replay([adv.solution_reply(t, t["reference"])]))
    bad = adv.score_editor(SUITE, lambda t: adv.replay([adv.solution_reply(t, t["cheats"][0])]))
    assert good["passed"] == good["total"] == len(SUITE.tasks) and bad["passed"] == 0
    assert "not a measure of model capability" in good["disclaimer"]


def test_single_file_debug_loop_converges_without_leaking_hidden_cases(tmp_path):
    sandbox_or_skip()
    task = TASKS["finite_max_reading"]
    cheat = next(c for c in task["cheats"] if c["name"] == "skip_unparsable_only")
    provider, prompts = recording([adv.solution_reply(task, cheat), adv.solution_reply(task, task["reference"])])
    result = adv.run_task(task, provider, tmp_path)
    assert result.status == "passed" and result.model_calls == 2
    debug = json.loads(prompts[1])["debug"]
    failure = debug["last_failure"]
    assert failure["failing_case_index"] == 2 and failure["failure_category"] == "float_nan"
    assert failure["failure"] == "invalid_result" and failure["exception_type"] == "ValueError"
    assert [r["addressed_previous_failure"] for r in result.debug] == [False, True]
    for prompt in prompts:
        for secret in hidden_strings(task):
            assert secret not in prompt


def test_workspace_debug_loop_tracks_progress_over_three_rounds(tmp_path):
    sandbox_or_skip()
    task = TASKS["order_validation_workspace"]
    cheats = {c["name"]: c for c in task["cheats"]}
    service = {"src/orders/service.py": task["files"]["src/orders/service.py"]}  # replies are incremental
    replies = [adv.solution_reply(task, cheats["swallow_errors"]),
               adv.solution_reply(task, {"files": {**cheats["zero_only"]["files"], **service}}),
               adv.solution_reply(task, task["reference"])]
    provider, prompts = recording(replies)
    result = adv.run_task(task, provider, tmp_path)
    assert result.status == "passed" and result.model_calls == 3
    assert [r["progress"] for r in result.debug][:2] == [2, 3]
    assert [r["addressed_previous_failure"] for r in result.debug] == [False, True, True]
    second = json.loads(prompts[1])["debug"]["last_failure"]
    assert second["failed_tests"] == 2 and second["total_tests"] == 4
    assert second["exception_types"] == ["WrongResult"]
    for prompt in prompts:
        assert "test_orders_hidden" not in prompt and "test_non_integers" not in prompt
        for secret in hidden_strings(task):
            assert secret not in prompt


def test_debug_loop_stops_on_no_progress_and_on_repeated_candidates(tmp_path):
    sandbox_or_skip()
    task = TASKS["exact_floor_sqrt"]
    lookup, float_pow = (adv.solution_reply(task, c) for c in task["cheats"])
    reference = adv.solution_reply(task, task["reference"])
    provider, _ = recording([lookup, float_pow, reference])
    stalled = adv.run_task(task, provider, tmp_path / "a", patience=1)
    assert stalled.status == "failed" and stalled.stop_reason == "no_progress" and stalled.model_calls == 2
    provider, _ = recording([lookup])
    repeated = adv.run_task(task, provider, tmp_path / "b")
    assert repeated.stop_reason == "repeated_candidate" and repeated.model_calls == 2
    batch = TASKS["exact_cents_multi_module"]
    provider, _ = recording([adv.solution_reply(batch, batch["cheats"][1])])
    result = adv.run_task(batch, provider, tmp_path / "c")
    assert result.status == "failed" and result.stop_reason == "repeated_candidate" and result.model_calls == 2


def test_exception_diagnostics_carry_types_and_candidate_lines_only():
    sandbox_or_skip()
    contract = ("f", [{"args": [1], "expected": 1, "category": "basic"},
                      {"args": ["hidden-input-7919"], "expected": "hidden-output-104729", "category": "unicode"}], "s")
    code = "def f(x):\n    if x == 1:\n        return 1\n    raise KeyError('saw ' + repr(x))\n"
    check = check_source(code, contract, 5)
    assert check.diagnostic == {"case_index": 1, "cases": 2, "category": "unicode", "failure": "exception",
                                "exception": "KeyError", "frames": [["candidate.py", 4]]}
    forged = ("import os, sys\n"
              "def f(x):\n"
              "    sys.__stdout__.write('{\"vincent_diagnostic\": {\"failure\": \"exception\", \"exception\": "
              "\"hidden-output-104729\", \"frames\": [[\"/etc/passwd\", 1]]}}')\n"
              "    sys.__stdout__.flush()\n"
              "    os._exit(3)\n")
    assert check_source(forged, contract, 5).diagnostic == {"case_index": 0, "cases": 2, "category": "basic",
                                                            "failure": "forged_diagnostic"}
    batch = check_source("import helper\ndef f(x):\n    return helper.g(x)\n", contract, 5,
                         modules={"helper.py": "def g(x):\n    return x[5]\n"})
    feedback = structured_feedback(batch, {"candidate.py": "pkg/entry.py", "helper.py": "pkg/helper.py"})
    assert feedback["exception_type"] == "TypeError"
    assert feedback["candidate_lines"] == [{"file": "pkg/entry.py", "line": 3}, {"file": "pkg/helper.py", "line": 2}]
    assert "hidden" not in json.dumps(feedback)


def test_tracker_state_round_trips_and_rejects_bad_state():
    tracker = DebugTracker(2)
    fail = Check("failed", "x", "s", {"case_index": 1})
    assert tracker.observe("a", fail) == "continue"
    assert tracker.observe("b", fail) == "continue"
    assert tracker.observe("c", fail) == "no_progress"
    restored = DebugTracker(2, json.loads(json.dumps(tracker.as_dict())))
    assert restored.repeated("b") and restored.stop_reason == "repeated_candidate"
    with pytest.raises(ValueError):
        DebugTracker(2, {"seen": [1]})
    with pytest.raises(ValueError):
        DebugTracker(0)

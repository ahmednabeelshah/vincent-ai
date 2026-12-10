"""Workstream 2: durable workflow engine -- DAG validation, tool selection, evidence, crash resume, isolation."""
import json

import pytest

from vincent.agents import workflow as W


def ok_post(out, deps):
    return out.get("v") is not None, {"v": out.get("v")}


def make(tmp_path, tools_spec, stages, stats=None):
    tools = {n: W.Tool(n, fn, cost) for n, (fn, cost) in tools_spec.items()}
    return W.Engine(stages, tools, tmp_path / "j.json", stats)


def test_plan_validation(tmp_path):
    t = {"a": (lambda i, c: {"v": 1}, 1.0)}
    with pytest.raises(W.PlanError):
        make(tmp_path, t, [W.Stage("x", ["a"], ["nope"])])
    with pytest.raises(W.PlanError):
        make(tmp_path, t, [W.Stage("x", ["a"], ["y"]), W.Stage("y", ["a"], ["x"])])
    with pytest.raises(W.PlanError):
        make(tmp_path, t, [W.Stage("x", ["missing_tool"])])
    assert W.topo_order([W.Stage("b", ["a"], ["a1"]), W.Stage("a1", ["a"])]) == ["a1", "b"]


def test_false_claims_are_rejected_and_alternative_tool_used(tmp_path):
    calls = []
    tools = {"liar": (lambda i, c: calls.append("liar") or {"v": None, "status": "success!"}, 0.1),
             "honest": (lambda i, c: calls.append("honest") or {"v": 3}, 1.0)}
    eng = make(tmp_path, tools, [W.Stage("s", ["liar", "honest"], postcondition=ok_post)])
    s = eng.run()
    assert s["status"]["s"] == "done" and calls == ["liar", "honest"]
    assert [h["result"] for h in eng.j["stages"]["s"]["history"]] == ["false_claim", "verified"]
    assert eng.certificate()["complete"]


def test_transient_retry_then_switch_and_timeout(tmp_path):
    n = {"k": 0}

    def flaky(i, c):
        n["k"] += 1
        raise W.TransientToolError("blip")

    def hang(i, c):
        import time
        time.sleep(5)
    tools = {"flaky": (flaky, 1.0), "hang": (hang, 1.0), "good": (lambda i, c: {"v": 1}, 5.0)}
    eng = make(tmp_path, tools, [W.Stage("s", ["flaky", "good"], retries=2, postcondition=ok_post),
                                 W.Stage("t", ["hang", "good"], retries=0, timeout=0.3, postcondition=ok_post)])
    s = eng.run()
    assert n["k"] == 3 and s["status"] == {"s": "done", "t": "done"}
    assert eng.j["stages"]["t"]["history"][0]["detail"].startswith("timeout")


def test_failure_blocks_only_dependents(tmp_path):
    def broken(i, c):
        raise RuntimeError("permanent")
    tools = {"broken": (broken, 1.0), "good": (lambda i, c: {"v": 1}, 1.0)}
    eng = make(tmp_path, tools, [W.Stage("a", ["broken"]), W.Stage("b", ["good"], ["a"]),
                                 W.Stage("c", ["good"], postcondition=ok_post)])
    s = eng.run()
    assert s["failed"] == ["a"] and s["blocked"] == ["b"] and s["status"]["c"] == "done"
    cert = eng.certificate()
    assert cert["valid"] and not cert["complete"]


def test_crash_mid_call_resumes_without_rerunning_done_stages(tmp_path):
    effects = []
    crash = {"on": True}

    def first(i, c):
        effects.append(("first", c["idempotency_key"]))
        return {"v": 1}

    def second(i, c):
        effects.append(("second", c["idempotency_key"]))
        if crash["on"]:
            raise KeyboardInterrupt                         # BaseException: simulates the process dying mid-call
        return {"v": i["a"]["v"] + 1}
    tools = {"first": (first, 1.0), "second": (second, 1.0)}
    stages = [W.Stage("a", ["first"], postcondition=ok_post), W.Stage("b", ["second"], ["a"], postcondition=ok_post,
                                                                    max_attempts=1)]
    with pytest.raises(KeyboardInterrupt):
        make(tmp_path, tools, stages).run()
    j = json.loads((tmp_path / "j.json").read_text())
    assert j["stages"]["a"]["status"] == "done" and j["stages"]["b"]["status"] == "running"
    crash["on"] = False
    eng = make(tmp_path, tools, stages)
    s = eng.run()
    assert s["status"] == {"a": "done", "b": "done"} and s["interrupted"]["b"] == 1
    assert [e for e in effects if e[0] == "first"] == [("first", "a:1")]          # not re-executed
    assert ("second", "b:2") in effects                    # fresh idempotency key after the crash
    assert eng.j["stages"]["b"]["output"] == {"v": 2} and eng.certificate()["complete"]


def test_resume_refuses_other_plan_and_redoes_tampered_output(tmp_path):
    tools = {"t": (lambda i, c: {"v": 1}, 1.0)}
    make(tmp_path, tools, [W.Stage("a", ["t"], postcondition=ok_post)]).run()
    with pytest.raises(W.PlanError):
        make(tmp_path, tools, [W.Stage("a", ["t"], postcondition=ok_post), W.Stage("z", ["t"])])
    j = json.loads((tmp_path / "j.json").read_text())
    j["stages"]["a"]["output"] = {"v": 999}                # tamper with the stored output
    (tmp_path / "j.json").write_text(json.dumps(j))
    eng = make(tmp_path, tools, [W.Stage("a", ["t"], postcondition=ok_post)])
    assert not eng.certificate()["valid"]
    eng.run()
    assert eng.j["stages"]["a"]["output"] == {"v": 1} and eng.certificate()["complete"]


def test_ledger_tamper_detected(tmp_path):
    tools = {"t": (lambda i, c: {"v": 1}, 1.0)}
    eng = make(tmp_path, tools, [W.Stage("a", ["t"], postcondition=ok_post), W.Stage("b", ["t"], ["a"],
                                                                                   postcondition=ok_post)])
    eng.run()
    eng.j["ledger"][0]["tool"] = "other"
    assert not eng.certificate()["valid"]


def test_tool_stats_persist_and_steer_selection(tmp_path):
    stats = W.ToolStats(tmp_path / "stats.json")
    for _ in range(5):
        stats.update("liar", False)
        stats.update("honest", True)
    again = W.ToolStats(tmp_path / "stats.json")
    calls = []
    tools = {"liar": (lambda i, c: calls.append("liar") or {"v": None}, 0.5),
             "honest": (lambda i, c: calls.append("honest") or {"v": 1}, 1.0)}
    make(tmp_path, tools, [W.Stage("s", ["liar", "honest"], postcondition=ok_post)], again).run()
    assert calls == ["honest"]


def test_crash_aware_rotation_breaks_restart_livelock(tmp_path):
    """The preferred tool is slow; every run of it is cut off by a crash. The engine must rotate to the
    alternative instead of re-picking the interrupted tool on every restart until the crash-loop guard fires."""
    calls = []

    def slow(i, c):
        calls.append("slow")
        raise KeyboardInterrupt                         # process dies before the slow tool can finish

    def alt(i, c):
        calls.append("alt")
        return {"v": 7}
    tools = {"slow": (slow, 0.1), "alt": (alt, 1.0)}   # slow is cheaper, so it is preferred initially
    stages = [W.Stage("s", ["slow", "alt"], postcondition=ok_post, max_interruptions=3)]
    for _ in range(5):
        try:
            s = make(tmp_path, tools, stages).run()
            break
        except KeyboardInterrupt:
            continue
    assert s["status"]["s"] == "done" and calls == ["slow", "alt"]
    assert make(tmp_path, tools, stages).j["stages"]["s"]["interrupted_by_tool"] == {"slow": 1}

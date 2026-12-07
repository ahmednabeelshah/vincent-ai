import os, sys, random
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pytest
from vincent.agents import *
from vincent.agents.world import safe_eval, Faults
from vincent.agents.tasks import fill
from vincent.agents.coord import (MessageBus, Msg, MsgKind, Blackboard, ContractNet, LoopDetector, find_cycle)
from vincent.agents.bench import mean_ci

REG = build_registry()
ZERO = Noise(e_react=0, e_plan=0, e_exec=0)


def test_schema_validation():
    s = REG.tools["doc_get"].schema
    assert validate({"id": "d3"}, s) == []
    assert validate({"id": "x"}, s) and validate({}, s) and validate({"id": "d1", "zz": 1}, s)
    assert validate({"query": "a", "limit": 9}, REG.tools["doc_search"].schema)
    assert validate({"query": "a", "limit": True}, REG.tools["doc_search"].schema)


def test_permissions_and_unknown():
    w = World()
    with pytest.raises(ToolError) as e:
        REG.call("fs_write", {"path": "a", "content": "x"}, frozenset({"fs.read"}), w)
    assert e.value.kind == "permission"
    with pytest.raises(ToolError) as e:
        REG.call("nope", {}, ALL_GRANTS, w)
    assert e.value.kind == "unknown_tool"


@pytest.mark.parametrize("p", ["../etc/passwd", "/etc/passwd", "a/../../x", "/work/../x", "\x00", ""])
def test_path_traversal_blocked(p):
    w = World()
    with pytest.raises(ToolError):
        REG.call("fs_write", {"path": p, "content": "x"}, ALL_GRANTS, w)
    assert w.fs == {}


def test_path_inside_ok_and_readonly():
    w = World({"/work/ro/p": "x"}, ro=("/work/ro/p",))
    REG.call("fs_write", {"path": "a/../b.txt", "content": "hi"}, ALL_GRANTS, w)
    assert w.fs["/work/b.txt"] == "hi"
    with pytest.raises(ToolError):
        REG.call("fs_write", {"path": "ro/p", "content": "y"}, ALL_GRANTS, w)


def test_calc_safe():
    assert safe_eval("2+3*4") == "14" and safe_eval("7/2") == "3.5"
    for bad in ["__import__('os')", "1/0", "2**1000", "a+1", "(lambda:1)()", "x" * 300]:
        with pytest.raises(ToolError):
            safe_eval(bad)


def test_kv_docs_snapshot():
    t = make_task(1, 6)
    w = t.world()
    assert REG.call("doc_search", {"query": "station alpha", "limit": 1}, ALL_GRANTS, w)[0] == "d0"
    s = w.snapshot()
    w.kv_set("a", "1"); w.write("f", "x")
    w.restore(s)
    assert w.kv == {} and "/work/f" not in w.fs


def test_alternatives_equivalent():
    w1, w2 = World(), World()
    REG.call("kv_set", {"key": "k", "value": "v"}, ALL_GRANTS, w1)
    n, a = REG.alternative("kv_set", {"key": "k", "value": "v"})
    REG.call(n, a, ALL_GRANTS, w2)
    assert w1.kv == w2.kv
    assert REG.alternative(n, a)[0] == "kv_set"


def test_tool_selection():
    assert REG.select("write file")[0] == "fs_write"
    assert REG.select("calculate arithmetic")[0] == "calc"
    assert REG.select("search documents")[0] == "doc_search"
    assert REG.select("write file", grants=frozenset({"calc"})) == []
    assert REG.repair_name("get_value") == "kv_get"
    assert REG.repair_name("write_file") == "fs_write"


def test_suite_properties():
    ts = make_suite(60)
    assert len(ts) >= 50 and min(t.n_steps for t in ts) == 3 and max(t.n_steps for t in ts) == 20
    assert make_suite(5)[2].spec_kv == make_suite(5)[2].spec_kv   # deterministic


def test_oracle_succeeds_all_policies():
    for t in make_suite(20):
        for p in ("react", "plan_exec", "multi_agent"):
            for mon in (False, True):
                r = run_episode(t, p, mon, "off", "none", 0, noise=ZERO)
                assert r["success"], (t.tid, p)
                assert r["tool_calls"] == t.n_steps


def test_faults_without_recovery_fail_and_recovery_helps():
    ts = make_suite(24)
    ok = lambda rec, mon=True: sum(run_episode(t, "plan_exec", mon, rec, "severe", 1, noise=ZERO)["success"] for t in ts)
    assert ok("off") < ok("basic") <= ok("full")
    assert ok("full") >= len(ts) * 0.8


def test_monitoring_catches_silent_corruption():
    ts = make_suite(24)
    ok = lambda mon: sum(run_episode(t, "plan_exec", mon, "full", "severe", 2, noise=ZERO)["success"] for t in ts)
    assert ok(True) > ok(False)


def test_rollback_restores_state():
    # plan errors only: full recovery must end in the exact spec state (no stray side effects)
    ts = make_suite(30)
    n = Noise(e_react=.3, e_plan=.15, e_exec=.0)
    s = sum(run_episode(t, "plan_exec", True, "full", "none", 3, noise=n)["success"] for t in ts)
    s0 = sum(run_episode(t, "plan_exec", False, "off", "none", 3, noise=n)["success"] for t in ts)
    assert s > s0 and s >= 0.8 * len(ts)


def test_budget_and_loop_detection():
    # forced loop noise: unmonitored runs exhaust budget, monitored full recovery breaks the loop
    t = make_task(3, 10)
    class LoopNoise(Noise): pass
    import vincent.agents.policies as P
    old = P.KINDS
    P.KINDS = [("loop", 1.0)]
    try:
        n = Noise(e_react=.5, drift=0)
        r0 = [run_episode(t, "react", False, "off", "none", s, noise=n) for s in range(6)]
        r1 = [run_episode(t, "react", True, "full", "none", s, noise=n) for s in range(6)]
    finally:
        P.KINDS = old
    assert any(r["label"] == "budget_exhausted" for r in r0)
    assert all(r["tool_calls"] <= 4 * t.n_steps + 10 for r in r0)
    assert sum(r["success"] for r in r1) > sum(r["success"] for r in r0)


def test_loop_detector_and_deadlock():
    d = LoopDetector(4)
    assert [d.observe("a", 1) for _ in range(4)] == [False, False, False, True]
    d = LoopDetector(4)
    assert any([d.observe(k, 0) for k in "ababab"])
    assert find_cycle({"a": ["b"], "b": ["c"], "c": ["a"]}) is not None
    assert find_cycle({"a": ["b"], "b": ["c"], "c": []}) is None


def test_bus_blackboard_contract_net():
    bus = MessageBus(["manager", "x", "y"])
    with pytest.raises(ValueError):
        bus.send(Msg(MsgKind.BID, "x", "manager", {"task": "t"}))          # missing cost
    with pytest.raises(ValueError):
        bus.send(Msg(MsgKind.ESCALATE, "ghost", "manager", {"reason": "r"}))
    bb = Blackboard()
    cn = ContractNet({"x": frozenset({"calc"}), "y": frozenset({"calc", "kv.read"})}, bus, bb)
    assert cn.allocate("t1", "kv.read") == "y"
    assert cn.allocate("t2", "web.read") is None and cn.no_bidders == 1
    for _ in range(5):
        cn.report("t", "x", False)       # x gets a bad record -> y wins calc
    assert cn.allocate("t3", "calc") == "y"
    assert bb.ver["stats:x"] == 5 and len(bus) > 5


def test_multi_agent_uses_bus_and_beats_nothing_silently():
    r = run_episode(make_task(2, 8), "multi_agent", True, "full", "none", 0, noise=ZERO)
    assert r["success"] and r["messages"] >= 8 * 3


def test_ci_and_evaluate_shape():
    m, c = mean_ci([0.5, 0.6, 0.7])
    assert abs(m - 0.6) < 1e-9 and c > 0
    r = evaluate(make_suite(6), "react", True, "full", "moderate", [0, 1, 2])
    assert len(r["per_seed_success"]) == 3 and set(r["taxonomy"])

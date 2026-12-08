import random

import numpy as np
import pytest

from vincent.engine import IntelligenceEngine
from vincent.engine.embed import HashEmbedder
from vincent.engine.memory import HierarchicalMemory
from vincent.engine.mocks import SimSolver
from vincent.engine.reasoning import Calibrator, adaptive_consistency, beta_gt_half, safe_calc, run_tool_calls, vote
from vincent.engine.router import ModelSelector, NeuralRouter, ece
from vincent.evalab import build_suite

CLS = ["reasoning", "coding", "general"]
MAP = {"math": "reasoning", "logic": "reasoning", "code": "coding"}


def _labelled(seed, n):
    ts = build_suite(n, seed=seed)
    return [t.prompt for t in ts], [MAP.get(t.domain, "general") for t in ts]


def test_router_learns_and_generalizes_over_seeds():
    Xtr, ytr = _labelled(11, 80)
    Xva, yva = _labelled(12, 30)
    Xte, yte = _labelled(13, 40)
    r = NeuralRouter(CLS, hidden=32)
    before = r.accuracy(Xte, yte)
    hist = r.fit(Xtr, ytr, epochs=40, val=(Xva, yva))
    after = r.accuracy(Xte, yte)
    assert hist["loss"][-1] < hist["loss"][0] * 0.5
    assert after > 0.9 and after > before + 0.3
    assert 0.2 <= r.T <= 10


def test_router_online_update_and_roundtrip(tmp_path):
    r = NeuralRouter(CLS, hidden=0)
    for _ in range(30):
        r.update("tell me a story about dragons", "general", lr=0.05)
        r.update("write a python function to sort", "coding", lr=0.05)
    assert r.route("write a python function to sort")[0] == "coding"
    p = tmp_path / "r.npz"
    r.save(p)
    assert NeuralRouter.load(p).route("tell me a story about dragons")[0] == "general"


def test_calibration_reduces_ece():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.5, 1.0, 2000)
    correct = rng.random(2000) < (conf - 0.25)           # overconfident model
    cal = Calibrator().fit(conf[:1000], correct[:1000])
    assert ece([cal(c) for c in conf[1000:]], correct[1000:]) < ece(conf[1000:], correct[1000:]) * 0.5


def test_selector_prefers_cheap_when_equal_and_good_when_better():
    s = ModelSelector({"big": 1.0, "small": 0.1}, lam=0.2, seed=1)
    for _ in range(200):
        for m, p in (("big", 0.9), ("small", 0.3)):
            s.feedback("math", m, random.random() < p)
    assert s.choose("math", explore=False) == "big"
    for _ in range(300):
        s.feedback("chat", "big", random.random() < 0.9)
        s.feedback("chat", "small", random.random() < 0.9)
    assert s.choose("chat", explore=False) == "small"


def test_adaptive_consistency_stops_early():
    it = iter(["Final answer: 42"] * 10)
    r = adaptive_consistency(lambda: next(it), 9)
    assert r["answer"] == "42" and r["samples"] <= 4
    seq = iter(["Final answer: 1", "Final answer: 2", "Final answer: 1", "Final answer: 3", "Final answer: 1"] * 3)
    r2 = adaptive_consistency(lambda: next(seq), 9)
    assert r2["answer"] == "1" and r2["samples"] > r["samples"]
    assert beta_gt_half(5, 5) > 0.95 > beta_gt_half(2, 4)
    assert vote(["0.5", "1/2", "2"])[1] == 2


def test_tools_safe():
    assert safe_calc("2**10 + 3*4") == 1036
    for bad in ("__import__('os')", "2**9999", "open('x')", "[1]"):
        with pytest.raises(Exception):
            safe_calc(bad)
    assert "1036" in run_tool_calls("<tool:calculator>2**10+3*4</tool>")
    assert "ERROR" in run_tool_calls("<tool:calculator>__import__('os')</tool>")


def test_memory_rag_dedupe_decay_mmr():
    m = HierarchicalMemory(HashEmbedder(256))
    assert m.add("how to reverse a linked list in python", "iterate with prev pointer")
    assert not m.add("how to reverse a linked list in python", "iterate with prev pointer")
    m.add("binary search implementation in java", "use lo/hi/mid")
    m.add("what is the capital of france", "Paris")
    hit = m.retrieve("reverse a linked list python")
    assert hit and "linked list" in hit[0]["text"]
    assert m.retrieve("zzzz qqqq") == []
    for i in range(300):
        m.add(f"topic {i % 7} sample question number {i}", f"answer {i}")
    m.consolidate(8)
    assert len(m.summaries) == 8 and m.retrieve("reverse a linked list in python")[0]["text"].startswith("how to reverse")
    assert "[memory 1" in m.build_context("capital of france")
    old = HierarchicalMemory(HashEmbedder(256), half_life_s=10, decay_w=5)
    old.add("alpha beta gamma delta", "x", ts=0)
    assert old.retrieve("alpha beta gamma delta", now=1000, min_score=0.5) == []


def _tasks(n, seed=0):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        hard = rng.random() < 0.5
        a, b, c = (rng.randint(41, 99), rng.randint(41, 99), rng.randint(1, 50)) if hard else (rng.randint(2, 30), rng.randint(2, 30), rng.randint(1, 50))
        out.append((f"Compute {a} * {b} + {c}. Show steps then 'Final answer'.", str(a * b + c), hard))
    return out


def _run(engine, tasks, effort):
    ok = calls = 0
    for q, g, _ in tasks:
        r = engine.solve(q, effort=effort)
        ok += r.answer == g
        calls += r.calls
    return ok / len(tasks), calls / len(tasks)


def test_adaptive_compute_beats_single_call_and_saves_calls():
    tasks = _tasks(300)
    single = _run(IntelligenceEngine(SimSolver(seed=1)), tasks, "none")
    high = _run(IntelligenceEngine(SimSolver(seed=1), verifier=SimSolver(seed=9)), tasks, "high")
    med = _run(IntelligenceEngine(SimSolver(seed=1), verifier=SimSolver(seed=9)), tasks, "medium")
    low = _run(IntelligenceEngine(SimSolver(seed=1)), tasks, "low")
    assert high[0] > single[0] + 0.1 and med[0] > single[0] + 0.1
    assert single[1] == 1.0 and low[1] < 3.0           # adaptive stopping: far fewer than max samples
    easy = [t for t in tasks if not t[2]]
    eng = IntelligenceEngine(SimSolver(seed=2))
    assert _run(eng, easy, "low")[1] < 2.6              # easy prompts stop after ~2 agreeing samples


def test_auto_effort_skips_compute_for_easy_chat():
    Xtr, ytr = _labelled(21, 60)
    r = NeuralRouter(CLS, hidden=16)
    r.fit(Xtr, ytr, epochs=30)
    eng = IntelligenceEngine(SimSolver(), router=r, easy_conf=0.0, effort_router=True)
    res = eng.solve("Where does Aldric live? Aldric lives in Vostra.", effort="auto")
    assert res.effort in ("none", "low") and res.calls <= 3
    res2 = eng.solve("Prove that for all n the sum of the first n odd numbers equals n^2, given induction, then optimize the probability integral.", effort="auto")
    assert res2.effort in ("medium", "high")


def test_auto_effort_is_early_stop_unless_router_enabled(monkeypatch):
    monkeypatch.delenv("VINCENT_EFFORT_ROUTER", raising=False)
    Xtr, ytr = _labelled(21, 60)
    r = NeuralRouter(CLS, hidden=16)
    r.fit(Xtr, ytr, epochs=30)
    res = IntelligenceEngine(SimSolver(), router=r, easy_conf=0.0).solve("Where does Aldric live? Aldric lives in Vostra.", effort="auto")
    assert res.effort == "early_stop" and res.route == "general" and "effort router disabled" in " ".join(res.trace)
    monkeypatch.setenv("VINCENT_EFFORT_ROUTER", "1")
    res = IntelligenceEngine(SimSolver(), router=r, easy_conf=0.0).solve("Where does Aldric live? Aldric lives in Vostra.", effort="auto")
    assert res.effort in ("none", "low")


def test_memory_context_is_injected():
    class Echo:
        name = "echo"
        seen = []

        def generate(self, messages, max_tokens=512, temperature=0.7):
            Echo.seen.append(messages)
            return {"text": "Final answer: 1", "prompt_tokens": 1, "completion_tokens": 1}
    mem = HierarchicalMemory(HashEmbedder(256))
    mem.add("how to reverse a linked list in python", "use prev pointer")
    IntelligenceEngine(Echo(), memory=mem).solve("reverse a linked list in python", effort="none")
    assert any("verified memory" in m["content"] for m in Echo.seen[0])

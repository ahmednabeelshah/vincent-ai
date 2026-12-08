import pytest

from vincent import verifiers as V
from vincent.evalab import build_suite, run_eval, compare, regression_gate, ablate
from vincent.evalab.mocks import NoisyOracle
from vincent.evalab.runner import expert_utilization, routing_accuracy, wilson
from vincent.evalab.tasks import split_of


def test_math_verifier():
    assert V.verify_math("so \\boxed{1/2}", "0.5").ok
    assert V.verify_math("Final answer: 2x+2", "2*(x+1)").ok
    assert not V.verify_math("the answer is 2x+2", "2*(x+1)").ok          # strict: no explicit final marker
    assert V.verify_math("\\boxed{1234}", "1234").ok
    assert not V.verify_math("answer: 7", "8").ok
    assert not V.verify_math("__import__('os').system('x')", "1").ok      # never eval'd


def test_code_verifier_and_sandbox():
    r = V.verify_code("```python\ndef f(x): return x*2\n```", "assert f(2)==4\nassert f(3)==6")
    assert r.ok and r.score == 1.0
    assert V.verify_code("def f(x): return 1", "assert f(2)==4\nassert f(3)==1").score == 0.5
    assert V.run_python("while True: pass", 1.0).detail == "timeout"
    assert not V.run_python("x = 'a' * (2**31)").ok                        # memory limit
    assert "SECRET" not in V.run_python("import os;print(dict(os.environ))").meta["stdout"]
    assert not V.verify_code("def f(:", "assert 1").ok


def test_instruction_factual_halluc():
    assert V.verify_instructions("hello world", [{"type": "lowercase"}, {"type": "max_words", "n": 5}]).ok
    assert not V.verify_instructions("Hello, world", [{"type": "no_commas"}]).ok
    assert V.verify_factual("The answer is Mercury.", "Mercury").ok
    assert V.verify_hallucination("I do not know.", False).ok
    assert not V.verify_hallucination("Paris", False).ok
    assert not V.verify_hallucination("It is 9999", True, "Vostra", "x lives in Vostra").ok


def test_suite_deterministic_and_splits():
    a, b = build_suite(10), build_suite(10)
    assert [t.id for t in a] == [t.id for t in b] and [t.prompt for t in a] == [t.prompt for t in b]
    splits = {split_of(t.id) for t in build_suite(40)}
    assert splits == {"train", "dev", "heldout"}
    assert len(build_suite(10, split="heldout")) < len(a)


def test_lab_discriminates_models(tmp_path):
    tasks = build_suite(30)
    good, bad = run_eval(NoisyOracle(0.9, seed=1), tasks), run_eval(NoisyOracle(0.3, seed=2), tasks)
    assert good["overall_acc"] > bad["overall_acc"] + 0.3
    assert set(good["domains"]) == set(t.domain for t in tasks)
    c = compare(good, bad, 1000)
    assert c["overall"]["lo"] > 0
    assert regression_gate(good, bad)["passed"] and not regression_gate(bad, good)["passed"]


def test_resume(tmp_path):
    tasks = build_suite(5, domains=["math"])
    m = NoisyOracle(1.0)
    p = tmp_path / "r.jsonl"
    run_eval(m, tasks[:3], p)
    calls = []
    orig = m.generate
    m.generate = lambda t: (calls.append(t.id), orig(t))[1]
    run_eval(m, tasks, p)
    assert len(calls) == 2


def test_ablation_and_metrics():
    tasks = build_suite(20, domains=["math", "logic"])
    ab = ablate({"base": NoisyOracle(0.4, seed=3), "full": NoisyOracle(0.9, seed=4)}, tasks)
    assert ab["table"]["full"]["vs_ref"]["delta"] > 0
    assert routing_accuracy(["a", "b", "b"], ["a", "b", "a"])["acc"] == pytest.approx(2 / 3)
    u = expert_utilization([0, 1, 2, 3] * 10, 4)
    assert u["norm_entropy"] == pytest.approx(1.0) and u["dead_frac"] == 0
    assert expert_utilization([0] * 10, 4)["dead_frac"] == 0.75
    lo, hi = wilson(50, 100)
    assert lo < 0.5 < hi

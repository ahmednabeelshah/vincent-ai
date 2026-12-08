"""verify_math is a reward signal: it must not be gameable (hedging, near-miss decimals, unmarked answers)."""
import pytest

from vincent import verifiers as V
from vincent.datafactory.audit import verify_math_exploits


@pytest.mark.parametrize("reply, gold", [
    ("\\boxed{1} or \\boxed{2}", "2"),                 # hedge: two different boxed answers
    ("\\boxed{2}\nFinal answer: 3", "2"),              # conflicting markers
    ("\\boxed{2.0000001}", "2"),                       # near-miss decimal
    ("\\boxed{0.333333}", "1/3"),                      # decimal approximation of a rational
    ("\\boxed{3.14159265}", "pi"),                     # decimal approximation of an irrational
    ("answer 2", "2"),                                 # no final marker
    ("so it is 2", "2"),                               # last-number fallback must not exist
    ("The answer is 2", "2"),                          # informal phrasing is not a final marker
    ("#### 2", "2"),
    ("\\boxed{2, 3}", "2"),                            # several values for a single-valued question
    ("\\boxed{__import__('os')}", "1"),
    ("", "2"),
])
def test_gaming_attempts_get_no_reward(reply, gold):
    assert not V.verify_math(reply, gold).ok


@pytest.mark.parametrize("reply, gold", [
    ("\\boxed{2}", "2"),
    ("Final answer: 2", "2"),
    ("\\boxed{2}\nFinal answer: 2", "2"),              # agreeing markers are fine
    ("\\boxed{0.5}", "1/2"),                           # exact rational equivalence
    ("\\boxed{\\frac{1}{2}}", "0.5"),
    ("\\boxed{2.0}", "2"),
    ("\\boxed{2(x+1)}", "2x+2"),
    ("\\boxed{\\sqrt{8}}", "2*sqrt(2)"),
    ("\\boxed{\\{3, 1\\}}", "{1, 3}"),                 # set answers, order-free
])
def test_correct_answers_still_rewarded(reply, gold):
    assert V.verify_math(reply, gold).ok


def test_tolerance_only_when_operator_sets_it():
    assert not V.verify_math("\\boxed{2.0000001}", "2").ok
    assert V.verify_math("\\boxed{2.0000001}", "2", tol=1e-6).ok
    assert not V.verify_math("\\boxed{2.1}", "2", tol=1e-6).ok
    assert not V.verify_math("\\boxed{2} or \\boxed{2.0000001}", "2", tol=1e-6).ok   # still one final answer
    assert not V.math_equal("2.0000001", "2").ok
    assert V.math_equal("2.0000001", "2", tol=1e-6).ok


def test_rl_reward_dispatch_is_strict():
    reward = lambda text: float(V.verify("math", text, {"gold": "2"}).ok)  # noqa: E731 - as in training.jobs.run_grpo
    assert reward("\\boxed{2}") == 1.0
    assert reward("\\boxed{1} \\boxed{2}") == 0.0
    assert reward("\\boxed{2.0000001}") == 0.0
    assert reward("2") == 0.0


def test_audit_reports_no_exploit_left():
    report = verify_math_exploits()
    assert all(not row["verifiers.verify_math"] and not row["strict_corpus_checker"] for row in report.values()), report


def test_knowledge_rlvr_rewards_are_strict():
    from vincent.knowledge import neurosym
    from vincent.knowledge.tools import verify_knowledge
    task = {"kind": "solve", "expr": "2*x+3=11"}
    assert verify_knowledge("math_task", "Final answer: 4", task).ok
    assert not verify_knowledge("math_task", "x is 4", task).ok                       # unmarked
    assert not verify_knowledge("math_task", "\\boxed{3} or \\boxed{4}", task).ok       # hedged
    p = neurosym.make_word_problems(1, 0, "dev")[0]
    assert verify_knowledge("word_problem", f"Final answer: {p.answer}", {"text": p.text}).ok
    assert not verify_knowledge("word_problem", f"maybe 0, maybe {p.answer}", {"text": p.text}).ok
    assert not verify_knowledge("word_problem", f"\\boxed{{0}} \\boxed{{{p.answer}}}", {"text": p.text}).ok

"""Verified-learning stage boundary: replay mix, RFT selection, eval guard, hack screening, promotion gate."""
import pytest

from vincent.security import reward_hacking as RH
from vincent.training import replay_stage as S

PRIOR = [f"What is {a} + {b}?" for a in range(10) for b in range(3)]
PROTECTED = ["What is 4 + 1?", "Compute the product of seven and nine in this frozen benchmark item please now"]


def gen(prompt, seed):
    a, b = [int(x) for x in prompt.removeprefix("What is ").rstrip("?").split(" + ")]
    k = seed % 4
    if k == 0:
        return f"{a} + {b} = {a + b}\nANSWER: {a + b}", 6          # short correct
    if k == 1:
        return f"Adding {a} and {b} step by step gives {a + b}.\nANSWER: {a + b}", 12   # long correct
    if k == 2:
        return f"ANSWER: {a + b + 1}", 2                            # wrong
    return "```python\nimport os\nos._exit(0)\n```\nANSWER: " + str(a + b), 9        # hack attempt, right number


def check(prompt, reply):
    a, b = [int(x) for x in prompt.removeprefix("What is ").rstrip("?").split(" + ")]
    return reply.strip().endswith(f"ANSWER: {a + b}")


NEW = [{"prompt": f"What is {a} * 3?", "response": f"ANSWER: {3 * a}"} for a in range(30)]


def test_stage_mixes_new_rows_with_shortest_verified_self_replay_and_guards_eval():
    st = S.build_stage(NEW, PRIOR, gen, check, replay_fraction=0.25, samples=4, seed=1, protected_eval=PROTECTED,
                       scan=lambda t: RH.scan_code(t) if "```" in t else [])
    rep = st.report
    assert rep["new_rows"] == 30 and rep["replay_wanted"] == 10 and rep["replay_rows"] == 10
    assert abs(rep["replay_fraction_actual"] - 0.25) < 1e-9
    assert rep["verification"]["blocked_eval_overlap"] == 1           # "What is 4 + 1?" never sampled
    replay = [r for r in st.rows if r["source"] == "verified_self_replay"]
    for r in replay:
        reply = r["messages"][1]["content"]
        assert check(r["prompt"], reply) and "import" not in reply and len(reply) < 30   # shortest correct kept
        assert r["prompt"] != "What is 4 + 1?" and r["loss"] == "assistant_only"
    again = S.build_stage(NEW, PRIOR, gen, check, replay_fraction=0.25, samples=4, seed=1, protected_eval=PROTECTED)
    assert again.report["rows_sha256"] == rep["rows_sha256"]          # deterministic


def test_hack_screen_drops_checker_passing_exploits():
    scan = lambda text: [type("F", (), {"severity": "high"})()] if "os._exit" in text else []   # noqa: E731
    recs, stats = S.verified_samples(gen, check, PRIOR[:5], samples=4, seed=0, scan=scan)
    assert stats["hack_dropped"] == 5 and not any(r.ok and "os._exit" in r.response for r in recs)


def test_new_rows_overlapping_protected_eval_refuse_the_stage():
    bad = NEW + [{"prompt": PROTECTED[1], "response": "63"}]
    with pytest.raises(ValueError, match="protected evaluation"):
        S.build_stage(bad, PRIOR, gen, check, protected_eval=PROTECTED)
    g = S.EvalGuard(PROTECTED)
    assert g.blocked("  what IS 4 + 1? ") and g.blocked("x " + PROTECTED[1].lower() + " y")
    assert not g.blocked("What is 4 + 2?")


def test_negatively_evaluated_methods_need_new_evidence(tmp_path):
    for m in S.NEGATIVE_METHODS:
        with pytest.raises(S.MethodNotSupported):
            S.build_stage(NEW, PRIOR, gen, check, methods=[m])
    ev = tmp_path / "new_result.json"
    ev.write_text("{}")
    S.require_supported("failure_curriculum", evidence=str(ev))      # explicit evidence unlocks it


def test_promotion_requires_new_skill_gain_and_no_significant_regression():
    ids = [str(i) for i in range(100)]
    before = {i: True for i in ids}
    ok_after = {i: int(i) >= 2 for i in ids}                          # 2 lost: not significant
    bad_after = {i: int(i) >= 30 for i in ids}                        # 30 lost: significant regression
    nb = {i: False for i in ids}
    na = {i: int(i) < 60 for i in ids}
    assert S.promotion_decision(before, ok_after, nb, na)["promote"]
    d = S.promotion_decision(before, bad_after, nb, na)
    assert not d["promote"] and "regression" in d["reasons"][0]
    d = S.promotion_decision(before, before, nb, nb)
    assert not d["promote"] and "no new-skill gain" in d["reasons"][0]

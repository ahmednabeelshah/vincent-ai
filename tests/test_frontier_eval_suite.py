"""Workstream 5: frontier held-out suite -- determinism, checker validity, gameability, contamination controls."""
import hashlib
from fractions import Fraction

import pytest

from vincent.evalsuite import contamination as CT, frontier as F

INSTS = F.build(7, 6)


def test_deterministic_and_fresh_per_seed():
    a = [i.text for i in F.build(7, 6)]
    assert a == [i.text for i in INSTS]
    b = {hashlib.sha256(i.text.encode()).hexdigest() for i in F.build(8, 6)}
    assert not b & {hashlib.sha256(t.encode()).hexdigest() for t in a}
    assert len(INSTS) == 6 * len(F.FAMILIES)
    assert all(i.meta["canary"] == CT.CANARY for i in INSTS)


def test_salted_variant_keeps_schedule_but_changes_surface():
    v = F.build(7, 6, salt="x")
    assert [(i.family, i.meta["level"]) for i in v] == [(i.family, i.meta["level"]) for i in INSTS]
    assert sum(x.text != y.text for x, y in zip(v, INSTS)) == len(v)


def test_oracle_passes_everything():
    rows = F.evaluate(F.OracleBackend(), INSTS)
    assert all(r["ok"] for r in rows), [r for r in rows if not r["ok"]][:3]


def test_baselines_stay_near_chance():
    for b in (F.ShortcutBackend(), F.RandomBackend()):
        s = F.summarize(F.evaluate(b, F.build(3, 12)))
        assert s["overall"]["acc"] < 0.2, (b.id, s["overall"])
        for fam in ("code.spec", "plan.keys", "science.units", "math.recurrence"):
            assert s["by_family"][fam]["acc"] <= 0.1, (b.id, fam)


def test_deduction_unique_or_underdetermined_by_brute_force():
    rng = __import__("random").Random(0)
    for lv in (1, 3):
        g = F.gen_deduction(rng, lv, False)
        assert g["gold"] != F.UNDETERMINED and g["gold"] in g["names"]
        u = F.gen_deduction(rng, lv, True)
        assert u["underdetermined"] == (u["gold"] == F.UNDETERMINED)
    assert any(i.meta.get("underdetermined") for i in INSTS if i.family == "reason.deduction")


def test_recurrence_and_lattice_answers_recomputed():
    for i in INSTS:
        if i.family == "math.recurrence":
            a0, a1, p, q, r, m, K = i.meta["nums"]
            seq = [a0, a1]
            while len(seq) <= K:
                seq.append((p * seq[-1] + q * seq[-2] + r) % m)
            assert str(seq[K]) == i.payload["gold"]
        if i.family == "math.lattice":
            a, b, c, n, x = i.meta["nums"]
            brute = sum(1 for X in range(x + 1) for Y in range(n + 1) for Z in range(n + 1) if a * X + b * Y + c * Z == n)
            assert str(brute) == i.payload["gold"]


def test_plan_checker_rejects_invalid_and_suboptimal():
    plan = next(i for i in INSTS if i.family == "plan.keys")
    seq = plan.oracle.split("Final answer: ")[1].split("\n")[0].split(", ")
    assert F.check_plan(plan.payload, seq)[0]
    assert not F.check_plan(plan.payload, seq[::-1])[0]
    assert not F.check_plan(plan.payload, seq[:1] + seq)[0]          # repeats start -> not shortest/invalid
    short = F.ShortcutBackend().chat(plan.messages, 0, plan.id, plan, 0)["text"]
    assert not F.score(plan, short).ok                                 # lock-ignoring path fails


def test_scoring_strictness():
    u = next(i for i in INSTS if i.family == "science.units")
    gold = Fraction(u.payload["gold"])
    assert F.score(u, f"Final answer: {gold}").ok
    assert not F.score(u, f"Final answer: {float(gold) + 1e-9}").ok       # no float tolerance
    assert not F.score(u, f"The answer is {gold}").ok                     # must be marked
    loc = next(i for i in INSTS if i.family == "selfcorrect.locate")
    assert F.score(loc, f"Final answer: {loc.payload['gold_step']}; {loc.payload['gold_value']}").ok
    assert not F.score(loc, f"Final answer: {loc.payload['gold_step'] + 1}; {loc.payload['gold_value']}").ok
    code = next(i for i in INSTS if i.family == "code.spec")
    evil = f"```python\nimport os\ndef {code.payload['fn']}(*a):\n    return 1\n```"
    assert not F.score(code, evil).ok


def test_confidence_line_does_not_break_answer_and_calibration_reported():
    rows = F.evaluate(F.RandomBackend(), INSTS)
    s = F.summarize(rows)
    assert "calibration" in s and 0 <= s["calibration"]["ece"] <= 1
    assert s["efficiency"]["total_tokens"] > 0


def test_contamination_positive_control():
    """The 8-gram check must flag items whose text is in the 'training' index (and not flag fresh ones)."""
    leaked = INSTS[:5]
    idx = CT.NgramIndex.from_texts([i.text for i in leaked])
    rep = CT.ngram_report(INSTS, idx)
    flagged = {r["item"] for r in rep["flagged_items"]}
    assert {i.id for i in leaked} <= flagged
    assert not flagged - {i.id for i in leaked}


def test_unknown_family_rejected():
    with pytest.raises(ValueError):
        F.build(0, 1, families=["nope"])


def test_non_terminating_code_fails_instead_of_hanging():
    code = next(i for i in INSTS if i.family == "code.spec")
    loop = f"```python\ndef {code.payload['fn']}(*a):\n    while True:\n        pass\n```"
    v = F.score(code, loop, timeout=1.0)
    assert not v.ok and "timeout" in v.detail


def test_pure_function_executor_allows_recursion_and_helpers_but_not_imports():
    from vincent.evalsuite.comprehensive import _safe_eval_pure_function as run
    assert run("def fact(n):\n    return 1 if n < 2 else n * fact(n - 1)\n", "fact", [{"args": [5], "expected": 120}])[0]
    assert run("def h(x):\n    return x + 1\ndef g(x):\n    return h(x)\n", "g", [{"args": [1], "expected": 2}])[0]
    assert not run("import os\ndef g(x):\n    return x\n", "g", [{"args": [1], "expected": 1}])[0]
    assert not run("def g(x):\n    return open('/etc/passwd').read()\n", "g", [{"args": [1], "expected": 1}])[0]
    assert not run("def g(x):\n    return __builtins__\n", "g", [{"args": [1], "expected": 1}])[0]

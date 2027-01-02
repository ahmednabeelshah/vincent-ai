"""Fast deterministic tests for vincent.knowledge (neuro-symbolic tools)."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import random  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy import stats  # noqa: E402

from vincent.knowledge import citations, consistency, hypothesis as hyp, logic, mathsolve, neurosym, units  # noqa: E402
from vincent.knowledge.datalog import Datalog, DatalogError  # noqa: E402
from vincent.knowledge.syllogism import Cat, Member, check, valid_forms  # noqa: E402
from vincent.knowledge.tools import run_all_tool_calls, verify_knowledge  # noqa: E402


# ---------------------------------------------------------------- logic
def test_parse_precedence_and_eval():
    f = logic.parse("p -> q -> r")
    assert str(f) == "(p -> (q -> r))"
    assert logic.is_valid("~(a & b) <-> ~a | ~b")
    assert logic.entails(["p -> q", "p"], "q") and not logic.entails(["p -> q", "q"], "p")


def test_cnf_equivalent_and_tseitin_equisat():
    rng = random.Random(0)
    for _ in range(40):
        vs = ["a", "b", "c", "d"]

        def rnd(d):
            if d == 0 or rng.random() < .3:
                return logic.Var(rng.choice(vs))
            op = rng.choice([logic.And, logic.Or, logic.Implies, logic.Iff, logic.Xor, "not"])
            return logic.Not(rnd(d - 1)) if op == "not" else op(rnd(d - 1), rnd(d - 1))
        f = rnd(4)
        tt = logic.truth_table(f, vs)
        assert [v for _, v in logic.truth_table(logic.cnf(f), vs)] == [v for _, v in tt]
        assert (logic.satisfiable(f) is not None) == any(v for _, v in tt)


def test_dpll_matches_brute_force():
    rng = random.Random(1)
    for _ in range(60):
        cl = logic.random_3sat(9, 38, rng)
        r = logic.dpll(cl)
        assert r.sat == logic.brute_force_sat(cl)
        if r.sat:
            assert all(any(r.model[abs(l)] == (l > 0) for l in c) for c in cl)


def test_unsat_core_minimal():
    core = logic.minimal_unsat_core(["a", "b", "~a | c", "~c", "d"])
    assert core == [0, 2, 3]


# ---------------------------------------------------------------- syllogisms / datalog
def test_syllogism_counts():
    assert len(valid_forms(False)) == 15
    assert len(valid_forms(True)) == 24


def test_individuals():
    assert check([Cat("A", "man", "mortal"), Member("socrates", "man")], Member("socrates", "mortal")).label == "valid"
    assert check([Cat("A", "man", "mortal"), Member("socrates", "mortal")], Member("socrates", "man")).label == "unknown"
    assert check([Cat("E", "man", "god"), Member("zeus", "god")], Member("zeus", "man")).label == "contradicted"


def test_datalog_recursion_negation_proofs():
    d = Datalog("""parent(a, b). parent(b, c). parent(c, d). male(d). male(b). married(b). age(a, 80). age(b, 50).
    anc(X, Y) :- parent(X, Y). anc(X, Z) :- parent(X, Y), anc(Y, Z).
    bachelor(X) :- male(X), not married(X). older(X, Y) :- age(X, A), age(Y, B), A > B.""")
    assert [b["X"] for b in d.query("anc(a, X)")] == ["b", "c", "d"]
    assert d.facts("bachelor") == {("d",)} and d.facts("older") == {("a", "b")}
    p = d.explain("anc", "a", "d")
    assert p.height() == 3 and d.verify_proof(p)
    with pytest.raises(DatalogError):
        Datalog("p(X) :- q(X), not p(X). q(a).").run()
    with pytest.raises(DatalogError):
        Datalog("p(X, Y) :- q(X). q(a).")


# ---------------------------------------------------------------- math / units
def test_math_solvers_and_steps():
    assert mathsolve.solve_equation("2*x + 3 = 11") == [4]
    assert mathsolve.solve_system(["x + y = 10", "x - y = 2"]) == [{"x": 6, "y": 4}]
    chain = mathsolve.verify_chain(["2*x + 3 = 11", "2*x = 8", "x = 4"])
    assert all(c.ok for c in chain)
    bad = mathsolve.verify_chain(["x**2 = 4", "x = 2"])[0]
    assert not bad.ok and "lossy" in bad.detail
    assert not mathsolve.check_step("(x+1)**2", "x**2 + 1").ok
    assert mathsolve.exact_eval("1/3 + 0.25") == __import__("fractions").Fraction(7, 12)
    assert mathsolve.check_answer(mathsolve.MathTask("integrate", "2*x*cos(x**2)"), "sin(x**2) + C")
    assert mathsolve.check_answer(mathsolve.MathTask("solve", "x**2 = 9"), "x = 3, x = -3")
    assert not mathsolve.check_answer(mathsolve.MathTask("solve", "x**2 = 9"), "3")
    with pytest.raises(ValueError):
        mathsolve.safe_sympify("__import__('os')")


def test_units():
    assert units.Q(36, "km/h").to("m/s") == 10
    assert units.convert(100, "degC", "degF") == 212
    assert units.parse_unit("J/(mol*K)")[1] == units.parse_unit("kg m^2 s^-2 mol^-1 K^-1")[1]
    with pytest.raises(units.DimensionError):
        units.Q(1, "m") + units.Q(1, "s")
    assert units.check_formula("E = m*c**2", {"E": "J", "m": "kg", "c": "m/s"}).ok
    r = units.check_formula("x = v*t + exp(t)", {"x": "m", "v": "m/s", "t": "s"})
    assert not r.ok and any("exp" in i for i in r.issues)
    assert units.evaluate("m*a", {"m": "2 kg", "a": "3 m/s^2"}).to("N") == 6


# ---------------------------------------------------------------- neuro-symbolic
def test_word_problem_pipeline_dev_and_abstain():
    for p in neurosym.make_word_problems(10, 0, "dev"):
        assert neurosym.symbolic_gold(p.text) == p.answer
    p = neurosym.make_word_problems(1, 3, "dev")[0]
    v = neurosym.verify_answer(p.text, f"Final answer: {p.answer}", use_pot=True)
    assert v.correct and v.pot_agrees
    assert neurosym.verify_answer(p.text, f"Final answer: {p.answer + 1}").correct is False
    assert neurosym.verify_answer("What is the meaning of life?", "42").correct is None


def test_verified_answer_fallback():
    p = neurosym.make_word_problems(1, 5, "dev")[0]
    gen = neurosym.NoisyMockGenerator(neurosym.symbolic_gold, p_correct=0.0, seed=0)
    ans, src = neurosym.verified_answer(p.text, gen, k=2)
    assert src == "symbolic" and ans == str(p.answer)


def test_nl_syllogism():
    t = "All cats are mammals. All mammals are animals. Therefore, all cats are animals."
    assert neurosym.judge_argument(t) == "valid"
    assert neurosym.judge_argument("All cats are mammals. Some mammals are pets. Therefore, some cats are pets.") == "unknown"
    for text, valid in neurosym.make_syllogisms(8, 0, "dev"):
        assert (neurosym.judge_argument(text) == "valid") == valid


# ---------------------------------------------------------------- hypothesis testing
def test_stats_match_scipy():
    rng = np.random.default_rng(0)
    d = hyp.make_difference(0.5, 40, rng)
    assert abs(hyp.welch_t(d["a"], d["b"]).p_value - stats.ttest_ind(d["a"], d["b"], equal_var=False).pvalue) < 1e-10
    tab = [[20, 30], [35, 15]]
    assert abs(hyp.chi2_independence(tab).p_value - stats.chi2_contingency(tab, correction=False)[1]) < 1e-10
    t = hyp.make_trend(0.3, 50, rng)
    r, lr = hyp.ols(t["x"], t["y"]), stats.linregress(t["x"], t["y"])
    assert abs(r.effect - lr.slope) < 1e-10 and abs(r.p_value - lr.pvalue) < 1e-8
    assert r.ci[0] < r.effect < r.ci[1]


def test_bayes_factor_and_simpson():
    assert hyp.bf_binomial(50, 100) < 1 < hyp.bf_binomial(75, 100)
    rng = np.random.default_rng(1)
    d = hyp.make_simpson(True, 3000, rng)
    rep = hyp.stratified_analysis(d["t"], d["y"], d["z"])
    assert rep.paradox and rep.pooled_rd < 0 and rep.or_mh > 1
    assert hyp.evaluate(hyp.Hypothesis("treatment", +1), d).verdict == "supported"
    d2 = hyp.make_simpson(False, 3000, rng)
    assert not hyp.stratified_analysis(d2["t"], d2["y"], d2["z"]).paradox


# ---------------------------------------------------------------- citations / consistency
def test_citation_checker():
    p = ("According to the 2019 report, the population of Arvel was 52,000. The figure rose compared with the "
         "previous year. Separately, Brinmoor listed a revenue of 300 million dollars.")
    assert citations.check_support("The population of Arvel was 52,000 in 2019.", p).label == "supported"
    assert citations.check_support("The population of Arvel was 61,000 in 2019.", p).label == "contradicted"
    assert citations.check_support("The population of Arvel fell in 2019.", p).label == "contradicted"
    assert citations.check_support("The population of Arvel did not rise in 2019.", p).label == "contradicted"
    assert citations.check_support("The population of Corvath was 52,000 in 2019.", p).label == "unsupported"
    audit = citations.audit_citations([("The population of Arvel was 52,000 in 2019.", "s2")], {"s1": p, "s2": "Unrelated text."})
    assert audit[0].label == "misattributed" and audit[0].supporting_source == "s1"


def test_consistency_checker():
    ok = ["Arvel is red.", "The population of Brinmoor is 5000.", "Ada was born in 1900.", "Ada died in 1970."]
    assert consistency.check_consistency(ok).consistent
    cases = {
        "numeric": ok + ["The population of Brinmoor is 9000."],
        "exclusive": ok + ["Arvel is blue."],
        "negation": ok + ["Arvel is not red."],
        "temporal": ["Ada was born in 1900.", "Ada died in 1880."],
        "logical": ok + ["If Arvel is red, then Arvel is heavy.", "Arvel is not heavy."],
    }
    for kind, st in cases.items():
        rep = consistency.check_consistency(st)
        assert not rep.consistent and rep.conflicts[0].kind == kind, (kind, rep)
    cyc = consistency.check_consistency(["The flood happened before the fire.", "The fire happened before the treaty.",
                                         "The treaty happened before the flood."])
    assert cyc.conflicts[0].kind == "temporal" and cyc.conflicts[0].statements == (0, 1, 2)
    for s in consistency.make_statement_sets(12, 0, "dev"):
        assert consistency.check_consistency(s.statements).consistent == (not s.inconsistent)


# ---------------------------------------------------------------- integration
def test_tools_and_verifiers():
    out = run_all_tool_calls("<tool:sat>p; ~p</tool> <tool:units>36 km/h -> m/s</tool> <tool:calculator>2+3</tool>")
    assert "UNSAT" in out and "10 m/s" in out and "[calculator] 5" in out
    assert "INCONSISTENT" in run_all_tool_calls("<tool:dimcheck>F = m*v | F:N, m:kg, v:m/s</tool>")
    assert verify_knowledge("math_task", "Final answer: 4", {"kind": "solve", "expr": "2*x+3=11"}).ok
    p = neurosym.make_word_problems(1, 0, "dev")[0]
    assert verify_knowledge("word_problem", f"Final answer: {p.answer}", {"text": p.text}).ok
    assert verify_knowledge("word_problem", "Final answer: 1", {"text": "Unparseable?"}).detail == "abstain"

import random
import re

import pytest

from experiments.native_diagnostic_v2 import scoring, tasks as T


def test_tasks_are_deterministic_unique_and_well_formed():
    a, b = T.generate_tasks(64), T.generate_tasks(64)
    assert a == b and T.task_set_sha256(a) == T.task_set_sha256(b)
    assert T.task_set_sha256(a) != T.task_set_sha256(T.generate_tasks(64, seed=1))
    assert len({t["source"] for t in a}) == 64
    for t in a:
        assert len(set(t["options"])) == 4 and 0 <= t["answer_index"] < 4
        assert t["options"][t["answer_index"]] == T.run_snippet(t["source"])     # key is the real program output
    fams = [t["family"] for t in a]
    assert all(fams.count(f) == 8 for f in T.FAMILIES)


def test_answers_match_independent_python_execution():
    """Independent check: run each snippet in a fresh interpreter-level exec, not via run_snippet's restricted globals."""
    import contextlib
    import io
    for t in T.generate_tasks(32, seed=5):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(t["source"], {})
        assert out.getvalue().strip() == t["options"][t["answer_index"]]


def test_prompt_format_and_rotation_visits_every_letter():
    t = T.generate_tasks(8)[0]
    p = T.render_prompt(t, t["options"])
    assert p.endswith("Letter only.") and re.search(r"A:.*" + chr(10) + "B:", p, re.S)
    positions = {T.rotated(t, r)[1] for r in range(4)}
    assert positions == {0, 1, 2, 3}
    for r in range(4):
        opts, ans = T.rotated(t, r)
        assert opts[ans] == t["options"][t["answer_index"]]


def _oracle(tasks):
    table = {}
    for t in tasks:
        for r in range(4):
            opts, ans = T.rotated(t, r)
            table[T.render_prompt(t, opts)] = ans
    return lambda p: [1.0 if i == table[p] else 0.0 for i in range(4)]


def test_oracle_scores_one_and_is_evidence_above_chance():
    tasks = T.generate_tasks(64)
    rep = scoring.evaluate(tasks, _oracle(tasks))
    assert rep["forced_choice_mean"] == 1.0 and rep["evidence_above_chance"] is True
    assert rep["robust_all_rotations_correct"] == 64 and rep["content_consistent_tasks"] == 64


@pytest.mark.parametrize("letter", range(4))
def test_constant_letter_model_scores_exactly_chance(letter):
    tasks = T.generate_tasks(64)
    rep = scoring.evaluate(tasks, lambda p: [1.0 if i == letter else 0.0 for i in range(4)])
    assert rep["forced_choice_mean"] == 0.25 and rep["evidence_above_chance"] is False
    assert rep["letter_pick_counts"][T.LETTERS[letter]] == 256


def test_random_model_is_not_flagged_above_chance_across_seeds():
    tasks = T.generate_tasks(64)
    flagged = 0
    for seed in range(40):
        rng = random.Random(seed)
        rep = scoring.evaluate(tasks, lambda p: [rng.random() for _ in range(4)])
        flagged += int(rep["evidence_above_chance"])
    assert flagged <= 4          # false positive rate stays near the nominal 2.5 percent one-sided level


def test_partially_skilled_model_is_detected():
    tasks = T.generate_tasks(64)
    good = _oracle(tasks)
    rng = random.Random(3)
    rep = scoring.evaluate(tasks, lambda p: good(p) if rng.random() < 0.5 else [rng.random() for _ in range(4)])
    assert rep["forced_choice_mean"] > 0.5 and rep["evidence_above_chance"] is True


def test_token_categories_are_content_free():
    c = scoring.categorize_token
    assert (c("A"), c(" B"), c("x"), c("7"), c("12"), c("."), c(" "), c(""), c("def")) == (
        "letter_option", "letter_option", "letter_other", "digit", "digit", "punct", "whitespace", "empty", "word")


def test_generator_rejects_unbalanced_sizes():
    with pytest.raises(ValueError):
        T.generate_tasks(10)

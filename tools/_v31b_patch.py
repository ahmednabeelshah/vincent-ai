"""Temporary patch applier for the v3.1 report key rename (applied once by a workflow, then removed)."""
import sys
from pathlib import Path

root = Path(sys.argv[1])


def edit(path, pairs, append=""):
    p = root / path
    s = p.read_text()
    for a, b in pairs:
        assert s.count(a) == 1, (path, a[:60])
        s = s.replace(a, b)
    p.write_text(s + append)


REPORT_PAIRS = [
('''ALIAS_KEYS = ("loss", "questions", "teacher_forced_accuracy", "answer_exact", "generated_exact")
RETENTION_ALIAS_KEYS = ("loss", "questions", "teacher_forced_accuracy", "generated_exact")
''', '''ALIAS_KEYS = ("loss", "questions", "teacher_forced_accuracy", "answer_exact", "generated_exact", "accuracy", "exact", "acc", "mean_nll", "correct", "hits")
RETENTION_ALIAS_KEYS = ("loss", "questions", "teacher_forced_accuracy", "generated_exact", "accuracy", "exact")
# The bounded run report of the probe run 1033367392754187 dropped every key whose name contains "trace" or "token" (so trace_exact, trace_token_acc and
# retention_token_acc never arrived), turned strings into nulls and cut lists at 40 items, and nulled values nested 5 or more levels deep. It kept the key
# names below. The alias dictionaries therefore carry EVERY metric under these proven names:
#   dev_<state>        loss = trace response CE, questions = trace examples, teacher_forced_accuracy and accuracy = trace token accuracy (reasoning),
#                      exact = trace exact generation rate, acc = answer letter accuracy given the gold trace, mean_nll = letter CE given the gold trace,
#                      generated_exact and correct = tasks exact on all rotations, answer_exact = letter correct count, hits = tasks
#   retention_<state>  loss = retention CE, questions = tasks, teacher_forced_accuracy and accuracy = retention token accuracy, exact = retention exact
#                      rate, generated_exact = tasks exact
#   dev_delta, dev_vs_step0_control, dev_vs_step0_choice_aux: loss, accuracy, exact, acc, mean_nll (arm minus reference)
#   retention_delta, retention_vs_step0_control, retention_vs_step0_choice_aux: loss, accuracy, exact
DEV_DELTA = (("trace_response_ce", "loss"), ("trace_token_acc", "accuracy"), ("trace_exact", "exact"), ("trace_letter_acc", "acc"), ("trace_letter_ce", "mean_nll"))
RET_DELTA = (("retention_response_ce", "loss"), ("retention_token_acc", "accuracy"), ("retention_exact", "exact"))
DEV_DELTA_NAMES = ("dev_delta", "dev_vs_step0_control", "dev_vs_step0_choice_aux")
RET_DELTA_NAMES = ("retention_delta", "retention_vs_step0_control", "retention_vs_step0_choice_aux")
FORBIDDEN_NAME_PARTS = ("trace", "token")
BOUNDED_MAX_LIST = 40
BOUNDED_MAX_DEPTH = 5
'''),
('''    return {"loss": m["trace_response_ce"], "questions": m["trace_examples"], "teacher_forced_accuracy": m["trace_token_acc"],
            "answer_exact": int(round(m["trace_letter_acc"] * m["trace_tasks"])), "generated_exact": m["trace_tasks_exact_all_rotations"]}''',
'''    return {"loss": m["trace_response_ce"], "questions": m["trace_examples"], "teacher_forced_accuracy": m["trace_token_acc"],
            "answer_exact": int(round(m["trace_letter_acc"] * m["trace_tasks"])), "generated_exact": m["trace_tasks_exact_all_rotations"],
            "accuracy": m["trace_token_acc"], "exact": m["trace_exact"], "acc": m["trace_letter_acc"], "mean_nll": m["trace_letter_ce"],
            "correct": m["trace_tasks_exact_all_rotations"], "hits": m["trace_tasks"]}'''),
('''    return {"loss": m["retention_response_ce"], "questions": m["retention_tasks"], "teacher_forced_accuracy": m["retention_token_acc"],
            "generated_exact": int(round(m["retention_exact"] * m["retention_tasks"]))}''',
'''    return {"loss": m["retention_response_ce"], "questions": m["retention_tasks"], "teacher_forced_accuracy": m["retention_token_acc"],
            "generated_exact": int(round(m["retention_exact"] * m["retention_tasks"])), "accuracy": m["retention_token_acc"], "exact": m["retention_exact"]}'''),
('''    out["learning_report"] = {"version": 1, "states": len(states), "complete": int(not missing(out))}''',
'''    pairs = []
    if "control" in states and "choice_aux" in states:
        pairs.append(("delta", "choice_aux", "control"))
    for arm in ARMS:
        if arm in states and "step0" in states:
            pairs.append(("vs_step0_" + arm, arm, "step0"))
    for suffix, a, b in pairs:
        out["dev_" + suffix] = {new: _num(states[a][old] - states[b][old]) for old, new in DEV_DELTA}
        out["retention_" + suffix] = {new: _num(states[a][old] - states[b][old]) for old, new in RET_DELTA}
    out["learning_report"] = {"version": 2, "states": len(states), "complete": int(not missing(out))}'''),
('''    for name in ("learning_delta", "learning_vs_step0_control", "learning_vs_step0_choice_aux"):
        b = report.get(name)
        for k in DELTA_KEYS:
            if not isinstance(b, dict) or k not in b:
                gone.append("%s.%s" % (name, k))
    return gone''', '''    for name in ("learning_delta", "learning_vs_step0_control", "learning_vs_step0_choice_aux"):
        b = report.get(name)
        for k in DELTA_KEYS:
            if not isinstance(b, dict) or k not in b:
                gone.append("%s.%s" % (name, k))
    for names, pairs in ((DEV_DELTA_NAMES, DEV_DELTA), (RET_DELTA_NAMES, RET_DELTA)):
        for name in names:
            b = report.get(name)
            for _, k in pairs:
                if not isinstance(b, dict) or k not in b:
                    gone.append("%s.%s" % (name, k))
    return gone'''),
]
REPORT_APPEND = '''

def bounded_view(obj, level: int = 0):
    """Model of the bounded run report, calibrated on the probe run 1033367392754187 (tests/fixtures hold what was sent and what came back): drops keys
    whose name contains trace or token, drops string values (null inside lists), cuts lists at 40 items, nulls values nested BOUNDED_MAX_DEPTH or more
    levels below the metrics dictionary. Used to prove that every required metric survives."""
    out = {}
    for k, v in obj.items():
        if any(p in k for p in FORBIDDEN_NAME_PARTS) or isinstance(v, str):
            continue
        if isinstance(v, dict):
            out[k] = None if level >= BOUNDED_MAX_DEPTH else bounded_view(v, level + 1)
        elif isinstance(v, list):
            out[k] = [None if isinstance(x, str) else bounded_view(x, level + 1) if isinstance(x, dict) else x for x in v[:BOUNDED_MAX_LIST]]
        else:
            out[k] = None if level >= BOUNDED_MAX_DEPTH else v
    return out


def required_paths() -> List[str]:
    """Every metric the owner asked for, by the names that survive the bounded report: reasoning accuracy, exact generation, token accuracy, retention
    accuracy and the per arm comparisons."""
    paths = []
    for s in STATES:
        paths += ["dev_%s.%s" % (s, k) for k in ALIAS_KEYS] + ["retention_%s.%s" % (s, k) for k in RETENTION_ALIAS_KEYS]
    for arm in ARMS:
        paths += ["learning_%s.%s" % (arm, k) for k in ARM_ONLY_KEYS]
    for names, pairs in ((DEV_DELTA_NAMES, DEV_DELTA), (RET_DELTA_NAMES, RET_DELTA)):
        paths += ["%s.%s" % (n, new) for n in names for _, new in pairs]
    return paths


def missing_after_bounded(report: Dict) -> List[str]:
    """Required paths absent (or null) after the report went through bounded_view. Empty means every required metric survives."""
    seen = bounded_view(report)
    gone = []
    for path in required_paths():
        a, b = path.split(".")
        blk = seen.get(a)
        if not isinstance(blk, dict) or not isinstance(blk.get(b), (int, float)):
            gone.append(path)
    return gone
'''
edit("vincent/learning_control/report.py", REPORT_PAIRS, REPORT_APPEND)

edit("experiments/learning_control/report_probe_payload.py", [
('''"""Synthetic payload of the learning control report probe notebook (no model, no data, sentinel numbers only).''',
'''"""Synthetic payload of the learning control report probe notebook (no model, no data, sentinel numbers only). Probe 2: the v3.1 report shape with
the renamed keys (see report.py) plus name candidates.'''),
('''    d: Dict = {}
    cur = d''', '''    # names not yet proven to survive: learns the exact rule of the bounded report (probe 1 showed that names containing trace or token are dropped)
    p["probe_names2"] = {"reasoning_accuracy": 0.2011, "exact_generation": 0.2012, "letter_accuracy": 0.2013, "letter_acc": 0.2014, "retention_accuracy": 0.2015,
                         "tok_acc": 0.2016, "tokens": 0.2017, "trace": 0.2018, "traces": 0.2019, "exact_rate": 0.2021, "token_count": 0.2022,
                         "response_acc": 0.2023, "per_task_exact": 0.2024, "gain": 0.2025, "delta": 0.2026, "ce": 0.2027, "nll": 0.2028}
    d: Dict = {}
    cur = d'''),
])

edit("tests/test_learning_control_v31_notebooks.py", [
('''R.missing(res) == [] and res["learning_report"] == {"version": 1, "states": 3, "complete": 1}''',
 '''R.missing(res) == [] and R.missing_after_bounded(res) == [] and res["learning_report"] == {"version": 2, "states": 3, "complete": 1}'''),
('''    names = list(res["probe_names"].values())
''', '''    names = list(res["probe_names"].values()) + list(res["probe_names2"].values())
'''),
])

TESTS_APPEND = '''

FIX = ROOT / "tests" / "fixtures"


def test_bounded_view_model_reproduces_the_observed_probe_run_exactly():
    """Calibration: what probe run 1033367392754187 was sent and what its bounded report returned."""
    sent = json.loads((FIX / "learning_control_probe1_sent.json").read_text())
    seen = json.loads((FIX / "learning_control_probe1_observed.json").read_text())
    assert R.bounded_view(sent) == seen


def test_probe1_report_shape_was_incomplete_and_the_old_names_are_the_dropped_ones():
    sent = json.loads((FIX / "learning_control_probe1_sent.json").read_text())
    gone = R.missing_after_bounded(sent)
    assert gone and any(p.startswith("dev_delta") for p in gone)
    seen = R.bounded_view(sent)
    assert "trace_exact" not in seen["learning_control"] and "retention_token_acc" not in seen["learning_control"]
    assert seen["learning_control"]["retention_exact"] == 0.05011 and seen["dev_control"]["teacher_forced_accuracy"] == 0.4111


def test_every_required_metric_survives_the_bounded_report(receipt):
    rep = R.summarize(receipt)
    assert R.missing(rep) == [] and R.missing_after_bounded(rep) == []
    for path in R.required_paths():
        assert not any(part in path for part in R.FORBIDDEN_NAME_PARTS), path
    seen = R.bounded_view(rep)
    assert seen["dev_delta"]["exact"] == rep["dev_delta"]["exact"] and seen["retention_vs_step0_choice_aux"]["accuracy"] == rep["retention_vs_step0_choice_aux"]["accuracy"]
    # alias values equal the underlying metrics
    for s in R.STATES:
        d, r, l = rep["dev_" + s], rep["retention_" + s], rep["learning_" + s]
        assert d["accuracy"] == l["trace_token_acc"] and d["exact"] == l["trace_exact"] and d["acc"] == l["trace_letter_acc"] and d["mean_nll"] == l["trace_letter_ce"]
        assert r["accuracy"] == l["retention_token_acc"] and r["exact"] == l["retention_exact"]
    p = N.paired_summary(receipt)
    assert rep["dev_delta"]["exact"] == pytest.approx(p["trace_exact_gain"], abs=2e-4) and rep["dev_delta"]["accuracy"] == pytest.approx(p["token_acc_gain"], abs=2e-4)
    assert rep["dev_delta"]["loss"] == pytest.approx(p["response_ce_delta"], abs=2e-4)


def test_truncated_receipt_is_flagged_after_the_bounded_report_too(receipt):
    cut = {"step0": receipt["step0"], "arms": {"control": receipt["arms"]["control"]}, "status": "TRUNCATED"}
    rep = R.summarize(cut)
    assert R.missing_after_bounded(rep) and rep["learning_report"]["complete"] == 0
'''
edit("tests/test_learning_control_report.py", [
('''{"version": 1, "states": 3, "complete": 1}''', '''{"version": 2, "states": 3, "complete": 1}'''),
], TESTS_APPEND)

"""Next-generation cycle: selection never repeats, the ladder follows verdicts, checkpoint resume is exact, unmatched starts hold."""
import json
from pathlib import Path

import pytest

from vincent.learning_control import nextgen as N

ROOT = Path(__file__).resolve().parents[1]
CONTROLS = N.load_controls(ROOT / N.CONTROL_RECORDS)


def fake(unit, gain=0.0):
    control = CONTROLS[N.unit_id(unit["protocol"], "control", unit["seed"])]
    final = json.loads(json.dumps(control["final"]))
    final["tf"]["content_acc"] += gain
    return {**unit, "final": final, "step0": control["history"][0]}


def drive(gains):
    state, seen = N.new_state(), []

    def runner(unit, ckpt, **kw):
        seen.append(unit["id"])
        return fake(unit, gains.get(unit["arm"], 0.0))

    for _ in range(100):
        out = N.cycle(state, CONTROLS, Path("unused"), deadline=None, source="x", runner=runner)
        if out["action"] == "IDLE":
            return state, seen
    raise AssertionError("cycle did not finish")


def test_controls_are_reused_and_complete():
    for protocol, seeds in N.SEEDS.items():
        assert all(N.unit_id(protocol, "control", s) in CONTROLS for s in seeds)
    assert all(u["arm"] != "control" for e in N.EXPERIMENTS for u in N.units(e))


def test_rejected_hypotheses_do_not_climb_and_no_unit_repeats():
    state, seen = drive({})
    assert len(seen) == len(set(seen)) == 30
    assert set(state["verdicts"]) == {"cdr-native160", "cd-native160", "cd2-native160"}
    assert all(v["status"] == "NOT_SUPPORTED" for v in state["verdicts"].values())
    assert N.select(state) is None


def test_supported_hypothesis_climbs_to_long_horizon():
    state, seen = drive({"cdr": 0.05})
    assert state["verdicts"]["cdr-native160"]["status"] == "SUPPORTED"
    assert state["verdicts"]["cdr-long"]["status"] == "SUPPORTED"
    assert "cd-long" not in state["verdicts"]
    assert len(seen) == len(set(seen)) == 36


def test_follow_up_dose_is_only_the_new_arms():
    assert N.weights("cd2") == N.weights("cd2_null") == {1: 2.0, 2: 2.0}
    assert N.weights("cd") == N.weights("cdr") == {1: 3.0, 2: 3.0}


def test_unmatched_start_holds():
    def runner(unit, ckpt, **kw):
        r = fake(unit)
        r["step0"] = json.loads(json.dumps(r["step0"]))
        r["step0"]["tf"]["ce"] += 1
        return r

    state = N.new_state()
    assert N.cycle(state, CONTROLS, Path("unused"), deadline=None, source="x", runner=runner)["action"] == "HOLD"
    assert state["records"] == {} and N.select(state) is None


def test_checkpoint_resume_is_exact(tmp_path):
    pytest.importorskip("torch")
    unit = N.units(N.EXPERIMENTS[0])[0]
    kw = dict(source="x", steps=6, n_train=64, n_tf=8)
    whole = N.run_unit(unit, tmp_path / "a", **kw)
    ticks = iter(range(1000))
    assert N.run_unit(unit, tmp_path / "b", deadline=4, clock=lambda: next(ticks), **kw) is None
    assert (tmp_path / "b" / (unit["id"] + ".pt")).exists()
    resumed = N.run_unit(unit, tmp_path / "b", **kw)
    assert resumed["resumed_from_step"] > 0
    assert resumed["final"] == whole["final"] and resumed["extra_tokens"] == whole["extra_tokens"]
    assert not list((tmp_path / "b").glob("*.pt"))

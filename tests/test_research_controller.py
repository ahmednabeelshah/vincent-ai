"""The batch controller: order, verdicts, bounded retries, halting, recovery and the compact report, with a fake child."""
from vincent.learning_control import chain_plan as P
from vincent.learning_control import controller as C

P0 = {"content_acc": 0.02, "copy_acc": 0.0, "derive_acc": 0.0, "template_acc": 0.1, "tf_ce": 3.0, "ret_ce": 4.97, "step": 0}
GOOD = dict(C.CANDIDATE, step=250)


def metrics(step, resumed, curve):
    m = {k: 1 for k in P.INTEGRITY}
    m.update(step=step, resumed_from_step=resumed, steps_this_job=step - resumed, step_seconds=7.0, elapsed_s=2000.0)
    m.update({f"p{i}_{k}": v for i, p in enumerate(curve) for k, v in p.items()})
    return m


def seed_record(arm, seed, end=GOOD):
    return {"arm": arm, "seed": seed, "run_id": 1, "status": "X_COMPLETE", "quota": False, "metrics": metrics(250, 0, [P0, end])}


SEEDS = [seed_record("cdr", 0), seed_record("control", 0), seed_record("cdr", 1), seed_record("control", 1)]


def child(shift=0.0, fail=None, seen=None):
    def run(unit, deadline, expect):
        if seen is not None:
            seen.append((unit["kind"], unit["arm"], unit["seed"], expect))
        if fail and unit["kind"] in fail:
            return dict(fail[unit["kind"]]), False
        start = unit["expect"] if expect < 0 else expect
        history = [P0] if start == 0 else [P0, GOOD]
        end = dict(GOOD, step=start + 250, copy_acc=GOOD["copy_acc"] + (shift if unit["kind"] == "noise" else 0))
        r = dict(metrics(start + 250, start, history + [end]), status="COMPLETE", stage_code=6)
        del r["source_verified"]                                  # the real child never writes it
        if unit["kind"] == "noise":
            r.update(noise=1, noise_steps=250)
        return r, True
    return run


def batch(tmp_path, runner, **kw):
    kw = dict(dict(budget_s=10 ** 9, max_units=3, source_verified=1), **kw)
    return C.run_batch(tmp_path / "s", SEEDS, runner=runner, **kw)


def test_explained_noise_unlocks_the_registered_fold_then_the_chain(tmp_path):
    seen = []
    out = batch(tmp_path, child(shift=0.02, seen=seen))
    assert [s[0] for s in seen] == ["noise", "fold", "chain"] and seen[2][1:] == ("cdr", 0, 250)
    assert out["noise_verdict"] == C.VERDICT["explained"] and out["fold_verdict"] == C.VERDICT["pass"] and C.attention(out) == 0
    again = []
    batch(tmp_path, child(shift=0.02, seen=again), max_units=1)          # a later job continues from the store, nothing is redone
    assert [s[:3] for s in again] == [("chain", "control", 0)]


def test_no_fold_without_explained_noise(tmp_path):
    seen = []
    out = batch(tmp_path, child(seen=seen), max_units=2)
    assert [s[0] for s in seen] == ["noise", "chain"] and out["noise_verdict"] == C.VERDICT["not_explained"]


def test_setup_failure_retries_once_and_blocks_only_its_track(tmp_path):
    seen = []
    out = batch(tmp_path, child(fail={"noise": {"status": "HOLD", "stage_code": 1}}, seen=seen), max_units=2)
    assert [s[0] for s in seen] == ["noise", "noise", "chain"] and out["blocked_noise"] == 1 and out["halted"] == 0 and C.attention(out) == 1


def test_integrity_failure_halts_every_later_job(tmp_path):
    out = batch(tmp_path, child(fail={"noise": {"parent_unchanged": 0, "stage_code": 5}}))
    assert out["halted"] == 1 and out["units_run"] == 1
    assert batch(tmp_path, child())["units_run"] == 0


def test_budget_stops_before_a_unit_that_cannot_finish(tmp_path):
    assert batch(tmp_path, child(), budget_s=100)["units_run"] == 0


def test_interrupted_segment_is_recovered(tmp_path):
    store = tmp_path / "s"
    batch(tmp_path, child(), max_units=1)
    (store / "inflight.json").write_text('{"kind": "chain", "arm": "cdr", "seed": 0, "expect": 250, "milestone": 500}')
    seen = []
    out = batch(tmp_path, child(seen=seen), max_units=1)
    assert seen == [("chain", "cdr", 0, -1)] and out["u0_class"] == 0 and not (store / "inflight.json").exists()


def test_a_segment_run_outside_the_controller_is_adopted_and_still_serves_as_reference(tmp_path):
    adopt = [{"kind": "chain", "arm": "control", "seed": 1, "expect": 0, "milestone": 250}]

    def outside(unit, deadline, expect):
        if unit["kind"] == "chain" and unit["seed"] == 1:
            assert expect == -1
            r = dict(metrics(500, 250, [P0, GOOD, dict(GOOD, step=500)]), status="COMPLETE")
            del r["source_verified"]
            return r, True
        return child(shift=0.02)(unit, deadline, expect)

    seeds = SEEDS[:3]
    out = C.run_batch(tmp_path / "s", seeds, runner=outside, budget_s=10 ** 9, max_units=5, source_verified=1, adopt=adopt)
    assert out["units_run"] == 5 and out["blocked_chain"] == 0 and out["fold_verdict"] == C.VERDICT["pass"]


def test_render_is_compact(tmp_path):
    out = batch(tmp_path, child())
    assert len(out) < 80 and C.render(out).count("\n") <= 8 and all(isinstance(v, (int, float)) for v in out.values())

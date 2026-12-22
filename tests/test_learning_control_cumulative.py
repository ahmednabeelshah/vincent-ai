"""Cumulative chain on the stand-in testbed: points accumulate across jobs, an interrupted job is evaluated later, decisions follow the fixed rule."""
import json
from pathlib import Path

import pytest
import torch

from vincent.learning_control import campaign as CP
from vincent.learning_control import cumulative as CU
from vincent.learning_control import mechanisms as M
from vincent.learning_control import resume as R
from vincent.learning_core.arch import build_testbed
from vincent.learning_core.encoding import digit_token_ids
from vincent.learning_core.run_arm import get_tokenizer

torch.set_num_threads(1)
CFG = {"seed": 5, "n_train": 24, "max_len": 250, "bs": 2, "micro_bs": 2, "lr": 5e-4, "rehearse_n": 1, "horizon": 6, "n_tf": 4,
       "segment_steps": 2, "save_every": 1}


class Crash(RuntimeError):
    pass


def parent():
    tok = get_tokenizer()
    return M.ControlLM(build_testbed(tok, digit_token_ids(tok), seed=31, max_seq_len=256).base, ()), tok


def volumes(tmp_path: Path):
    ro = tmp_path / "parent_volume" / "ns"
    ro.mkdir(parents=True)
    (ro / CP.MARKER).write_text(json.dumps({"campaign_id": "t", "scope": "candidates", "parent_writes": False}))
    (tmp_path / "candidate_volume").mkdir()
    return ro, tmp_path / "candidate_volume" / CU.CHAIN_DIR


def run(root, ro, *, cfg=CFG, crash_at=None, **kw):
    model, tok = parent()
    calls = [0]

    def guard():
        calls[0] += 1
        if calls[0] == crash_at:
            raise Crash()

    return CU.segment(model, tok, cfg, root, ro, ro.parent, deadline=kw.pop("deadline", None), campaign_id="t", guard=guard, **kw)


def test_points_accumulate_across_jobs_and_stop_at_the_horizon(tmp_path):
    ro, root = volumes(tmp_path)
    before = sorted(p.name for p in ro.parent.rglob("*"))
    first, second, third, fourth = (run(root, ro) for _ in range(4))
    assert [r["step"] for r in (first, second, third, fourth)] == [2, 4, 6, 6]
    assert [r["points"] for r in (first, second, third, fourth)] == [1, 2, 3, 3]
    assert second["resumed_from_step"] == 2 and second["p0_content_acc"] == first["p0_content_acc"] and second["p1_tf_ce"] == first["p1_tf_ce"]
    assert third["horizon_reached"] == third["stop"] == 1 and fourth["steps_this_job"] == 0 and fourth["candidate_saved"] == 0
    assert all(r["frozen_unchanged"] == r["marker_unchanged"] == 1 for r in (first, second, third, fourth))
    assert sorted(p.name for p in ro.parent.rglob("*")) == before                     # nothing written under the parent
    assert len(R._sequences(root)) == 2


def test_two_jobs_equal_one_longer_job(tmp_path):
    ro, root = volumes(tmp_path)
    run(root, ro)
    split = run(root, ro)
    ro2, root2 = volumes(tmp_path / "b")
    one = run(root2, ro2, cfg={**CFG, "segment_steps": 4})
    assert split["p2_tf_ce"] == one["p1_tf_ce"] and split["p2_train_loss"] == one["p1_train_loss"]


def test_a_job_that_died_is_evaluated_by_the_next(tmp_path):
    ro, root = volumes(tmp_path)
    with pytest.raises(Crash):
        run(root, ro, crash_at=2)                                                     # step 1 is saved, no point for it
    res = run(root, ro)
    assert res["evaluated_late"] == 1 and res["resumed_from_step"] == 1 and res["step"] == 3
    assert res["points"] == 2 and res["p1_step"] == 1 and res["p2_step"] == 3


def test_deadline_reserve_stops_training_and_still_reports(tmp_path):
    ro, root = volumes(tmp_path)
    res = run(root, ro, deadline=100.0, finish_reserve_s=1000.0, clock=lambda: 0.0)
    assert res["steps_this_job"] == 0 and res["points"] == 0 and res["stop"] == 0


def test_refuses_without_marker_inside_parent_or_with_another_configuration(tmp_path):
    ro, root = volumes(tmp_path)
    with pytest.raises(PermissionError):
        run(root, tmp_path / "nowhere")
    with pytest.raises(PermissionError):
        run(ro.parent / "chain", ro)
    run(root, ro)
    with pytest.raises(ValueError):
        run(root, ro, cfg={**CFG, "lr": 1e-3})


def point(step, content, letter, ce=1.0, exact=0.0):
    return {"step": step, "content_acc": content, "letter_gold": letter, "full_exact": exact, "ret_ce": ce}


def test_decision_rule():
    base = point(0, 0.0, 0.25, 5.0)
    one = CU.judge([base, point(250, 0.20, 0.40, exact=0.06)], 1500)
    assert one["cumulative_improved"] == 0 and one["letter_improved"] == 1 and one["exact_improved"] == 1 and one["stop"] == 0
    assert CU.judge([base, point(250, 0.20, 0.25), point(500, 0.24, 0.25)], 1500)["cumulative_improved"] == 1
    assert CU.judge([base, point(250, 0.20, 0.25), point(500, 0.24, 0.25, 6.0)], 1500)["cumulative_improved"] == 0    # retention lost
    flat = [base, point(250, 0.20, 0.25), point(500, 0.205, 0.25), point(750, 0.20, 0.24)]
    assert CU.judge(flat, 1500)["stalled"] == 1 and CU.judge(flat[:3], 1500)["stalled"] == 0
    assert set(CU.flat([base] + [point(i, 0.1, 0.2) for i in range(1, 9)])) >= {"p0_step", "p8_step", "p4_step"}
    assert "p3_step" not in CU.flat([base] + [point(i, 0.1, 0.2) for i in range(1, 9)])
    assert not [k for k in CU.flat([base]) if "trace" in k or "token" in k]

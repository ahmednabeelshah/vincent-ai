from tests.gptoss_stack import require_gptoss_stack

require_gptoss_stack()

import json

import pytest

from vincent.distill_xarch.data import IGNORE, build_kd_example, build_sft_example
from vincent.distill_xarch.experiment import ARMS, RESULT_PATH, cached_pipeline, run_pair
from vincent.distill_xarch.train import LOSSES, ProgressiveSchedule, Stage, default_schedule, restrict


@pytest.fixture(scope="module")
def pipe():
    return cached_pipeline(0)


def test_assistant_only_loss_mask(pipe):
    world, prep, _ = pipe
    tok = world.student_tok
    it = world.items["train"][0]
    ex = build_sft_example(tok, it.prompt, it.reference)
    sup = [t for t in ex.labels if t != IGNORE]
    assert ex.labels[:ex.prompt_len] == [IGNORE] * ex.prompt_len
    assert tok.decode(sup[:-1]) == it.reference and sup[-1] == tok.eos_token_id
    assert tok.decode(ex.input_ids[:ex.prompt_len]).endswith("assistant: ")
    rec = prep["verified_train"].accepted[0].record
    kd = build_kd_example(tok, rec, weight=0.7)
    assert tok.decode([t for t in kd.labels if t != IGNORE][:-1]) == rec.response and kd.weight == 0.7
    assert len(kd.teacher_span_lp) == len(kd.spans) == len(kd.teacher_topk_lp) > 0
    assert abs(sum(kd.teacher_span_lp) - sum(rec.scores.logprobs)) < 1e-4  # spans partition the teacher's tokens


def test_reasoning_supervision_uses_only_verified_working(pipe):
    world, prep, ex = pipe
    from vincent.distill_xarch.verify import exact_answer_verifier
    for e in ex["teacher_train"]:
        assert exact_answer_verifier(world.by_id[e.item_id], e.response).correct
        assert "\n" in e.response                                   # working line + answer line, both supervised


def test_progressive_schedule():
    s = default_schedule(100)
    w0, w_mid, w_end = s.weights(0), s.weights(50), s.weights(99)
    assert w0["kd_span"] == 0 and w0["sft_verified"] == 1.0
    assert w_mid["kd_span"] == 1.0 and w_end["kd_span"] == 0.5 and w_end["ce_gold"] == 1.0
    ramp = s.weights(30)                                            # inside the 10-step ramp after stage 2 starts
    assert 0 < ramp["kd_span"] < 1.0
    assert set(w0) == set(LOSSES)
    r = restrict(s, ("ce_gold",))
    assert all(v == 0 for k, v in r.weights(60).items() if k != "ce_gold")
    with pytest.raises(ValueError):
        ProgressiveSchedule([Stage("a", 0.1, {"ce_gold": 1})], 10)
    with pytest.raises(ValueError):
        ProgressiveSchedule([Stage("a", 0.0, {"bogus": 1})], 10)


def test_joint_training_short_run(pipe):
    """Same init, same gold batches, same steps: every arm's training loss falls, and early in training the arm
    with teacher data is closer to the teacher than gold-only (that gap includes the extra verified-SFT signal; the
    recorded experiment separates it with the sft_matched arm)."""
    world, _, ex = pipe
    out = run_pair(world, ex, steps=40, seed=0)
    for arm in ARMS:
        a, b = out[arm]["train_loss_first10pct"], out[arm]["train_loss_last10pct"]
        assert b["ce_gold"] < 0.5 * a["ce_gold"]
    d = out["distill"]
    assert d["train_loss_last10pct"]["kd_span"] is not None and d["train_loss_last10pct"]["repr"] is not None
    assert out["comparison"]["span_kl"]["distill"] < out["comparison"]["span_kl"]["control"]
    assert out["init"]["final_eval"]["span_kl"] > out["comparison"]["span_kl"]["distill"]
    assert d["aligner_cosine_after"] > d["aligner_cosine_before"] + 0.2


def test_recorded_experiment_results_are_complete():
    r = json.loads(RESULT_PATH.read_text())
    assert r["config"]["steps"] >= 100 and len(r["config"]["student_seeds"]) >= 2
    p = r["pipeline"]
    assert p["rescore_check"]["passed"] == p["rescore_check"]["n"] > 0
    assert p["routing_validation"]["best"] == {"add": "teacher-alpha", "sub": "teacher-beta"}
    for s, run in r["runs"].items():
        assert set(ARMS) <= set(run) and "comparison" in run
    for k in ("span_kl", "gold_nll_per_token"):
        assert {"distill_minus_control", "distill_minus_sft_matched", "curve_mean_distill_minus_control"} <= set(r["aggregate"][k])

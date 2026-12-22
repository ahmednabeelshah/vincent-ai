"""v3.1 training evidence (job 212562168185174, run 353650053456587): the real run returned every required report metric, the deltas are
consistent with their states, and the safety invariants held. Values come from the observed fixture, never recomputed from a model."""
import json
from pathlib import Path

from vincent.learning_control import report as R

ROOT = Path(__file__).resolve().parents[1]
OBS = json.loads((ROOT / "tests" / "fixtures" / "learning_control_v31_observed.json").read_text())


def test_all_83_required_metrics_arrived_as_numbers():
    paths = R.required_paths()
    assert len(paths) == 83
    for p in paths:
        a, b = p.split(".")
        v = OBS[a][b]
        assert isinstance(v, (int, float)) and not isinstance(v, bool), p
    assert R.missing_after_bounded(OBS) == []
    assert OBS["learning_report"] == {"complete": 1, "states": 3, "version": 2}


def test_deltas_equal_their_states():
    for k in ("loss", "accuracy", "exact", "acc", "mean_nll"):
        assert abs(OBS["dev_delta"][k] - (OBS["dev_choice_aux"][k] - OBS["dev_control"][k])) < 1e-3, k
        for arm in ("control", "choice_aux"):
            assert abs(OBS["dev_vs_step0_" + arm][k] - (OBS["dev_" + arm][k] - OBS["dev_step0"][k])) < 1e-3, (arm, k)
    for k in ("loss", "accuracy", "exact"):
        assert abs(OBS["retention_delta"][k] - (OBS["retention_choice_aux"][k] - OBS["retention_control"][k])) < 1e-3, k
        for arm in ("control", "choice_aux"):
            assert abs(OBS["retention_vs_step0_" + arm][k] - (OBS["retention_" + arm][k] - OBS["retention_step0"][k])) < 1e-3, (arm, k)


def test_safety_invariants_and_claims_stay_closed():
    assert OBS["optimizer_steps"] == 320 and OBS["config"]["steps"] == 160
    assert OBS["checkpoint_writes"] == 0 and OBS["remote_bytes_written"] == 0
    assert OBS["parent_unchanged"] is True and OBS["result"]["frozen_unchanged"] is True
    assert OBS["quality_claim_allowed"] is False and OBS["promotion_allowed"] is False
    assert OBS["semantic_coefficients"] == 617426443 and OBS["peer_banks"] == 27 and OBS["expansion_blocks"] == 56
    assert OBS["elapsed_s"] < 13500


def test_observed_findings_the_docs_state():
    # trace fit improved a lot, end to end exact generation never appeared, answer letter accuracy did not meaningfully move
    assert OBS["dev_step0"]["accuracy"] < 0.1 < 0.7 < min(OBS["dev_control"]["accuracy"], OBS["dev_choice_aux"]["accuracy"])
    assert OBS["dev_step0"]["exact"] == OBS["dev_control"]["exact"] == OBS["dev_choice_aux"]["exact"] == 0
    assert abs(OBS["dev_choice_aux"]["answer_exact"] - OBS["dev_control"]["answer_exact"]) <= 1
    # the repair arm did not beat the control arm on the primary reasoning metric
    assert OBS["dev_delta"]["accuracy"] < 0 and OBS["dev_delta"]["loss"] > 0

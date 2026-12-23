"""The folded candidate is the chain's segment with only the trainer swapped: same points within float32 rounding, own directory, no recursion."""
import json
from pathlib import Path

import pytest
import torch

from vincent.learning_control import campaign as CP
from vincent.learning_control import cumulative as CU
from vincent.learning_control import folded_cumulative as FC
from vincent.learning_control import mechanisms as M
from vincent.learning_core.arch import build_testbed
from vincent.learning_core.encoding import digit_token_ids
from vincent.learning_core.run_arm import get_tokenizer
from vincent.neural_fusion.vincent_native.architecture import HeterogeneousPeerBranch

torch.set_num_threads(1)
CFG = {"seed": 5, "n_train": 24, "max_len": 250, "bs": 2, "micro_bs": 1, "lr": 5e-4, "rehearse_n": 1, "horizon": 6, "n_tf": 4,
       "segment_steps": 3, "save_every": 1}


def parent():
    tok = get_tokenizer()
    return M.ControlLM(build_testbed(tok, digit_token_ids(tok), seed=31, max_seq_len=256).base, ()), tok


def volumes(tmp_path: Path, name: str):
    ro = tmp_path / "parent_volume" / "ns"
    ro.mkdir(parents=True)
    (ro / CP.MARKER).write_text(json.dumps({"campaign_id": "t", "scope": "candidates", "parent_writes": False}))
    (tmp_path / "candidate_volume").mkdir()
    return ro, tmp_path / "candidate_volume" / name


@pytest.mark.parametrize("arm", ["cdr", "control"])
def test_folded_segment_matches_the_chain_segment(tmp_path, arm):
    cfg = dict(CFG, arm=arm)
    out = {}
    for kind, seg, name in (("chain", CU.segment, CU.chain_dir(arm, 5)), ("fold", FC.segment, FC.fold_chain_dir(arm, 5))):
        model, tok = parent()
        ro, root = volumes(tmp_path / kind, name)
        out[kind] = seg(model, tok, cfg, root, ro, ro.parent, deadline=None, campaign_id="t")
        if kind == "fold":                                    # the folded forwards are removed again (recompute keeps its own by design)
            assert not any("forward" in b.__dict__ for b in model.modules() if isinstance(b, HeterogeneousPeerBranch))
    a, b = out["chain"], out["fold"]
    assert b["folded_trainers"] == 1 and a["step"] == b["step"] == 3 and b["frozen_unchanged"] == b["marker_unchanged"] == 1
    points = [k for k in a if k[:3] in ("p0_", "p1_") and isinstance(a[k], float)]
    assert len(points) >= 20
    for k in points:                                          # measured identical to 4 decimals; 1e-4 allows one rounding flip
        assert abs(a[k] - b[k]) <= 1e-4, (k, a[k], b[k])


def test_folded_segment_refuses_a_chain_directory_and_restores_the_factory(tmp_path):
    model, tok = parent()
    ro, root = volumes(tmp_path, CU.chain_dir("control", 5))
    with pytest.raises(ValueError):
        FC.segment(model, tok, dict(CFG, arm="control"), root, ro, ro.parent, deadline=None, campaign_id="t")
    assert CP.make_trainer.__name__ == "make_trainer" and FC.fold_chain_dir("cdr", 0) != CU.chain_dir("cdr", 0)


def test_child_main_patches_and_restores_the_chain_module(tmp_path, monkeypatch):
    seen = {}

    def fake_child(argv):
        seen["segment"], seen["dir"] = CU.segment, CU.chain_dir("control", 1)
        (Path(argv[0]) / "receipt.json").write_text(json.dumps({"status": "HOLD"}))

    monkeypatch.setattr(CU, "child_main", fake_child)
    FC.child_main([str(tmp_path), "0", "0", "control", "1", "0"])
    assert seen["segment"] is FC.segment and seen["dir"] == "cumulative_cpu_v1_fold_control_s1"
    assert CU.segment is FC._CHAIN_SEGMENT and CU.chain_dir("control", 1) == "cumulative_cpu_v1_control_s1"
    assert json.loads((tmp_path / "receipt.json").read_text())["folded"] == 1


def test_noise_null_is_off_by_default_and_needs_its_own_directory(tmp_path):
    assert FC._NOISE["rel"] == 0.0 and FC.noise_chain_dir("control", 0) == "cumulative_cpu_v1_fold_noise_control_s0"
    model, tok = parent()
    ro, root = volumes(tmp_path, FC.noise_chain_dir("control", 5))
    with pytest.raises(ValueError):                           # a noise directory without the noise null switched on
        FC.segment(model, tok, dict(CFG, arm="control"), root, ro, ro.parent, deadline=None, campaign_id="t")
    FC._NOISE.update(rel=FC.GRAD_NOISE_REL)
    try:
        ro2, root2 = volumes(tmp_path / "b", FC.fold_chain_dir("control", 5))
        with pytest.raises(ValueError):                       # the null switched on but a plain folded directory
            FC.segment(model, tok, dict(CFG, arm="control"), root2, ro2, ro2.parent, deadline=None, campaign_id="t")
    finally:
        FC._NOISE.update(rel=0.0, steps=0)


def test_noise_null_perturbs_every_step_and_stays_close(tmp_path):
    cfg = dict(CFG, arm="control")
    model, tok = parent()
    ro, root = volumes(tmp_path / "f", FC.fold_chain_dir("control", 5))
    a = FC.segment(model, tok, cfg, root, ro, ro.parent, deadline=None, campaign_id="t")
    FC._NOISE.update(rel=FC.GRAD_NOISE_REL, steps=0)
    try:
        model, tok = parent()
        ro, root = volumes(tmp_path / "n", FC.noise_chain_dir("control", 5))
        b = FC.segment(model, tok, cfg, root, ro, ro.parent, deadline=None, campaign_id="t")
        steps = FC._NOISE["steps"]
    finally:
        FC._NOISE.update(rel=0.0, steps=0)
    assert steps == 3 and b["step"] == 3 and b["frozen_unchanged"] == 1
    for k in [k for k in a if k[:3] in ("p0_", "p1_") and isinstance(a[k], float)]:
        assert abs(a[k] - b[k]) <= 1e-3, (k, a[k], b[k])


def test_child_main_noise_runs_from_step_zero_only_and_marks_the_receipt(tmp_path, monkeypatch):
    seen = {}

    def fake_child(argv):
        seen["dir"], seen["rel"] = CU.chain_dir("control", 1), FC._NOISE["rel"]
        (Path(argv[0]) / "receipt.json").write_text(json.dumps({"status": "HOLD"}))

    monkeypatch.setattr(CU, "child_main", fake_child)
    with pytest.raises(ValueError):
        FC.child_main_noise([str(tmp_path), "0", "0", "control", "1", "250"])
    FC.child_main_noise([str(tmp_path), "0", "0", "control", "1", "0"])
    r = json.loads((tmp_path / "receipt.json").read_text())
    assert seen == {"dir": "cumulative_cpu_v1_fold_noise_control_s1", "rel": FC.GRAD_NOISE_REL}
    assert r["noise"] == 1 and r["folded"] == 1 and r["chain_dir"] == "cumulative_cpu_v1_fold_noise_control_s1" and FC._NOISE["rel"] == 0.0
    assert CU.chain_dir("control", 1) == "cumulative_cpu_v1_control_s1" and CU.segment is FC._CHAIN_SEGMENT

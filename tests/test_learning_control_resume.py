"""Resumable campaign on the stand-in testbed: an interrupted job plus a later job must equal one uninterrupted job, exactly. No GPU, no checkpoint."""
import json
from pathlib import Path

import pytest
import torch

from vincent.learning_control import campaign as CP
from vincent.learning_control import continuity as CT
from vincent.learning_control import custody_check as CC
from vincent.learning_control import mechanisms as M
from vincent.learning_control import parent_vault as PV
from vincent.learning_control import resume as R
from vincent.learning_core.arch import build_testbed
from vincent.learning_core.encoding import digit_token_ids
from vincent.learning_core.run_arm import get_tokenizer

torch.set_num_threads(1)
CFG = {"seed": 5, "n_train": 24, "max_len": 250, "bs": 2, "micro_bs": 2, "lr": 5e-4, "rehearse_n": 1, "milestones": [2, 4], "switch": 2, "min_horizon": 4,
       "gen_tasks": 2, "n_tf": 4, "parity_batch": 2, "resume_every": 1}


class Crash(RuntimeError):
    pass


def parent():
    tok = get_tokenizer()
    return M.ControlLM(build_testbed(tok, digit_token_ids(tok), seed=31, max_seq_len=256).base, ()), tok


def marker(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / CP.MARKER).write_text(json.dumps({"campaign_id": "t", "scope": "candidates", "parent_writes": False}))
    return path


def volumes(tmp_path: Path):
    ro, cand = marker(tmp_path / "parent_volume" / "ns"), tmp_path / "candidate_volume"
    cand.mkdir()
    return ro, cand


def run(cand, ro, *, crash_at=None, cfg=CFG, **kw):
    model, tok = parent()
    calls = [0]

    def guard():
        calls[0] += 1
        if calls[0] == crash_at:
            raise Crash()

    return CP.run_campaign(model, tok, cfg, device="cpu", deadline=kw.pop("deadline", None), custody_root=cand, marker_root=ro,
                           protected=ro.parent, campaign_id="t", guard=guard, **kw)


def final_tensors(cand):
    man, d = R.latest_state(cand, {"campaign_id": "t", "config_sha256": CP.config_sha256(CFG), "parent_params_sha256": R.params_sha256(parent()[0])})
    return R.load_state(d)


def science(res):
    return {arm: (a["milestones"], a["steps_done"], a["train_loss_last"], a["extra_examples"], a["complete"]) for arm, a in res["arms"].items()}


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ref")
    ro, cand = volumes(tmp)
    res = run(cand, ro)
    assert res["status"] == "COMPLETE" and res["scalars"]["resume_saves"] > 0 and "resume_errors" not in res["scalars"]
    return res, final_tensors(cand)


def test_saving_states_does_not_change_the_science(reference, tmp_path):
    ro, cand = volumes(tmp_path)
    plain = run(cand, ro, cfg={**CFG, "resume_every": 0})
    assert science(plain) == science(reference[0]) and not (cand / "resume").exists()


# one guard call per step: control 1-4, cdr 5-8, cdr_null 9-12. 2: control adapter stage; 7: cdr at the stage switch; 12: null arm, full stage
@pytest.mark.parametrize("crash_at", [2, 7, 12])
def test_crash_then_resume_equals_uninterrupted(reference, tmp_path, crash_at):
    ro, cand = volumes(tmp_path)
    with pytest.raises(Crash):
        run(cand, ro, crash_at=crash_at)
    res = run(cand, ro)
    assert res["scalars"]["resumed_at_step"] >= 1 and res["status"] == "COMPLETE"
    assert science(res) == science(reference[0]) and res["decision"] == reference[0]["decision"] and res["step0"] == reference[0]["step0"]
    (got, gdoc), (want, wdoc) = final_tensors(cand), reference[1]
    assert set(got) == set(want) and all(torch.equal(got[k], want[k]) for k in got)          # weights, AdamW moments, torch generator
    assert gdoc["trainer"] == wdoc["trainer"]                                                # step counts and every python generator


def test_deadline_saves_and_a_later_job_finishes(reference, tmp_path):
    ro, cand = volumes(tmp_path)
    model, tok = parent()
    now = [0.0]
    calls = [0]

    def guard():
        calls[0] += 1
        if calls[0] == 6:
            now[0] = 100.0

    first = CP.run_campaign(model, tok, CFG, device="cpu", deadline=50.0, clock=lambda: now[0], custody_root=cand, marker_root=ro, campaign_id="t", guard=guard)
    assert first["status"] == "PARTIAL" and first["arms"]["cdr"]["truncated"] == 1 and first["arms"]["cdr"]["done"] == 0
    assert first["trainable_restored"] == 1
    res = run(cand, ro)
    assert res["status"] == "COMPLETE" and science(res) == science(reference[0])


def test_resume_is_refused_for_another_configuration_and_old_state_survives_a_torn_write(tmp_path):
    ro, cand = volumes(tmp_path)
    with pytest.raises(Crash):
        run(cand, ro, crash_at=4)
    other = run(cand, ro, cfg={**CFG, "lr": 1e-3})
    assert other["status"] == "HOLD" and other["stage"] == "RESUME" and other["arms"] == {}
    dirs = sorted((cand / "resume").iterdir())
    assert len(dirs) == 2                                               # only the newest two states are kept
    f = dirs[-1] / "state.safetensors"
    b = bytearray(f.read_bytes())
    b[-1] ^= 1
    f.write_bytes(bytes(b))
    assert R.manifest_of(dirs[-1]) is None and R.manifest_of(dirs[-2]) is not None
    with pytest.raises(ValueError, match="intact"):
        R.load_state(dirs[-1])
    res = run(cand, ro)
    assert res["status"] == "COMPLETE" and res["scalars"]["resumed_at_step"] == 2      # the previous state, not the torn one


def test_custody_is_required_and_writes_stay_out_of_the_parent_location(tmp_path):
    ro, cand = volumes(tmp_path)
    res = run(cand, tmp_path / "nowhere", cfg={**CFG, "require_custody": True})
    assert res["status"] == "HOLD" and res["stage"] == "CUSTODY" and res["arms"] == {}
    model, tok = parent()
    inside = ro.parent / "candidates_inside_parent"
    inside.mkdir()
    res = CP.run_campaign(model, tok, {**CFG, "require_custody": True}, device="cpu", deadline=None, custody_root=inside, marker_root=ro,
                          protected=ro.parent, campaign_id="t")
    assert res["stage"] == "CUSTODY" and list(inside.iterdir()) == []
    with pytest.raises(PermissionError):
        CP.save_candidate(model, inside, "t", "cdr", 2, {}, marker_root=ro, protected=ro.parent)
    before = sorted(p.name for p in ro.iterdir())
    run(cand, ro, cfg={**CFG, "milestones": [2], "switch": 1, "min_horizon": 2})
    assert sorted(p.name for p in ro.iterdir()) == before               # the marker location is only read


def test_trained_inventory_excludes_probes_and_resume_states(tmp_path):
    ro, cand = volumes(tmp_path)
    model, _ = parent()
    CP.save_candidate(model, cand, "t", "cdr", 4, {"kind": "trained_candidate"}, marker_root=ro)
    CP.save_candidate(model, cand, "t", CC.PROBE_ARM, 0, {"kind": "custody_probe_not_a_trained_candidate"}, marker_root=ro)
    CP.save_candidate(model, cand, "t", "control", 4, {"kind": "continuity_probe"}, marker_root=ro)      # a probe under a real arm name
    CP.save_candidate(model, cand, "t", "cdr_null", 4, {}, marker_root=ro)                              # no kind: not admitted
    with pytest.raises(Crash):
        run(cand, ro, crash_at=3, cfg={**CFG, "seed": 5})
    assert (cand / "resume").is_dir()
    assert [(c["arm"], c["step"]) for c in CP.trained_candidates(cand, "t")] == [("cdr", 4)]
    assert CP.trained_candidates(cand, "another") == []


def test_continuity_phases_on_fresh_models_are_exact_and_not_counted_as_models(tmp_path):
    ro, cand = volumes(tmp_path)
    cfg = {"seed": 5, "n_train": 24, "max_len": 250, "bs": 2, "micro_bs": 1, "lr": 5e-4, "rehearse_n": 1, "switch": CT.SPLIT}
    model, tok = parent()
    w = CT.write_phase(model, tok, cand / CT.PROBE_DIR, ro, ro.parent, cfg, "t")
    assert w["states_saved"] == 2 and w["params_changed"] == 1 and w["marker_unchanged"] == 1
    fresh, tok = parent()
    r = CT.resume_phase(fresh, tok, cand / CT.PROBE_DIR, ro, ro.parent, cfg, "t")
    assert r["continuity_exact"] == 1 and r["model_tensors_differ"] == 0 and r["moment_tensors_differ"] == 0 and r["loss_max_abs_diff"] == 0.0
    assert (r["params_hi"], r["params_lo"]) == (w["params_hi"], w["params_lo"])
    assert all(isinstance(v, (int, float)) for v in list(w.values()) + list(r.values()))
    assert CT.inventory_facts(cand, ro, "t") == {"inventory_trained_models": 0, "custody_probe_on_disk": 0, "custody_probe_counted": 0}
    with pytest.raises(FileExistsError):
        CT.write_phase(parent()[0], tok, cand / CT.PROBE_DIR, ro, ro.parent, cfg, "t")


def test_continuity_child_fails_closed_in_public_ci(tmp_path, monkeypatch):
    monkeypatch.setenv("VINCENT_CPU_PROFILE", "github-public")
    CT.child_main([str(tmp_path), "1e18", "write"])
    r = json.loads((tmp_path / "receipt.json").read_text())
    assert r["status"] == "HOLD" and r["stage"] == "ADMISSION" and r["actual_model"] == 0 and r["parent_unchanged"] is None


def test_parent_vault_is_used_only_when_writes_to_it_are_refused(tmp_path, monkeypatch):
    original, vault = tmp_path / "original", tmp_path / "vault"
    original.mkdir()
    absent = {"parent_vault_present": 0, "parent_vault_write_denied": 0, "parent_from_vault": 0}
    assert PV.parent_source(original, vault) == (original, absent)
    with pytest.raises(PermissionError):
        PV.parent_source(original, vault, require=True)
    vault.mkdir()
    (vault / "kept").write_text("x")
    root, facts = PV.parent_source(original, vault)                     # writable vault: not enforcement, so not trusted
    assert root == original and facts["parent_vault_present"] == 1 and facts["parent_from_vault"] == 0
    with pytest.raises(PermissionError):
        PV.parent_source(original, vault, require=True)
    assert [p.name for p in vault.iterdir()] == ["kept"]                # the test file is removed again

    real = Path.open

    def refused(self, mode="r", *args, **kw):
        if "x" in mode and self.parent == vault:
            raise PermissionError(13, "denied")
        return real(self, mode, *args, **kw)

    monkeypatch.setattr(Path, "open", refused)
    root, facts = PV.parent_source(original, vault, require=True)
    assert root == vault and facts == {"parent_vault_present": 1, "parent_vault_write_denied": 1, "parent_from_vault": 1}

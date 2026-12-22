"""Progressive native campaign notebook: pins match the repository, the training implementation pins are the verified ones, no CPU torch install, fails closed
outside the private GPU job, the child never writes to the parent and only references names that exist. Never run against a model here."""
import ast
import hashlib
import json
import types
from pathlib import Path

import pytest

NB = Path(__file__).resolve().parents[1] / "notebooks/research/native_progressive_a10g_campaign_v1.py"
ROOT = NB.parents[2]
if not NB.exists():
    pytest.skip("notebook is added in its own commit", allow_module_level=True)
TRAINING_PINS = {"vincent/learning_control/lowmem.py": "2baf2212fc7fc91b8bc940b75d37bd22830c6802",
                 "vincent/learning_control/control.py": "e8042cffc231cff12db0e8d120c383bff114aa04",
                 "vincent/learning_control/native_job.py": "88f4776e0c72158aff412876da321f3bc5e85fe1",
                 "vincent/learning_control/gap.py": "bff5f1ca2ecc69a5fbe2a650b533dc0798a2427b"}


def _line(src, prefix):
    rows = [l for l in src.splitlines() if l.startswith(prefix)]
    assert len(rows) == 1
    return ast.literal_eval(rows[0][len(prefix):])


def _child(src):
    return src.split("CHILD=r'''", 1)[1].split("'''\nBUDGET_SECONDS", 1)[0]


def test_pins_match_the_repository_and_include_every_module_the_campaign_imports():
    src = NB.read_text()
    assert src.startswith("# Databricks notebook source\n")
    pins = _line(src, "PINS=")
    for must in ("vincent/learning_control/campaign.py", "vincent/learning_control/device_runtime.py", "vincent/learning_control/gap.py",
                 "vincent/learning_control/gapb.py", "vincent/learning_control/scope.py", "vincent/neural_fusion/expanded_fusion.py",
                 "vincent/learning_control/resume.py", "vincent/learning_control/parent_vault.py"):
        assert must in pins, must
    for path, pin in pins.items():
        b = (ROOT / path).read_bytes()
        assert hashlib.sha1(b"blob " + str(len(b)).encode() + bytes((0,)) + b).hexdigest() == pin, path
    for path, pin in TRAINING_PINS.items():
        assert pins[path] == pin, path


def test_no_cpu_torch_install_and_the_child_compiles_and_never_writes_the_parent():
    src = NB.read_text()
    assert "whl/cpu" not in src and "+cpu" not in src
    child = _child(src)
    tree = ast.parse(child)
    assert "write_bytes" not in child and "shutil" not in child and "os.remove" not in child and "unlink" not in child
    assert "inventory(source)==before" in child and "admit_a10g" in child and "allow_tf32=False" in child
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    import vincent.learning_control.campaign as CP
    import vincent.learning_control.device_runtime as D
    import vincent.learning_control.mechanisms as M
    for n in ("run_campaign", "flat_report"):
        assert hasattr(CP, n)
    assert hasattr(D, "admit_a10g") and hasattr(M, "ControlLM") and {"run_campaign", "flat_report", "admit_a10g", "ControlLM"} <= names


def test_configuration_matches_what_the_campaign_needs_and_has_a_budget():
    src = NB.read_text()
    cfg = _line(src, "CFG=")
    for k in ("seed", "n_train", "max_len", "bs", "micro_bs", "lr", "rehearse_n", "milestones", "switch", "min_horizon"):
        assert k in cfg, k
    assert "choice_aux" not in cfg and cfg["milestones"] == [100, 250, 500, 1000] and cfg["switch"] == 250 and cfg["min_horizon"] == 500
    assert cfg["custody_namespace"] == "native_progressive_candidates_v1" and cfg["micro_bs"] in cfg["micro_bs_options"]
    assert _line(src, "BUDGET_SECONDS=") == 16200


def test_fails_closed_outside_the_private_job(monkeypatch):
    out = []
    fake = types.SimpleNamespace(notebook=types.SimpleNamespace(exit=out.append), library=types.SimpleNamespace(restartPython=lambda: None))
    monkeypatch.setenv("VINCENT_CPU_PROFILE", "github-public")
    exec(compile(NB.read_text(), str(NB), "exec"), {"dbutils": fake, "__name__": "nb"})
    assert len(out) == 1
    payload = json.loads(out[0])
    res = payload["quality_gate"]["result"]
    assert payload["status"].startswith("NATIVE_PROGRESSIVE_A10G_CAMPAIGN_V1_HOLD") and res["actual_model"] is False
    assert res["remote_bytes_written"] == 0 and payload["quality_claim_allowed"] is False and payload["promotion_allowed"] is False
    assert payload["execution_device"] == "cuda" and res["stage"] == "SOURCE"


def test_campaign_results_travel_inside_quality_gate_result():
    """The bounded run report keeps quality_gate.result only; a sibling key would be silently lost."""
    src = NB.read_text()
    exit_line = src[src.index('dbutils.notebook.exit(json.dumps('):]
    assert '"quality_gate":{"status":status,"result":metrics}}' in exit_line
    assert 'metrics.pop("report"' not in src


def test_candidates_use_the_dedicated_volume_and_training_requires_custody():
    src = NB.read_text()
    child = _child(src)
    cfg = _line(src, "CFG=")
    assert cfg["candidate_volume"] == "/Volumes/workspace/default/vincent_candidates" and cfg["require_custody"] is True and cfg["resume_every"] == 100
    assert "protected=VOLUME," in child and "marker_root=marker_root" in child and "custody_root=root" in child
    assert 'root=volume/CAMPAIGN_ID' in child and "marker_root.mkdir" not in child
    assert cfg["require_parent_vault"] is True and cfg["parent_vault"] != cfg["candidate_volume"] and "vincent_checkpoints" not in cfg["parent_vault"]
    assert "restore_expanded_checkpoint(source/PARENT)" in child and "VOLUME/PARENT" not in child


def test_the_campaign_stops_itself_before_the_job_is_killed():
    src = NB.read_text()
    child = _child(src)
    assert _line(src, "CFG=")["finish_reserve_s"] >= 600
    assert 'deadline=deadline-float(cfg["finish_reserve_s"])' in child
    assert 'require(time.monotonic()<deadline,"deadline")' in child and "timeout=max(1,deadline-time.monotonic())" in src      # hard limit stays

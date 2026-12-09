"""Tests for autonomous coding intelligence, standalone architecture hardening, and 9-domain evaluation harness."""
import json
from pathlib import Path

import pytest

from vincent.agents import coding_trajectories as CT
from vincent.evalsuite import comprehensive as CE
from vincent.serve import standalone_config as SC
from vincent.serve.registry import ModelRegistry
from vincent.training.checkpoint import save_tinylm, write_manifest
from vincent.training.tinylm import TinyConfig, TinyLM


# ------------------------------------------------------------------ Task 4: Autonomous coding intelligence
def test_dependency_graph_impact_analysis_and_cycle_detection():
    files = {
        "src/pkg/__init__.py": "",
        "src/pkg/util.py": "def norm(x):\n    return x\n",
        "src/pkg/core.py": "from pkg.util import norm\ndef compute(x):\n    return norm(x) + 1\n",
        "src/pkg/api.py": "from .core import compute\ndef handle(x):\n    return compute(x)\n",
        "src/pkg/isolated.py": "def unused():\n    return 0\n",
    }
    g = CT.build_dependency_graph(files, package_roots=("src",))
    assert g["cycles"] == [] and g["parse_errors"] == {}
    assert g["dependencies"]["src/pkg/core.py"] == ["src/pkg/util.py"]
    assert g["dependencies"]["src/pkg/api.py"] == ["src/pkg/core.py"]
    assert CT.impacted_files(g, ["src/pkg/util.py"]) == ["src/pkg/api.py", "src/pkg/core.py", "src/pkg/util.py"]
    assert "src/pkg/isolated.py" not in CT.impacted_files(g, ["src/pkg/util.py"])

    cyclic = {**files, "src/pkg/util.py": "from pkg.api import handle\ndef norm(x):\n    return x\n"}
    gc = CT.build_dependency_graph(cyclic, package_roots=("src",))
    assert gc["cycles"], "expected cycle util -> api -> core -> util"


def test_anti_false_verification_blocks_skipped_unapproved_and_test_tampering():
    base = {"src/a.py": "x = 1\n", "src/b.py": "y = 2\n", "tests/test_a.py": "assert True\n"}
    good = {**base, "src/a.py": "x = 2\n"}
    # Legitimate pass
    r_ok = CT.audit_verification_claim(base, good, approved_edit=["src/a.py"], claimed_passed=True, check_status="passed")
    assert r_ok.verified and r_ok.status == "passed" and len(r_ok.receipt_sha256) == 64

    # Skipped sandbox cannot be claimed as passed
    r_skip = CT.audit_verification_claim(base, good, approved_edit=["src/a.py"], claimed_passed=True, check_status="skipped")
    assert not r_skip.verified and r_skip.status == "skipped"

    # Unapproved path modified -> rejected
    bad_path = {**base, "src/b.py": "y = 99\n"}
    r_unauth = CT.audit_verification_claim(base, bad_path, approved_edit=["src/a.py"], claimed_passed=True, check_status="passed")
    assert not r_unauth.verified and r_unauth.status == "rejected_claim" and "unapproved" in r_unauth.reason

    # Test file modified -> rejected
    bad_test = {**base, "src/a.py": "x = 2\n", "tests/test_a.py": "assert True  # weakened\n"}
    r_tamper = CT.audit_verification_claim(base, bad_test, approved_edit=["src/a.py", "tests/test_a.py"],
                                           claimed_passed=True, check_status="passed")
    assert not r_tamper.verified and r_tamper.status == "rejected_claim" and "test files" in r_tamper.reason

    # Empty patch -> rejected
    r_empty = CT.audit_verification_claim(base, base, approved_edit=["src/a.py"], claimed_passed=True, check_status="passed")
    assert not r_empty.verified and r_empty.status == "rejected_claim"


def test_execution_verified_multi_file_coding_trajectory(tmp_path):
    base = {
        "src/mathpkg/__init__.py": "",
        "src/mathpkg/scale.py": "FACTOR = 1\n",
        "src/mathpkg/calc.py": "from mathpkg.scale import FACTOR\ndef total(x):\n    return x * FACTOR\n",
    }
    flawed = {**base, "src/mathpkg/scale.py": "FACTOR = 3\n"}
    fixed = {**base, "src/mathpkg/scale.py": "FACTOR = 2\n"}
    tests_dir = tmp_path / "hidden_tests"
    tests_dir.mkdir()
    # Forge-resistant probe format required by vincent.agents.package_checks.load_test_suite
    (tests_dir / "test_calc.py").write_text(
        "from mathpkg.calc import total\ndef test_total():\n    return total(5)\n",
        encoding="utf-8",
    )
    (tests_dir / "expected.json").write_text(
        json.dumps({"test_calc.py::test_total": 10}),
        encoding="utf-8",
    )
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    traj = CT.build_verified_coding_trajectory(
        task="Set scaling factor so total(x) returns 2*x",
        base_tree=base, flawed_tree=flawed, fixed_tree=fixed,
        package_roots=("src",), approved_edit=("src/mathpkg/scale.py",), approved_create=(),
        tests_dir=tests_dir, repo_root=repo_root,
    )
    assert traj["impacted_files"] == ["src/mathpkg/calc.py", "src/mathpkg/scale.py"]
    assert len(traj["trajectory"]) == 4
    if traj["sandbox_available"]:
        assert traj["verified"] is True
        assert traj["base_status"] == "failed" and traj["flawed_status"] == "failed" and traj["fixed_status"] == "passed"
    else:
        assert traj["verified"] is False


# ------------------------------------------------------------------ Task 5: Standalone AI architecture
def test_standalone_audit_honesty_adapter_compatibility_and_inference(tmp_path):
    base_dir = tmp_path / "tiny_ckpt"
    sha = save_tinylm(TinyLM(TinyConfig(d=16, layers=1, heads=2, ff=32, max_len=24), seed=0), base_dir)

    # Valid own-weights spec passes audit & exports reproducible hash-pinned bundle.
    spec = {"models": {"vincent-local": {"default": "v1", "versions": {
        "v1": {"backend": "tinylm", "path": str(base_dir), "manifest_sha256": sha, "max_new": 8}
    }}}}
    bundle = SC.export_reproducible_deployment(spec, require_own_weights=True, verify_paths=True)
    assert bundle["audit"]["ok"] and len(bundle["bundle_sha256"]) == 64
    assert bundle["audit"]["versions"]["vincent-local@v1"]["intelligence_source"] == SC.OWN_WEIGHTS_SOURCE

    # External upstream misrepresented as own_weights is caught and refused!
    dishonest = {"models": {"fake": {"default": "v1", "versions": {
        "v1": {"backend": "upstream", "base_url": "http://127.0.0.1:9/v1", "served_model": "x", "claim_own_weights": True}
    }}}}
    rep = SC.audit_standalone_deployment(dishonest, require_own_weights=False, verify_paths=False)
    assert not rep["ok"] and any("claims own_weights" in p for p in rep["problems"])
    with pytest.raises(SC.StandaloneConfigError):
        SC.export_reproducible_deployment(dishonest, require_own_weights=True, verify_paths=False)

    # Adapter compatibility check: valid safetensors adapter passes; pickle adapter refused.
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"placeholder-st")
    (adapter_dir / "adapter_config.json").write_text(json.dumps({
        "r": 64, "lora_alpha": 128, "target_modules": ["q_proj", "v_proj"], "base_model_name_or_path": base_dir.name
    }), encoding="utf-8")
    asha = write_manifest(adapter_dir, "adapter")
    compat = SC.verify_adapter_compatibility(base_dir, adapter_dir, base_manifest_sha256=sha, adapter_manifest_sha256=asha)
    assert compat["compatible"] and compat["lora_r"] == 64

    # Provider-independent inference client runs purely on local weights.
    reg = ModelRegistry(spec)
    client = SC.StandaloneInferenceClient(reg, require_own_weights=True)
    out = client.complete("vincent-local", [{"role": "user", "content": "1+2="}], max_tokens=4)
    assert out["model"] == "vincent-local@v1" and out["intelligence_source"] == SC.OWN_WEIGHTS_SOURCE
    assert out["usage"]["prompt_tokens"] >= 1


def test_persistent_context_store_isolation_bounds_and_integrity(tmp_path):
    store = SC.PersistentContextStore(tmp_path / "ctx.db", max_messages_per_session=3, max_bytes_per_session=1024)
    for i in range(5):
        rec = store.append("keyA", "sess1", "user", f"msg-{i}")
        assert rec["source"] == "session_context"
    store.append("keyB", "sess1", "user", "secret-keyB")
    msgs_a = store.load("keyA", "sess1")
    msgs_b = store.load("keyB", "sess1")
    assert [m["content"] for m in msgs_a] == ["msg-2", "msg-3", "msg-4"]
    assert [m["content"] for m in msgs_b] == ["secret-keyB"]


# ------------------------------------------------------------------ Task 7: Comprehensive 9-domain evaluation harness
def test_comprehensive_9_domain_suite_scoring_and_regression_gate():
    suite = CE.build_comprehensive_suite(seed=42, per_domain=3)
    assert len(suite["items"]) == 27
    assert set(CE.DOMAINS) == {it["domain"] for it in suite["items"]}

    # Reference oracle achieves 100% across all 9 domains & 3 difficulties.
    rep_ref = CE.evaluate_comprehensive(
        suite, lambda it: {"text": it["reference"], "confidence": 0.95},
        model_name="reference-oracle", evidence_kind="oracle_smoke",
    )
    assert rep_ref["overall"]["accuracy"] == 1.0
    assert all(v["accuracy"] == 1.0 for v in rep_ref["by_domain"].values())
    assert set(rep_ref["by_difficulty"]) == {"easy", "medium", "hard"}
    assert rep_ref["calibration"]["proper_abstention_rate"] == 1.0
    assert rep_ref["calibration"]["false_abstention_rate"] == 0.0

    # Weak/broken candidate fails and triggers regression gate.
    rep_bad = CE.evaluate_comprehensive(
        suite, lambda it: {"text": "Final answer: 999999", "confidence": 0.99},
        model_name="broken-baseline", evidence_kind="mock_smoke",
    )
    assert rep_bad["overall"]["accuracy"] < 0.2
    cmp_reg = CE.compare_reports(rep_ref, rep_bad, regression_tol=0.02)
    assert not cmp_reg["gate_pass"] and not cmp_reg["improvement_supported"]
    assert len(cmp_reg["regressions"]) >= 5

    # Strong candidate vs broken baseline passes gate with improvement supported.
    cmp_imp = CE.compare_reports(rep_bad, rep_ref, regression_tol=0.02)
    assert cmp_imp["gate_pass"] and cmp_imp["improvement_supported"] and cmp_imp["regressions"] == []

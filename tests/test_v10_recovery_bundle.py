import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("v10_recovery_bundle", Path(__file__).resolve().parents[1] / "scripts/build_v10_recovery_bundle.py")
bundle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bundle)


def test_manifest_deterministic_and_binds_notebook_identity():
    p = "vincent/neural_fusion/v10_resume.py"
    raw = {bundle.NOTEBOOK: ("source_paths = " + repr([bundle.NOTEBOOK, p])).encode(), p: b"fixture"}
    a = bundle.manifest_from_reader(list(raw), raw.__getitem__)
    b = bundle.manifest_from_reader(list(reversed(raw)), raw.__getitem__)
    assert a == b
    assert a["source_identity"] == bundle.sha(bundle.canonical({k: bundle.sha(v) for k, v in raw.items()}))
    assert a["admission_verified"] is False and a["promotion_allowed"] is False
    raw[p] = b"changed"
    assert bundle.manifest_from_reader(list(raw), raw.__getitem__)["bundle_digest"] != a["bundle_digest"]


def test_manifest_refuses_missing_duplicate_or_unsafe_source():
    p = "vincent/neural_fusion/v10_resume.py"
    raw = {bundle.NOTEBOOK: ("source_paths = " + repr([bundle.NOTEBOOK, p])).encode(), p: b"fixture"}
    for paths in [[bundle.NOTEBOOK], [bundle.NOTEBOOK, p, p], [bundle.NOTEBOOK, "../outside"]]:
        with pytest.raises(ValueError):
            bundle.manifest_from_reader(paths, raw.__getitem__)
    with pytest.raises(ValueError):
        bundle.source_paths(b"source_paths = ['../outside']")

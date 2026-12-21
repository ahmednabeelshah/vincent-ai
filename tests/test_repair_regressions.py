"""Regression tests for defects found by the 2026-12-21 repair campaign (see docs/research_intelligence/ISSUE_REGISTER_20261221.md)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))


def _backend(tmp_path):
    pytest.importorskip("transformers")
    from helpers import make_tiny_hf
    from vincent.serve.backends import TransformersBackend
    make_tiny_hf(tmp_path)
    return TransformersBackend(str(tmp_path), device="cpu")


def test_vr015_backend_drops_token_type_ids(tmp_path):
    """A tokenizer that returns token_type_ids must not reach generate()."""
    b = _backend(tmp_path)
    real = b.tok

    class WithTypeIds:
        def __getattr__(self, name):
            return getattr(real, name)

        def __call__(self, *a, **kw):
            enc = real(*a, **kw)
            if kw.get("return_tensors") == "pt":
                enc["token_type_ids"] = enc["input_ids"] * 0
            return enc

    b.tok = WithTypeIds()
    inputs = b._inputs([{"role": "user", "content": "1+2="}])
    assert set(inputs) == {"input_ids", "attention_mask"}
    assert list(b.stream([{"role": "user", "content": "1+2="}], max_tokens=4, temperature=0.0)) is not None


def test_vr016_stream_raises_instead_of_hanging_when_generate_fails(tmp_path):
    """A failure inside the generation thread must surface to the caller and must not block forever."""
    b = _backend(tmp_path)

    def boom(**kw):
        raise RuntimeError("generate failed")

    b.model.generate = boom
    with pytest.raises(RuntimeError, match="generate failed"):
        list(b.stream([{"role": "user", "content": "hi"}], max_tokens=4, temperature=0.0))


def test_vr005_throttle_table_is_bounded(monkeypatch):
    from api import index as api
    api._FAILS.clear()
    monkeypatch.setattr(api, "_FAIL_MAX_KEYS", 50)
    for i in range(500):
        api._prune_fails(1000.0)
        api._FAILS[f"10.0.{i // 250}.{i % 250}"] = (1, 1000.0 + i)
    assert len(api._FAILS) <= 50
    api._FAILS.clear()


def test_vr005_client_id_trusts_forwarded_header_only_on_vercel(monkeypatch):
    from types import SimpleNamespace
    from api import index as api
    req = SimpleNamespace(headers={"x-forwarded-for": "203.0.113.9, 10.1.1.1"}, client=SimpleNamespace(host="10.0.0.1"))
    monkeypatch.delenv("VERCEL", raising=False)
    assert api._client_id(req) == "10.0.0.1"          # a caller-supplied header is ignored off-platform
    monkeypatch.setenv("VERCEL", "1")
    assert api._client_id(req) == "203.0.113.9"       # platform-set header is the real client on Vercel
    assert api._client_id(None) == "unknown"


def _hpo_script(tmp_path):
    import os
    repo = Path(__file__).resolve().parent.parent
    nbp = repo / "notebooks" / "07_hpo.py"
    code = chr(10).join(l for l in nbp.read_text().splitlines() if not l.startswith("# MAGIC") and not l.startswith("%"))
    code = code.replace("dbutils.library.restartPython()", "pass")
    sandbox = tmp_path / "root"
    sandbox.mkdir()
    os.symlink(repo / "vincent", sandbox / "vincent")  # fresh runs/ dir so the study log is never resumed
    script = tmp_path / "07_hpo.py"
    script.write_text(code)
    return repo, nbp, sandbox, script


def test_vr004_hpo_notebook_non_dry_path_runs_on_cpu(tmp_path):
    """Notebook 07 used to raise NotImplementedError off the dry path. The default CPU proxy must now complete a real search."""
    import os
    import subprocess
    repo, nbp, sandbox, script = _hpo_script(tmp_path)
    assert "NotImplementedError" not in nbp.read_text()
    env = {**os.environ, "DRY_RUN": "false", "PROXY": "tinylm", "REPO": str(sandbox), "PYTHONPATH": str(repo)}
    r = subprocess.run([sys.executable, str(script)], cwd=nbp.parent, env=env, capture_output=True, text=True, timeout=200)
    assert r.returncode == 0, r.stderr[-1500:]
    assert "best" in r.stdout
    assert (sandbox / "runs" / "hpo_study.jsonl").exists()


def test_vr004_non_cpu_proxy_fails_loudly(tmp_path):
    import os
    import subprocess
    repo, nbp, sandbox, script = _hpo_script(tmp_path)
    env = {**os.environ, "DRY_RUN": "false", "PROXY": "qwen3-1.7b", "REPO": str(sandbox), "PYTHONPATH": str(repo)}
    r = subprocess.run([sys.executable, str(script)], cwd=nbp.parent, env=env, capture_output=True, text=True, timeout=100)
    assert r.returncode != 0 and "only PROXY=tinylm" in r.stderr


def test_vr009_router_roundtrip_preserves_optimizer_state_and_dim(tmp_path):
    """After save/load a router must continue online updates exactly like the original (VR-009) and must keep a non-default embedding dim (VR-018)."""
    import numpy as np
    from vincent.engine.router import NeuralRouter
    classes = ["a", "b", "c"]
    texts = ["alpha one", "beta two", "gamma three", "alpha uno", "beta dos", "gamma tres"] * 4
    labels = ["a", "b", "c", "a", "b", "c"] * 4
    r1 = NeuralRouter(classes, dim=128, hidden=16, seed=3)
    r1.fit(texts, labels, epochs=3)
    path = tmp_path / "router.npz"
    r1.save(path)
    r2 = NeuralRouter.load(path)
    assert r2.dim == 128 and r2._t == r1._t and r2._t > 0
    for k in r1._m:
        assert np.array_equal(r1._m[k], r2._m[k]) and np.array_equal(r1._v[k], r2._v[k])
    assert r2.route("alpha one") == r1.route("alpha one")
    l1, l2 = r1.update("beta two", "b"), r2.update("beta two", "b")
    assert l1 == l2
    for k in r1.p:
        assert np.array_equal(r1.p[k], r2.p[k])


def test_vr009_router_loads_legacy_files_without_optimizer_state(tmp_path):
    import json
    import numpy as np
    from vincent.engine.router import NeuralRouter
    r1 = NeuralRouter(["a", "b"], dim=512, hidden=8, seed=1)
    path = tmp_path / "legacy.npz"
    np.savez(path, classes=json.dumps(r1.classes), T=r1.T, hidden=r1.hidden, **r1.p)   # the pre-fix on-disk format
    r2 = NeuralRouter.load(path)
    assert r2._t == 0 and r2.dim == 512
    assert r2.route("hello")[0] in ("a", "b")

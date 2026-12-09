"""Vincent's own-weights path: train -> manifest checkpoint -> registry pin -> standalone API (auth, quotas,
streaming, agent runs) -> realeval over HTTP. The tiny model is real but a toy (2-operand addition)."""
import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from vincent.serve import auth
from vincent.serve.app import create_app
from vincent.serve.registry import ModelRegistry
from vincent.training import recipes as R
from vincent.training.checkpoint import CheckpointError, load_tinylm, save_tinylm, verify

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("vincent_standalone", ROOT / "scripts" / "vincent_standalone.py")
SA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SA)

DEMO_ENV = ("VINCENT_API_KEY", "VINCENT_CHAT_QUOTAS", "VINCENT_AGENT_ENABLED", "VINCENT_AGENT_MODELS", "VINCENT_AGENT_WORKSPACE",
            "VINCENT_CODE_CONTRACTS", "VINCENT_AGENT_USAGE_DB", "VINCENT_AGENT_TOKEN_QUOTA", "VINCENT_STANDALONE_KEY")


def _registry(path, sha):
    return ModelRegistry({"models": {"t": {"default": "v1", "versions": {"v1": {"backend": "tinylm", "path": str(path),
                                                                                 "manifest_sha256": sha}}}}})


def test_checkpoint_manifest_pins_weights(tmp_path):
    m = R.fresh(0)
    sha = save_tinylm(m, tmp_path / "c", {"steps": 0})
    loaded, man = load_tinylm(tmp_path / "c", sha)
    assert man["format"] == "vincent-tinylm" and loaded.n_params() == m.n_params()
    assert _registry(tmp_path / "c", sha).get("t")[1].name == "tinylm"
    with pytest.raises(CheckpointError):
        _registry(tmp_path / "c", "0" * 64).get("t")                    # wrong pin
    with pytest.raises(KeyError):
        ModelRegistry({"models": {"t": {"default": "v1", "versions": {"v1": {"backend": "tinylm", "path": str(tmp_path / "c")}}}}}).get("t")
    (tmp_path / "c" / "extra.safetensors").write_bytes(b"x")              # unlisted weights
    with pytest.raises(CheckpointError):
        verify(tmp_path / "c", sha)
    (tmp_path / "c" / "extra.safetensors").unlink()
    w = tmp_path / "c" / "weights.safetensors"
    raw = bytearray(w.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    w.write_bytes(bytes(raw))                                              # tampered weights
    with pytest.raises(CheckpointError):
        load_tinylm(tmp_path / "c", sha)


def test_chat_quotas_opt_in(tmp_path, monkeypatch):
    sha = save_tinylm(R.fresh(0), tmp_path / "c")
    monkeypatch.setenv("VINCENT_API_KEY", "k")
    monkeypatch.delenv("VINCENT_AGENT_USAGE_DB", raising=False)
    auth._fails.clear()
    body = {"model": "t", "max_tokens": 8, "messages": [{"role": "user", "content": "1+2="}]}
    h = {"Authorization": "Bearer k"}
    monkeypatch.delenv("VINCENT_CHAT_QUOTAS", raising=False)
    monkeypatch.setenv("VINCENT_AGENT_TOKEN_QUOTA", "20")
    c = TestClient(create_app(_registry(tmp_path / "c", sha)))
    assert all(c.post("/v1/chat/completions", headers=h, json=body).status_code == 200 for _ in range(5))   # quotas off
    monkeypatch.setenv("VINCENT_CHAT_QUOTAS", "1")
    c = TestClient(create_app(_registry(tmp_path / "c", sha)))
    codes = [c.post("/v1/chat/completions", headers=h, json=body).status_code for _ in range(5)]
    assert codes[0] == 200 and 429 in codes                               # worst case reserved before generation
    assert c.post("/v1/chat/completions", json=body).status_code == 401


def test_standalone_end_to_end_cpu(tmp_path, monkeypatch):
    for k in DEMO_ENV:
        monkeypatch.setenv(k, "placeholder")                              # restored after the test
    monkeypatch.delenv("VINCENT_ALLOW_ANONYMOUS", raising=False)
    auth._fails.clear()
    r = SA.demo(tmp_path / "sa", steps=400)
    tr = r["checkpoint"]["training"]
    assert tr["heldout_pairs"] > 50 and verify(Path(r["checkpoint"]["checkpoint"]), r["checkpoint"]["manifest_sha256"])
    s = r["serve"]
    assert s["unauthenticated_status"] == 401 and s["chat"]["model"] == "vincent-tiny@v1"
    assert s["stream"]["chunks"] >= 3 and s["stream"]["finish"] in ("stop", "length")
    assert s["agent_run"]["http_status"] == 200 and s["agent_run"]["status"] in ("failed", "no_patch", "passed", "timeout", "error")
    assert s["quota_usage"]["usage"]["calls"] >= 2 and s["quota_usage"]["usage"]["runs"] == 1
    add = r["eval"]["heldout_addition"]["summary"]["vincent-tiny-v1"]["custom"]
    assert r["eval"]["heldout_addition"]["complete"] and add["n"] == tr["heldout_pairs"]
    # served accuracy over HTTP equals the in-process accuracy of the same weights (same greedy decode)
    assert add["accuracy"] == pytest.approx(tr["in_process_heldout_accuracy"], abs=1e-4)
    assert add["wilson95"][0] > 0.05                                      # learned something beyond chance (toy task)
    con = sqlite3.connect(tmp_path / "sa" / "results.db")
    rows = con.execute("SELECT name, status FROM experiments WHERE workstream='realeval'").fetchall()
    assert ("vincent-tiny-v1:custom", "ok") in rows and len(rows) == 4


def test_hf_lora_merge_manifest_and_serve(tmp_path, monkeypatch):
    pytest.importorskip("peft")
    pytest.importorskip("transformers")
    from safetensors.torch import load_file
    monkeypatch.setenv("VINCENT_API_KEY", "placeholder")
    auth._fails.clear()
    r = SA.hf_demo(tmp_path / "hf")
    assert r["chat_status"] == 200 and r["chat"]["model"] == "vincent-hf@v1" and r["chat"]["usage"]["completion_tokens"] >= 1
    base = load_file(str(tmp_path / "hf" / "base" / "model.safetensors"))
    merged = load_file(str(tmp_path / "hf" / "merged" / "model.safetensors"))
    q = [k for k in base if "q_proj.weight" in k][0]
    k = [k for k in base if "k_proj.weight" in k][0]
    assert not (base[q] == merged[q]).all() and (base[k] == merged[k]).all()   # only LoRA targets changed
    assert "--enable-lora" in r["vllm_lora"]["command"] and r["vllm"]["registry_version"]["backend"] == "upstream"
    m = json.loads((tmp_path / "hf" / "merged" / "manifest.json").read_text())
    assert m["format"] == "hf" and m["config"]["lora"]["r"] == 4
    p = tmp_path / "hf" / "merged" / "model.safetensors"
    p.write_bytes(p.read_bytes() + b"\0")
    with pytest.raises(CheckpointError):
        ModelRegistry({"models": {"h": {"default": "v1", "versions": {"v1": {"backend": "transformers", "path": str(p.parent),
                                                                             "manifest_sha256": r["manifest_sha256"], "device": "cpu"}}}}}).get("h")

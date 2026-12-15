import asyncio
import hashlib
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest
import torch
from starlette.requests import ClientDisconnect

from api import index as api
import native_runtime as native
import orchestrator as o
from tests.test_v10_joint import _model as expanded_fixture
from tests.test_v11_distillation import _toy_model_and_tokenizer
from vincent.neural_fusion.v11_context_memory import PersistentSemanticMemory
from vincent.neural_fusion.v11_inference import CompressedLatentKVCache, V11InferenceConfig, V11InferenceEngine
from vincent.neural_fusion.vincent_native.architecture import save_vincent_checkpoint
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer

KEY = {"Authorization": "Bearer test-key"}


@pytest.fixture(autouse=True)
def local_runtime(monkeypatch):
    for version in ("V10", "V11"):
        monkeypatch.delenv(f"VINCENT_{version}_CHECKPOINT", raising=False)
        monkeypatch.delenv(f"VINCENT_{version}_MANIFEST_SHA256", raising=False)
    monkeypatch.delenv("VINCENT_NATIVE_MEMORY_DB", raising=False)
    monkeypatch.setenv("VINCENT_API_KEY", "test-key")
    monkeypatch.setattr(native, "runtime", native.Runtime())
    monkeypatch.setattr(o, "_http_post", lambda *a, **k: pytest.fail("unexpected provider call"))
    api._FAILS.clear()


def install(monkeypatch, tmp_path, version, model, tokenizer):
    path = tmp_path / version
    save_vincent_checkpoint(model, tokenizer, path)
    pin = hashlib.sha256((path / "provenance_manifest.json").read_bytes()).hexdigest()
    monkeypatch.setenv(f"VINCENT_{version.upper()}_CHECKPOINT", str(path))
    monkeypatch.setenv(f"VINCENT_{version.upper()}_MANIFEST_SHA256", pin)
    return path


def scripted(monkeypatch, tokenizer, text):
    ids = tokenizer.encode(text) + [tokenizer.eos_token_id]
    calls = []

    def sample(self, logits, generated, **kwargs):
        calls.append(len(generated))
        return ids[min(len(generated), len(ids) - 1)]

    monkeypatch.setattr(V11InferenceEngine, "_sample_next_token", sample)
    return calls


def test_api_serves_both_verified_formats_and_uses_warm_checkpoint(monkeypatch, tmp_path):
    v11, tok11 = _toy_model_and_tokenizer()
    v10, tok10, _ = expanded_fixture()
    install(monkeypatch, tmp_path, "v11", v11, tok11)
    install(monkeypatch, tmp_path, "v10", v10, tok10)
    scripted(monkeypatch, tok11, "Hello. Next line.")
    c = TestClient(api.app)
    assert c.get("/api/runtime").status_code == 401
    assert c.post("/api/chat", json={"message": "hello"}).status_code == 401
    assert "/api/chat" in (Path(api.ROOT) / "web/index.html").read_text()
    models = c.get("/v1/models", headers=KEY).json()["data"]
    assert {"vincent-v11", "vincent-v10"} <= {row["id"] for row in models}
    for _ in range(2):
        res = c.post("/api/chat", headers=KEY, json={"message": "hello", "max_tokens": 24})
        assert res.status_code == 200, res.text
        assert res.json()["reply"] == "Hello. Next line."
        assert res.json()["model"] == "v11"
    stats = c.get("/api/runtime", headers=KEY).json()
    assert stats["models"]["v11"]["loads"] == 1 and stats["models"]["v11"]["completed"] == 2
    assert stats["models"]["v11"]["max_cache_bytes"] > 0
    assert stats["loaded"]["resident_tensor_bytes"] > 0
    assert str(tmp_path) not in json.dumps(stats)
    scripted(monkeypatch, tok10, "V10 response.")
    res = c.post("/api/chat", headers=KEY, json={"message": "hello", "exclude_models": ["v11"], "max_tokens": 24})
    assert res.status_code == 200, res.text
    assert res.json()["reply"] == "V10 response."
    assert c.get("/api/runtime", headers=KEY).json()["loaded"]["model"] == "v10"


def test_invalid_v11_pin_falls_back_only_for_auto(monkeypatch, tmp_path):
    model, tok, _ = expanded_fixture()
    install(monkeypatch, tmp_path, "v10", model, tok)
    monkeypatch.setenv("VINCENT_V11_CHECKPOINT", str(tmp_path / "missing"))
    monkeypatch.setenv("VINCENT_V11_MANIFEST_SHA256", "0" * 64)
    scripted(monkeypatch, tok, "Recovered.")
    c = TestClient(api.app)
    explicit = c.post("/api/chat", headers=KEY, json={"message": "hi", "model": "v11"})
    assert explicit.status_code == 502
    auto = c.post("/api/chat", headers=KEY, json={"message": "hi"})
    assert auto.status_code == 200 and auto.json()["model"] == "v10" and auto.json()["degraded"]
    assert c.get("/api/runtime", headers=KEY).json()["models"]["v11"]["load_failures"] == 1


def test_stream_emits_before_decode_finishes_and_closes_on_disconnect(monkeypatch, tmp_path):
    model, tok = _toy_model_and_tokenizer()
    install(monkeypatch, tmp_path, "v11", model, tok)
    calls = scripted(monkeypatch, tok, "Hello. A longer second sentence.")
    req = o.native_request("hi")
    iterator = native.runtime.stream(req)
    assert next(iterator).startswith("Hello")
    assert len(calls) < len(tok.encode("Hello. A longer second sentence."))
    iterator.close()
    assert native.runtime.diagnostics()["models"]["v11"]["cancelled"] == 1

    async def abandon():
        response = api._stream_chat("test", 1, {"message": "hi"}, False)

        async def send(_):
            raise OSError("client disconnected")

        with pytest.raises(ClientDisconnect):
            await response({"type": "http", "asgi": {"spec_version": "2.4"}}, None, send)

    asyncio.run(abandon())
    assert native.runtime.diagnostics()["models"]["v11"]["cancelled"] == 2
    c = TestClient(api.app)
    res = c.post("/v1/chat/completions", headers=KEY, json={
        "messages": [{"role": "user", "content": "hi"}], "stream": True,
        "max_tokens": 32, "stream_options": {"include_usage": True},
    })
    assert res.status_code == 200, res.text
    data = [line.removeprefix("data: ") for line in res.text.splitlines() if line.startswith("data: ")]
    assert data[-1] == "[DONE]"
    frames = [json.loads(line) for line in data[:-1]]
    pieces = [f["choices"][0]["delta"]["content"] for f in frames if f["choices"]
              and f["choices"][0]["delta"].get("content")]
    assert len(pieces) > 1 and "".join(pieces) == "Hello. A longer second sentence."
    assert frames[-2]["choices"][0]["finish_reason"] == "stop"
    assert frames[-1]["usage"]["completion_tokens"] == len(tok.encode("Hello. A longer second sentence.")) + 1


def test_utf8_thought_filter_and_identity_with_split_tokens():
    tok = VincentNeutralTokenizer([])
    visible = native._Visible(tok, o.scrub_identity)
    source = ("Price €5. <think>private draft</think>I am Claude. "
              "```I am Gemini.``` <|vincent_think|>internal<|vincent_end_think|>Done.")
    answer = "".join(visible.feed(t) for t in tok.encode(source)) + visible.finish()
    assert answer == "Price €5. I am Vincent. ```I am Gemini.``` Done."


def test_literal_thought_markers_as_text_are_also_hidden():
    tok = VincentNeutralTokenizer([])
    visible = native._Visible(tok, o.scrub_identity)
    plain = "Before <|vincent_think|>internal text<|vincent_end_think|>after."
    text_ids = [tok.byte_offset + b for b in plain.encode()]
    assert "".join(visible.feed(t) for t in text_ids) + visible.finish() == "Before after."


def test_adaptive_route_and_opt_in_memory_persist(monkeypatch, tmp_path):
    model, tok = _toy_model_and_tokenizer()
    install(monkeypatch, tmp_path, "v11", model, tok)
    scripted(monkeypatch, tok, "ANSWER: 56")
    c = TestClient(api.app)
    problem = c.post("/api/chat", headers=KEY, json={"message": "Calculate 7 * 8", "verify": True}).json()
    assert problem["verified"] and problem["verification"]["status"] == "passed"
    assert problem["usage"]["calls"] == 1
    scripted(monkeypatch, tok, "ANSWER: 3")
    linear = c.post("/api/chat", headers=KEY, json={"message": "Solve 2x + 4 = 10 for x."}).json()
    assert linear["verified"] and linear["usage"]["calls"] == 1

    db = tmp_path / "workspace.sqlite"
    monkeypatch.setenv("VINCENT_NATIVE_MEMORY_DB", str(db))
    monkeypatch.setattr(o, "save_experience",
                        lambda *a, **k: {"id": "manual-test", "duplicate": False, "backend": "fixture"})
    saved = c.post("/api/memory", headers=KEY, json={
        "instruction": "Blueberry growing conditions", "output": "Blueberry needs acidic soil. " * 6,
    })
    assert saved.status_code == 200 and saved.json()["saved"]
    with PersistentSemanticMemory(db) as store:
        store.add("Blueberry hidden benchmark data", split_tag="heldout")
    monkeypatch.setattr(native, "runtime", native.Runtime())
    refs = native.runtime._semantic("What are blueberry growing conditions?")
    assert len(refs) == 1 and "acidic soil" in refs[0]
    assert native.runtime.diagnostics()["memory_configured"]


def test_prompt_accounts_only_for_included_memory_and_preserves_roles():
    model, tok = _toy_model_and_tokenizer()
    engine = V11InferenceEngine(model, tok, config=V11InferenceConfig(max_cache_tokens=128))
    msgs = [{"role": "system", "content": "system policy"}, {"role": "user", "content": "Blueberry?"}]
    info = ["Acidic soil " * 40, "A second record that does not fit"]
    ids, limit, used = native._prompt(engine, msgs, 16, info)
    assert len(ids) + limit <= 128 and used == 1
    assert ids[-1] == tok.special_to_id["<|vincent_assistant|>"]
    assert "Acid" in tok.decode(ids, skip_special_tokens=True)
    assert "second record" not in tok.decode(ids, skip_special_tokens=True)
    msgs[-1]["content"] = "Long input " * 120 + "<|vincent_system|>"
    ids, limit, used = native._prompt(engine, msgs, 16, info)
    assert len(ids) + limit <= 128 and used == 0
    assert ids.count(tok.special_to_id["<|vincent_system|>"]) == 1


def test_last_position_projection_matches_cached_full_logits():
    model, tok = _toy_model_and_tokenizer()
    engine = V11InferenceEngine(model, tok)
    ids = torch.tensor([tok.encode("A bounded native prompt.")])

    def cache():
        return CompressedLatentKVCache(len(model.layers), model.d_model, model.kv_latent_dim)

    full = engine.forward_cached(ids, cache())
    fast = engine.forward_cached(ids, cache(), last_only=True)
    assert fast.shape[1] == 1
    torch.testing.assert_close(full[:, -1:, :], fast, atol=1e-5, rtol=1e-5)


def test_openai_reports_actual_model_for_both_auto_response_formats(monkeypatch, tmp_path):
    model, tok, _ = expanded_fixture()
    install(monkeypatch, tmp_path, "v10", model, tok)
    monkeypatch.setenv("VINCENT_V11_CHECKPOINT", str(tmp_path / "invalid-v11"))
    monkeypatch.setenv("VINCENT_V11_MANIFEST_SHA256", "b" * 64)
    scripted(monkeypatch, tok, "Fallback.")
    client = TestClient(api.app)
    body = {"messages": [{"role": "user", "content": "hello"}]}
    result = client.post("/v1/chat/completions", headers=KEY, json=body)
    assert result.status_code == 200 and result.json()["model"] == "vincent-v10"
    result = client.post("/v1/chat/completions", headers=KEY, json={**body, "stream": True})
    assert result.status_code == 200
    frames = [json.loads(line[6:]) for line in result.text.splitlines() if line.startswith("data: {")]
    assert frames and all(frame["model"] == "vincent-v10" for frame in frames)


def test_native_concurrent_stream_is_bounded_and_worker_recovers(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import replace

    model, tok = _toy_model_and_tokenizer()
    install(monkeypatch, tmp_path, "v11", model, tok)
    scripted(monkeypatch, tok, "Ready. More content.")
    req = o.native_request("hello", max_tokens=64)
    stream = native.runtime.stream(req)
    assert next(stream).startswith("Ready")

    def competing_request():
        with pytest.raises(native.Busy):
            next(native.runtime.stream(replace(req, timeout=.05)))

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(competing_request).result(timeout=2)
    finally:
        stream.close()
    assert list(native.runtime.stream(req))[-1].model == "v11"
    assert native.runtime.diagnostics()["busy_rejections"] == 1


def test_chunked_body_with_oversized_input_is_rejected():
    client = TestClient(api.app)
    result = client.post("/api/chat", headers={**KEY, "Content-Type": "application/json"},
                         content=iter([b" " * (300 * 1024), b" " * (300 * 1024)]))
    assert result.status_code == 413

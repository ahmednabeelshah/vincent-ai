import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
import torch
from fastapi.testclient import TestClient

from vincent.serve import create_app
from vincent.serve import auth
from vincent.serve.backends import MockBackend, TinyLMBackend, UpstreamBackend, apply_stop
from vincent.serve.registry import ModelRegistry, RegistryError
from vincent.training import recipes as R, tasks

SPEC = {"models": {"vincent-1": {"default": "stable", "aliases": {"stable": "v1", "latest": "v2"}, "versions": {
    "v1": {"backend": "mock", "reply": "alpha beta gamma delta", "eval": {"macro_acc": 0.5}, "promoted": True},
    "v2": {"backend": "mock", "reply": "v2 says {last}", "eval": {"macro_acc": 0.6}, "promoted": True}}}}}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("VINCENT_API_KEY", "k")
    auth._fails.clear()
    return TestClient(create_app(ModelRegistry(json.loads(json.dumps(SPEC))))), {"Authorization": "Bearer k"}


def test_auth_fail_closed(monkeypatch):
    monkeypatch.delenv("VINCENT_API_KEY", raising=False)
    monkeypatch.delenv("VINCENT_ALLOW_ANONYMOUS", raising=False)
    c = TestClient(create_app(ModelRegistry(SPEC)))
    assert c.get("/v1/models").status_code == 503 and c.get("/health").status_code == 200


def test_models_and_versioning(client):
    c, h = client
    assert c.get("/v1/models").status_code == 401
    ids = {m["id"] for m in c.get("/v1/models", headers=h).json()["data"]}
    assert {"vincent-1", "vincent-1@v1", "vincent-1@stable", "vincent-1@latest"} <= ids
    r = c.post("/v1/chat/completions", headers=h, json={"model": "vincent-1", "messages": [{"role": "user", "content": "hi"}]}).json()
    assert r["model"] == "vincent-1@v1" and r["choices"][0]["message"]["content"].strip() == "alpha beta gamma delta"
    r2 = c.post("/v1/chat/completions", headers=h, json={"model": "vincent-1@latest", "messages": [{"role": "user", "content": "hi"}]}).json()
    assert r2["model"] == "vincent-1@v2" and "v2 says hi" in r2["choices"][0]["message"]["content"]
    assert r["usage"]["total_tokens"] == r["usage"]["prompt_tokens"] + r["usage"]["completion_tokens"] > 0
    assert c.post("/v1/chat/completions", headers=h, json={"model": "nope", "messages": [{"role": "user", "content": "x"}]}).status_code == 404
    assert c.post("/v1/chat/completions", headers=h, json={"messages": [{"role": "assistant", "content": "x"}]}).status_code == 400


def test_streaming_is_incremental_with_stop_and_usage(client):
    c, h = client
    with c.stream("POST", "/v1/chat/completions", headers=h, json={"model": "vincent-1", "stream": True, "stop": ["gamma"],
                                                                    "messages": [{"role": "user", "content": "hi"}]}) as r:
        lines = [l for l in r.iter_lines() if l.startswith("data:")]
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(l[5:]) for l in lines[:-1]]
    text = "".join(ch["choices"][0]["delta"].get("content", "") for ch in chunks)
    assert text.strip() == "alpha beta" and "gamma" not in text
    assert len([ch for ch in chunks if ch["choices"][0]["delta"].get("content")]) >= 2           # multiple content deltas
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop" and chunks[-1]["usage"]["completion_tokens"] > 0


def test_reasoning_effort_uses_engine_and_validates(client):
    c, h = client
    r = c.post("/v1/chat/completions", headers=h, json={"model": "vincent-1", "reasoning_effort": "medium", "temperature": 0.0,
                                                        "messages": [{"role": "user", "content": "Compute 2 * 3 + 1"}]}).json()
    assert r["vincent"]["effort"] == "medium" and r["vincent"]["calls"] >= 2
    assert c.post("/v1/chat/completions", headers=h, json={"reasoning_effort": "ultra", "messages": [{"role": "user", "content": "x"}]}).status_code == 400


def test_registry_promotion_gate():
    reg = ModelRegistry(json.loads(json.dumps(SPEC)))
    reg.spec["models"]["vincent-1"]["versions"]["v3"] = {"backend": "mock", "eval": {"macro_acc": 0.2}, "promoted": True}
    with pytest.raises(RegistryError):
        reg.promote("vincent-1", "v3")
    reg.spec["models"]["vincent-1"]["versions"]["v4"] = {"backend": "mock"}
    with pytest.raises(RegistryError):
        reg.promote("vincent-1", "v4")
    reg.promote("vincent-1", "v2")
    assert reg.resolve("vincent-1")[1] == "v2"


def test_local_tinylm_weights_served_without_external_api(monkeypatch):
    m = R.fresh(0)
    R.sft(m, tasks.make("+", 3000, 0), steps=500)
    reg = ModelRegistry({"models": {"vincent-tiny": {"versions": {"v1": {"backend": "tiny"}}, "default": "v1"}}},
                        factories={"tiny": lambda **k: TinyLMBackend(m)})
    monkeypatch.setenv("VINCENT_API_KEY", "k")
    auth._fails.clear()
    c = TestClient(create_app(reg))
    r = c.post("/v1/chat/completions", headers={"X-Vincent-Key": "k"}, json={"model": "vincent-tiny", "temperature": 0, "messages": [{"role": "user", "content": "12+30="}]}).json()
    assert r["choices"][0]["message"]["content"] == "42"


def test_upstream_backend_sse_against_stub_server():
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert body["stream"] and self.headers["Authorization"] == "Bearer up"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for w in ("he", "llo"):
                self.wfile.write(f'data: {json.dumps({"choices": [{"delta": {"content": w}}]})}\n\n'.encode())
            self.wfile.write(b"data: [DONE]\n\n")

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    b = UpstreamBackend(f"http://127.0.0.1:{srv.server_port}/v1", "x", "up")
    assert "".join(b.stream([{"role": "user", "content": "q"}])) == "hello"
    srv.shutdown()


def test_apply_stop():
    assert apply_stop("abcSTOPdef", ["STOP"]) == ("abc", True) and apply_stop("abc", ["STOP"]) == ("abc", False)


def test_transformers_backend_with_tiny_random_qwen3(tmp_path):
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from vincent.serve.backends import TransformersBackend
    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tk.train_from_iterator(["hello world this is a tiny tokenizer for testing the vincent backend"] * 5,
                           trainers.BpeTrainer(vocab_size=120, special_tokens=["<unk>", "<pad>", "<eos>"]))
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>")
    fast.chat_template = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
    fast.save_pretrained(tmp_path)
    cfg = transformers.Qwen3Config(vocab_size=len(fast), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                                   num_key_value_heads=1, head_dim=16, max_position_embeddings=128)
    torch.manual_seed(0)
    transformers.Qwen3ForCausalLM(cfg).save_pretrained(tmp_path)
    b = TransformersBackend(str(tmp_path), device="cpu")
    pieces = list(b.stream([{"role": "user", "content": "hello world"}], max_tokens=6, temperature=0.0))
    g = b.generate([{"role": "user", "content": "hello world"}], max_tokens=6, temperature=0.0)
    assert pieces and g["prompt_tokens"] > 0 and g["completion_tokens"] > 0

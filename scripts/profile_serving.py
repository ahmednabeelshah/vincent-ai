"""Memory / latency profile of the tiny-model serving path (CPU, no downloads). Writes docs/results/serve_profile.json.

  python scripts/profile_serving.py [--out docs/results/serve_profile.json] [--requests 64]

Measures, through the real FastAPI app (TestClient, auth + scheduler + registry lease + governor):
  tinylm_inprocess     TinyLM (default config) served in-process: load time, RSS delta, p50/p95/p99 latency, tok/s
  tinylm_worker        same checkpoint behind a subprocess worker (workers: 1): spawn+load time, worker RSS, latency
  batching             16 concurrent greedy requests, TinyLM backend vs MicroBatchingTinyLMBackend (wall time, tok/s)
  hf_tiny_qwen3        random 2-layer Qwen3 (hidden 32) via TransformersBackend with the secure safetensors path
  kill                 time from request deadline to the generation worker being dead (blocking CPU-bound call)
Numbers are for this machine only (see "host"); they characterise overheads, not model quality.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

KEY = "sk-profile-key-0123456789"
H = {"Authorization": f"Bearer {KEY}"}


def rss_mb(pid="self") -> float:
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    return 0.0


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def lat_stats(lat, toks):
    return {"requests": len(lat), "p50_ms": round(pct(lat, 50) * 1000, 2), "p95_ms": round(pct(lat, 95) * 1000, 2),
            "p99_ms": round(pct(lat, 99) * 1000, 2), "mean_ms": round(statistics.mean(lat) * 1000, 2),
            "completion_tokens": toks, "tokens_per_s_sequential": round(toks / sum(lat), 1)}


def drive(client, model, n, max_tokens=16):
    lat, toks = [], 0
    for i in range(n):
        t0 = time.perf_counter()
        r = client.post("/v1/chat/completions", headers=H, json={
            "model": model, "max_tokens": max_tokens, "temperature": 0,
            "messages": [{"role": "user", "content": f"{i % 50}+{i % 7}="}]})
        lat.append(time.perf_counter() - t0)
        assert r.status_code == 200, r.text
        toks += r.json()["usage"]["completion_tokens"]
    return lat, toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs/results/serve_profile.json"))
    ap.add_argument("--requests", type=int, default=64)
    a = ap.parse_args()
    os.environ["VINCENT_API_KEY"] = KEY
    os.environ.pop("VINCENT_CHAT_QUOTAS", None)
    import torch
    torch.set_num_threads(1)
    from fastapi.testclient import TestClient

    from vincent.serve import create_app
    from vincent.serve.backends import MicroBatchingTinyLMBackend, TinyLMBackend
    from vincent.serve.registry import ModelRegistry
    from vincent.training.checkpoint import save_tinylm, write_manifest
    from vincent.training.tinylm import TinyConfig, TinyLM

    res = {"host": {"cpu_count": os.cpu_count(), "python": platform.python_version(), "torch": torch.__version__,
                    "torch_threads": torch.get_num_threads()}}
    tmp = Path(tempfile.mkdtemp(prefix="vprof-"))
    torch.manual_seed(0)
    model = TinyLM(TinyConfig())
    sha = save_tinylm(model, tmp / "ck")
    res["tinylm_params"] = model.n_params()
    tiny = {"backend": "tinylm", "path": str(tmp / "ck"), "manifest_sha256": sha, "max_new": 16}

    # ---- in-process
    r0 = rss_mb()
    reg = ModelRegistry({"models": {"t": {"default": "v", "versions": {"v": tiny}}}})
    t0 = time.perf_counter()
    reg.get("t")
    load = time.perf_counter() - t0
    c = TestClient(create_app(reg))
    drive(c, "t", 4)
    lat, toks = drive(c, "t", a.requests)
    res["tinylm_inprocess"] = {"load_s": round(load, 3), "rss_delta_mb": round(rss_mb() - r0, 1), **lat_stats(lat, toks)}

    # ---- subprocess worker
    reg2 = ModelRegistry({"models": {"t": {"default": "v", "versions": {"v": dict(tiny, workers=1)}}}})
    t0 = time.perf_counter()
    b = reg2.get("t")[1]
    load = time.perf_counter() - t0
    c2 = TestClient(create_app(reg2))
    drive(c2, "t", 4)
    lat, toks = drive(c2, "t", a.requests)
    res["tinylm_worker"] = {"spawn_and_load_s": round(load, 3), "worker_rss_mb": round(rss_mb(b.pids()[0]), 1),
                            **lat_stats(lat, toks)}
    res["tinylm_worker"]["p50_overhead_ms_vs_inprocess"] = round(res["tinylm_worker"]["p50_ms"] - res["tinylm_inprocess"]["p50_ms"], 2)
    b.close()

    # ---- batching
    def concurrent(backend, n=16):
        msgs = [[{"role": "user", "content": f"{i}*{i}="}] for i in range(n)]
        outs = [None] * n

        def one(i):
            outs[i] = "".join(backend.stream(msgs[i], 16, 0.0))
        ts = [threading.Thread(target=one, args=(i,)) for i in range(n)]
        t0 = time.perf_counter()
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        return time.perf_counter() - t0, outs
    plain, batched = TinyLMBackend(model.eval(), 16), MicroBatchingTinyLMBackend(model.eval(), 16, max_batch=16)
    concurrent(plain, 4), concurrent(batched, 4)
    tp, op = concurrent(plain)
    tb, ob = concurrent(batched)
    ntok = sum(len(x.encode()) for x in op)
    res["batching"] = {"concurrent_requests": 16, "unbatched_wall_s": round(tp, 3), "batched_wall_s": round(tb, 3),
                       "speedup": round(tp / tb, 2), "unbatched_tok_s": round(ntok / tp, 1),
                       "batched_tok_s": round(ntok / tb, 1), "batch_sizes": batched.batches[-4:],
                       "outputs_identical": op == ob}

    # ---- tiny random Qwen3 through the secure HF path
    try:
        import transformers
        from tokenizers import Tokenizer, models, pre_tokenizers, trainers
        d = tmp / "hf"
        tk = Tokenizer(models.BPE(unk_token="<unk>"))
        tk.pre_tokenizer = pre_tokenizers.Whitespace()
        tk.train_from_iterator(["hello world this is a tiny tokenizer for profiling the vincent backend"] * 5,
                               trainers.BpeTrainer(vocab_size=120, special_tokens=["<unk>", "<pad>", "<eos>"]))
        fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>")
        fast.chat_template = "{% for m in messages %}{{ m['content'] }}\n{% endfor %}"
        fast.save_pretrained(d)
        cfg = transformers.Qwen3Config(vocab_size=len(fast), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                       num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=128)
        transformers.Qwen3ForCausalLM(cfg).save_pretrained(d, safe_serialization=True)
        hsha = write_manifest(d, "hf")
        r0 = rss_mb()
        reg3 = ModelRegistry({"models": {"h": {"default": "v", "versions": {"v": {
            "backend": "transformers", "path": str(d), "manifest_sha256": hsha, "device": "cpu"}}}}})
        t0 = time.perf_counter()
        reg3.get("h")
        load = time.perf_counter() - t0
        c3 = TestClient(create_app(reg3))
        drive(c3, "h", 2, 8)
        lat, toks = drive(c3, "h", max(16, a.requests // 4), 8)
        res["hf_tiny_qwen3"] = {"load_s": round(load, 3), "rss_delta_mb": round(rss_mb() - r0, 1), **lat_stats(lat, toks)}
    except ImportError as e:
        res["hf_tiny_qwen3"] = {"skipped": type(e).__name__}

    # ---- kill latency
    from vincent.serve.workers import ProcessBackend
    os.environ["VINCENT_REQUEST_TIMEOUT_S"] = "1"
    pb = ProcessBackend("_worker_helpers:busy", (str(tmp / "prog"),), workers=1, grace_s=0.3)
    reg4 = ModelRegistry({"models": {"b": {"default": "v", "versions": {"v": {"backend": "p"}}}}},
                         factories={"p": lambda **kw: pb}, test_backends=("p",))
    c4 = TestClient(create_app(reg4))
    pid = pb.pids()[0]
    t0 = time.perf_counter()
    st = c4.post("/v1/chat/completions", headers=H, json={"model": "b", "messages": [{"role": "user", "content": "60"}]}).status_code
    t_resp = time.perf_counter() - t0
    while os.path.exists(f"/proc/{pid}") and open(f"/proc/{pid}/stat").read().split(")")[1].split()[0] not in "ZX":
        time.sleep(0.005)
    t_dead = time.perf_counter() - t0
    while not pb.pids() or pb.pids()[0] == pid:
        time.sleep(0.01)
    t_back = time.perf_counter() - t0
    res["kill"] = {"status": st, "deadline_s": 1.0, "response_s": round(t_resp, 3), "worker_dead_s": round(t_dead, 3),
                   "replacement_ready_s": round(t_back, 3), "stats": dict(pb.stats)}
    pb.close()
    os.environ.pop("VINCENT_REQUEST_TIMEOUT_S")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

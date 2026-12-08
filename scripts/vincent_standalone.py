#!/usr/bin/env python3
"""Vincent's own weights, end to end on CPU, with no external model API:

  train (TinyLM, byte-level, ~0.3M params) -> checkpoint + SHA-256 manifest -> registry (manifest-pinned)
  -> standalone OpenAI-compatible API (vincent/serve/app: auth, per-key quotas, chat, SSE streaming, /v1/agent/runs)
  -> evaluation through `vincent.benchmarks.realeval` against that local HTTP endpoint.

  python scripts/vincent_standalone.py demo --out runs/standalone            # everything above, ~1-2 min CPU
  python scripts/vincent_standalone.py hf-demo --out runs/standalone_hf      # HF path on a tiny random local model:
                                                                             # LoRA adapter -> merge -> manifest -> serve
  python scripts/vincent_standalone.py hf-merge --base DIR --adapter DIR --out DIR   # real weights later (CPU/GPU box)
  python scripts/vincent_standalone.py vllm-config --model DIR --name vincent-32b [--adapter DIR]

The tiny model is REAL (actually trained and served) but its capability is a toy: it learns 2-operand addition.
Its scores on the reasoning suites are expected to be ~0 and are recorded as such. Nothing here downloads weights,
uses a GPU or calls a paid API.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


# ------------------------------------------------------------------------------------------------ 1. train + save
def split_addition(seed: int = 0, hi: int = 30):
    """All a+b pairs with a,b in [0,hi], hash-split 85/15 so evaluation prompts are never trained on."""
    pairs = [(f"{a}+{b}=", str(a + b)) for a in range(hi + 1) for b in range(hi + 1)]
    held = lambda p: int(hashlib.sha256(f"{seed}:{p}".encode()).hexdigest()[:8], 16) % 100 < 15   # noqa: E731
    return [x for x in pairs if not held(x[0])], [x for x in pairs if held(x[0])]


def train_tiny(out: Path, steps: int = 600, seed: int = 0) -> dict:
    import random

    from vincent.training import recipes as R
    from vincent.training.checkpoint import save_tinylm
    from vincent.training.tinylm import generate
    train, held = split_addition(seed)
    rng = random.Random(seed)
    data = [rng.choice(train) for _ in range(4000)]
    model = R.fresh(seed)
    t0 = time.time()
    R.sft(model, data, steps=steps, seed=seed)
    secs = time.time() - t0
    preds = generate(model, [p for p, _ in held], 4)
    held_acc = sum(o[0].strip() == g for o, (_, g) in zip(preds, held)) / len(held)
    data_hash = hashlib.sha256(json.dumps(sorted(set(train))).encode()).hexdigest()
    training = {"task": "addition a+b, a,b in [0,30]", "steps": steps, "seed": seed, "train_pairs": len(train),
                "heldout_pairs": len(held), "train_data_sha256": data_hash, "train_seconds": round(secs, 1),
                "in_process_heldout_accuracy": round(held_acc, 4)}
    sha = save_tinylm(model, out / "ckpt", training)
    (out / "heldout.jsonl").write_text("".join(json.dumps({"id": f"add-{i}", "prompt": p, "answer": g}) + "\n"
                                               for i, (p, g) in enumerate(held)))
    return {"checkpoint": str(out / "ckpt"), "manifest_sha256": sha, "training": training}


def write_registry(out: Path, ckpt: dict) -> Path:
    spec = {"models": {"vincent-tiny": {"default": "stable", "aliases": {"stable": "v1", "latest": "v1"}, "versions": {
        "v1": {"backend": "tinylm", "path": ckpt["checkpoint"], "manifest_sha256": ckpt["manifest_sha256"], "max_new": 8,
               "notes": "toy CPU model trained by scripts/vincent_standalone.py"}}}}}
    path = out / "models.yaml"
    path.write_text(json.dumps(spec, indent=2))
    return path


# ------------------------------------------------------------------------------------------------ 2. serve
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def serve(models_file: Path, port: int):
    """Run vincent.serve.app with uvicorn in a background thread; returns (server, base_url)."""
    import uvicorn

    from vincent.serve.app import create_app
    from vincent.serve.registry import ModelRegistry
    app = create_app(ModelRegistry.from_file(models_file))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(200):
        if server.started:
            break
        time.sleep(0.05)
    if not server.started:
        raise RuntimeError("server did not start")
    return server, f"http://127.0.0.1:{port}"


def _post(url: str, body: dict, key: str, timeout: float = 120):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json",
                                                                  "Authorization": f"Bearer {key}"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read().decode()


def agent_workspace(base: Path) -> dict:
    """A one-file git workspace + operator contract for the /v1/agent/runs smoke run."""
    from vincent.agents.repository import repository_contract_request
    ws = base / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    src, task = "def magnitude(x):\n    return x\n", "Fix the magnitude function for negative integers"
    git = lambda *a: subprocess.check_output(["git", "-C", str(ws), *a], stderr=subprocess.PIPE)   # noqa: E731
    git("init", "-q")
    (ws / "magnitude.py").write_text(src)
    git("add", "magnitude.py")
    git("-c", "user.name=V", "-c", "user.email=v@example.invalid", "commit", "-qm", "fixture")
    digest = hashlib.sha256(repository_contract_request(task, "magnitude.py", src).encode()).hexdigest()
    contracts = base / "contracts.json"
    contracts.write_text(json.dumps({digest: {"entry_point": "magnitude", "cases": [{"args": [-2], "expected": 2},
                                                                                    {"args": [9], "expected": 9}]}}))
    return {"workspace": str(ws), "contracts": str(contracts), "task": task, "path": "magnitude.py"}


def smoke(base_url: str, key: str, agent: dict) -> dict:
    ok_chat = json.loads(_post(base_url + "/v1/chat/completions", {"model": "vincent-tiny", "temperature": 0,
                                                                   "messages": [{"role": "user", "content": "12+30="}]}, key)[1])
    _, raw = _post(base_url + "/v1/chat/completions", {"model": "vincent-tiny", "stream": True, "temperature": 0,
                                                       "messages": [{"role": "user", "content": "7+8="}]}, key)
    chunks = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
    streamed = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    try:
        _post(base_url + "/v1/chat/completions", {"model": "vincent-tiny", "messages": [{"role": "user", "content": "1+1="}]}, "wrong")
        unauth = 200
    except urllib.error.HTTPError as e:
        unauth = e.code
    status, run = _post(base_url + "/v1/agent/runs", {"task": agent["task"], "path": agent["path"], "model": "vincent-tiny",
                                                      "seconds": 30, "wait": True}, key)
    run = json.loads(run)
    with urllib.request.urlopen(urllib.request.Request(base_url + "/v1/agent/usage", headers={"Authorization": f"Bearer {key}"})) as r:
        usage = json.loads(r.read())
    return {"chat": {"prompt": "12+30=", "reply": ok_chat["choices"][0]["message"]["content"], "usage": ok_chat["usage"],
                     "model": ok_chat["model"]},
            "stream": {"prompt": "7+8=", "reply": streamed, "chunks": len(chunks), "finish": chunks[-1]["choices"][0]["finish_reason"]},
            "unauthenticated_status": unauth,
            "agent_run": {"http_status": status, "status": run.get("status"), "model_calls": run.get("model_calls"),
                          "check": run.get("check")},
            "quota_usage": usage}


# ------------------------------------------------------------------------------------------------ 3. evaluate
def evaluate(out: Path, base_url: str, key_env: str, heldout: Path, n_reasoning: int = 4) -> dict:
    from vincent.benchmarks.realeval import harness as H
    models = out / "realeval_models.yaml"
    models.write_text(json.dumps({"models": [{"id": "vincent-tiny-v1", "base_url": base_url + "/v1", "model": "vincent-tiny@v1",
                                              "api_key_env": key_env, "temperature": 0.0, "max_tokens": 8, "timeout": 60,
                                              "price_per_mtok": {"input": 0.0, "output": 0.0}, "label": "local-own-weights"}]}))
    specs = H.load_models(models)
    reports = {}
    for name, suites, n in (("heldout_addition", ["custom"], 0), ("reasoning", ["math", "logic", "longctx"], n_reasoning)):
        plan = H.build_plan(specs, suites, n_per_suite=n, custom=heldout)
        rep = H.run(plan, out / "realeval" / name, H.Budget(5000, 10 ** 8, 0.0))
        rep["resultsdb_ids"] = H.record(rep, plan, out / "results.db")
        reports[name] = rep
    return reports


def demo(out: Path, steps: int) -> dict:
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    ckpt = train_tiny(out, steps)
    models_file = write_registry(out, ckpt)
    agent = agent_workspace(out)
    key = secrets.token_hex(16)
    os.environ.update({"VINCENT_API_KEY": key, "VINCENT_CHAT_QUOTAS": "1", "VINCENT_AGENT_ENABLED": "1",
                       "VINCENT_AGENT_MODELS": "vincent-tiny", "VINCENT_AGENT_WORKSPACE": agent["workspace"],
                       "VINCENT_CODE_CONTRACTS": agent["contracts"], "VINCENT_AGENT_USAGE_DB": str(out / "usage.db"),
                       "VINCENT_AGENT_TOKEN_QUOTA": "2000000", "VINCENT_STANDALONE_KEY": key})
    os.environ.pop("VINCENT_ALLOW_ANONYMOUS", None)
    server, base = serve(models_file, _free_port())
    try:
        sm = smoke(base, key, agent)
        ev = evaluate(out, base, "VINCENT_STANDALONE_KEY", out / "heldout.jsonl")
    finally:
        server.should_exit = True
    result = {"what": "Vincent own-weights path on CPU (toy TinyLM; not a capability result beyond 2-operand addition)",
              "checkpoint": ckpt, "registry": str(models_file), "serve": sm,
              "eval": {k: {"complete": v["complete"], "summary": v["summary"], "plan_hash": v["plan"]["plan_hash"]}
                       for k, v in ev.items()}}
    (out / "standalone_report.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


# ------------------------------------------------------------------------------------------------ HF path
def build_tiny_hf(directory: Path, seed: int = 0) -> Path:
    """A tiny RANDOM Llama-architecture model + locally trained BPE tokenizer (no download), for path tests only."""
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    torch.manual_seed(seed)
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    corpus = ["user: what is 2+2? assistant: 4", "the quick brown fox jumps over the lazy dog"] * 20
    tok.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=300, special_tokens=["<unk>", "<s>", "</s>", "<pad>"],
                                                        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    from tokenizers import decoders
    tok.decoder = decoders.ByteLevel()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<s>", eos_token="</s>", unk_token="<unk>", pad_token="<pad>")
    fast.chat_template = ("{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}"
                          "{% if add_generation_prompt %}assistant:{% endif %}")
    cfg = LlamaConfig(vocab_size=len(fast), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=256, bos_token_id=1, eos_token_id=2, pad_token_id=3)
    LlamaForCausalLM(cfg).save_pretrained(str(directory), safe_serialization=True)
    fast.save_pretrained(str(directory))
    return Path(directory)


def make_lora_adapter(base: Path, out: Path, seed: int = 0) -> Path:
    """A LoRA adapter with NON-zero B (as if trained) so the merge visibly changes the weights."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    torch.manual_seed(seed)
    m = get_peft_model(AutoModelForCausalLM.from_pretrained(str(base)),
                       LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], init_lora_weights=False))
    m.save_pretrained(str(out))
    return out


def hf_demo(out: Path) -> dict:
    from fastapi.testclient import TestClient

    from vincent.serve.app import create_app
    from vincent.serve.registry import ModelRegistry
    from vincent.training.checkpoint import merge_lora_hf, vllm_serving
    out = out.resolve()
    base = build_tiny_hf(out / "base")
    adapter = make_lora_adapter(base, out / "adapter")
    sha = merge_lora_hf(base, adapter, out / "merged", {"note": "random tiny model; path test only"})
    reg = ModelRegistry({"models": {"vincent-hf": {"default": "v1", "versions": {
        "v1": {"backend": "transformers", "path": str(out / "merged"), "manifest_sha256": sha, "device": "cpu"}}}}})
    key = secrets.token_hex(8)
    os.environ["VINCENT_API_KEY"] = key
    c = TestClient(create_app(reg))
    r = c.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"},
               json={"model": "vincent-hf", "max_tokens": 5, "temperature": 0, "messages": [{"role": "user", "content": "what is 2+2?"}]})
    result = {"merged": str(out / "merged"), "manifest_sha256": sha, "chat_status": r.status_code, "chat": r.json(),
              "vllm": vllm_serving(str(out / "merged"), "vincent-hf"),
              "vllm_lora": vllm_serving(str(base), "vincent-hf", adapter_dir=str(adapter))}
    (out / "hf_report.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo")
    d.add_argument("--out", type=Path, default=ROOT / "runs" / "standalone")
    d.add_argument("--steps", type=int, default=600)
    h = sub.add_parser("hf-demo")
    h.add_argument("--out", type=Path, default=ROOT / "runs" / "standalone_hf")
    m = sub.add_parser("hf-merge")
    m.add_argument("--base", type=Path, required=True)
    m.add_argument("--adapter", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--dtype", default="bfloat16")
    v = sub.add_parser("vllm-config")
    v.add_argument("--model", required=True)
    v.add_argument("--name", required=True)
    v.add_argument("--adapter")
    v.add_argument("--tp", type=int, default=1)
    v.add_argument("--lora-rank", type=int, default=None, help="adapter rank (default: read adapter_config.json)")
    a = p.parse_args(argv)
    if a.cmd == "demo":
        r = demo(a.out, a.steps)
        print(json.dumps({"serve": r["serve"], "eval": {k: {s: {m: {x: b[x] for x in ("n", "accuracy", "wilson95",
                         "latency_p50_s", "total_tokens")} for m, b in v.items()} for s, v in e["summary"].items()}
                          for k, e in r["eval"].items()}}, indent=2))
    elif a.cmd == "hf-demo":
        r = hf_demo(a.out)
        print(json.dumps({k: r[k] for k in ("merged", "manifest_sha256", "chat_status", "vllm", "vllm_lora")}, indent=2))
    elif a.cmd == "hf-merge":
        from vincent.training.checkpoint import merge_lora_hf
        print(json.dumps({"out": str(a.out), "manifest_sha256": merge_lora_hf(a.base, a.adapter, a.out, dtype=a.dtype)}))
    else:
        from vincent.training.checkpoint import vllm_serving
        print(json.dumps(vllm_serving(a.model, a.name, adapter_dir=a.adapter, tensor_parallel=a.tp, lora_rank=a.lora_rank), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

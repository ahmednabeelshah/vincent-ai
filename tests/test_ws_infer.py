import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import collections  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
from http.server import BaseHTTPRequestHandler, HTTPServer  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from vincent.serve import auth, create_app  # noqa: E402
from vincent.serve.backends import BackendBase, MockBackend  # noqa: E402
from vincent.serve.infra import budget as B  # noqa: E402
from vincent.serve.infra import engines as E  # noqa: E402
from vincent.serve.infra.batching_backend import BatchingTinyLMBackend  # noqa: E402
from vincent.serve.infra.hotswap import SLO, ManagedRegistry, RolloutController  # noqa: E402
from vincent.serve.infra.kv_decoder import (ContiguousKV, extend, generate_kv, greedy_tokens_kv,  # noqa: E402
                                            greedy_tokens_recompute, logits_full)
from vincent.serve.infra.loadtest import run_load_test  # noqa: E402
from vincent.serve.infra.paged import BlockManager, OutOfBlocks  # noqa: E402
from vincent.serve.infra.quant import logit_agreement, model_nbytes, quantize_model  # noqa: E402
from vincent.serve.infra.scheduler import ContinuousBatchingEngine, EngineConfig, Request, poisson_trace, simulate  # noqa: E402
from vincent.serve.infra.speculative import (accept_reject, autoregressive_generate, emitted_distribution,  # noqa: E402
                                             speculative_generate, SpecStats)
from vincent.training.tinylm import BOS, TOK, TinyConfig, TinyLM, generate  # noqa: E402

torch.set_num_threads(1)


def tiny(seed=0, **kw):
    kw.setdefault("max_len", 96)
    return TinyLM(TinyConfig(**kw), seed=seed).eval()


# ------------------------------------------------------------------ KV cache
@pytest.mark.parametrize("moe", [0, 4])
def test_kv_cache_logits_and_greedy_match_recompute(moe):
    m = tiny(1, n_experts=moe)
    ids = [BOS] + TOK.encode("12+30=hello world")
    c = ContiguousKV(m)
    chunks = [extend(m, c, ids[:5]), extend(m, c, ids[5:6]), extend(m, c, ids[6:])]
    assert torch.allclose(torch.cat(chunks), logits_full(m, ids), atol=1e-4)
    assert greedy_tokens_kv(m, ids, 30, stop_on_eos=False) == greedy_tokens_recompute(m, ids, 30, stop_on_eos=False)


def test_generate_kv_is_drop_in_for_generate_incl_seeded_sampling():
    m = tiny(2)
    ps = ["1+2=", "hello", "abc*7="]
    assert generate_kv(m, ps, 20) == generate(m, ps, 20)
    g1, g2 = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    assert generate_kv(m, ps, 15, 1.0, 2, g1) == generate(m, ps, 15, 1.0, 2, g2)


def test_contiguous_cache_truncate_rolls_back():
    m = tiny(3)
    ids = [BOS] + TOK.encode("abcdef")
    c = ContiguousKV(m)
    extend(m, c, ids)
    c.truncate(3)
    assert torch.allclose(extend(m, c, ids[3:]), logits_full(m, ids)[3:], atol=1e-4)
    with pytest.raises(ValueError):
        extend(m, ContiguousKV(m, capacity=4), ids)


# ------------------------------------------------------------------ paged block manager
def test_block_manager_alloc_free_and_refcounts():
    bm = BlockManager(num_blocks=8, block_size=4)
    assert bm.allocate("a", list(range(9))) == 0            # 9 tokens + 1 slot -> 3 blocks
    assert len(bm.table("a")) == 3 and bm.num_free() == 5
    bm.reserve("a", 13)
    assert len(bm.table("a")) == 4
    assert not bm.can_allocate(list(range(20)))              # needs 6 blocks, 4 left
    with pytest.raises(OutOfBlocks):
        bm.allocate("b", list(range(20)))
    bm.free_seq("a")
    assert bm.num_free() == 8 and all(r == 0 for r in bm.ref)
    u = BlockManager(4, 4)
    u.allocate("x", [1, 2, 3, 4, 5])
    st = u.utilisation({"x": 5})
    assert st["slots_reserved"] == 8 and abs(st["internal_fragmentation"] - 3 / 8) < 1e-9


def test_prefix_cache_hits_sharing_and_lru_eviction():
    bm = BlockManager(num_blocks=6, block_size=4, enable_prefix_caching=True)
    shared = list(range(100, 108))                           # 2 full blocks
    assert bm.allocate("a", shared + [1, 2]) == 0
    bm.commit("a", shared + [1, 2])
    assert bm.allocate("b", shared + [3]) == 8               # both blocks reused
    assert bm.table("a")[:2] == bm.table("b")[:2] and bm.ref[bm.table("a")[0]] == 2
    bm.free_seq("a")
    bm.free_seq("b")
    assert len(bm.evictable) == 2 and bm.num_free() == 6     # cached blocks stay reusable but count as free
    assert bm.allocate("c", shared + [9]) == 8               # hit after free
    bm.free_seq("c")
    bm.allocate("d", list(range(23)))                        # needs all 6 blocks -> evicts cached ones
    assert bm.stats.evictions == 2 and bm.cached == {}
    assert bm.stats.hit_blocks == 4 and 0 < bm.stats.token_hit_rate < 1
    with pytest.raises(OutOfBlocks):
        bm.allocate("e", [1, 2])


def test_prefix_cache_never_shares_last_prompt_token():
    bm = BlockManager(num_blocks=8, block_size=4, enable_prefix_caching=True)
    toks = list(range(8))
    bm.allocate("a", toks)
    bm.commit("a", toks)
    assert bm.allocate("b", toks) == 4                       # (8-1)//4 = 1 block max


# ------------------------------------------------------------------ continuous batching
@pytest.mark.parametrize("num_blocks,prefix", [(200, False), (10, False), (12, True)])
def test_engine_greedy_equals_single_sequence_decoding_under_preemption(num_blocks, prefix):
    m = tiny(1, max_len=128)
    reqs = poisson_trace(8, 100.0, 0, out_len=(5, 25), shared_prefix=list(range(10, 26)), prefix_frac=0.5 if prefix else 0)
    eng = ContinuousBatchingEngine(m, EngineConfig(num_blocks=num_blocks, block_size=8, enable_prefix_caching=prefix))
    seqs = [eng.add(Request(list(r.prompt), r.max_new, ignore_eos=True)) for r in reqs]
    eng.run_all()
    for s in seqs:
        assert s.output == greedy_tokens_kv(m, s.req.prompt, s.req.max_new, stop_on_eos=False)
    if num_blocks <= 12:
        assert eng.preemptions > 0
    if prefix:
        assert eng.bm.stats.hit_tokens > 0
    assert all(r == 0 for r in eng.bm.ref)                   # everything freed


def test_engine_rejects_impossible_and_static_policy_drains_batches():
    m = tiny(0, max_len=64)
    eng = ContinuousBatchingEngine(m, EngineConfig(num_blocks=2, block_size=4))
    with pytest.raises(ValueError):
        eng.add(Request(list(range(3, 20)), 8))
    st = ContinuousBatchingEngine(m, EngineConfig(policy="static", max_num_seqs=2))
    a, b, c = (st.add(Request([1, 5, 6], n, ignore_eos=True)) for n in (2, 6, 2))
    st.run_all()
    assert c.first_token_at >= b.finished_at                 # third request waited for the whole first batch
    with pytest.raises(ValueError):
        ContinuousBatchingEngine(m, EngineConfig(policy="bogus"))


def test_simulate_reports_metrics_and_continuous_beats_static_on_ttft():
    m = tiny(0, d=32, layers=1, max_len=96)
    tr = poisson_trace(16, 400.0, 1, out_len=(4, 40))
    cont = simulate(m, tr, EngineConfig(max_num_seqs=8))
    stat = simulate(m, tr, EngineConfig(max_num_seqs=8, policy="static"))
    assert cont["generated_tokens"] == stat["generated_tokens"] == sum(r.max_new for r in tr)
    assert cont["ttft_p50_s"] < stat["ttft_p50_s"]
    assert 0 < cont["kv_util_contiguous"] < cont["kv_util_paged"] <= 1


# ------------------------------------------------------------------ speculative decoding
def test_accept_reject_closed_form_equals_target():
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        p, q = torch.rand(7, generator=g).softmax(0), (3 * torch.rand(7, generator=g)).softmax(0)
        assert torch.allclose(emitted_distribution(p, q), p, atol=1e-6)


def test_accept_reject_monte_carlo_matches_target():
    from scipy.stats import chisquare
    g = torch.Generator().manual_seed(1)
    p = torch.tensor([0.5, 0.2, 0.15, 0.1, 0.05])
    q = torch.tensor([0.1, 0.1, 0.2, 0.3, 0.3])
    N = 6000
    cnt = collections.Counter()
    for _ in range(N):
        x = int(torch.multinomial(q, 1, generator=g))
        n, y = accept_reject(torch.stack([p, p]), q[None], [x], g)
        cnt[x if n == 1 else y] += 1
    assert chisquare([cnt[i] for i in range(5)], [float(x) * N for x in p.double()]).pvalue > 1e-3


def test_speculative_greedy_identical_and_sampling_distribution_matches_target():
    from scipy.stats import chisquare
    T, D = tiny(0, d=64, layers=2, max_len=64), tiny(1, d=32, layers=1, max_len=64)
    prompt = [BOS] + TOK.encode("12+30=")
    for k in (1, 3, 5):
        st = SpecStats()
        assert speculative_generate(T, D, prompt, 30, k=k, stats=st) == greedy_tokens_kv(T, prompt, 30)
        assert st.target_forwards <= 30
    assert speculative_generate(T, T, prompt, 20, k=4) == greedy_tokens_kv(T, prompt, 20)   # self-draft: alpha = 1
    st = SpecStats()
    speculative_generate(T, T, prompt, 20, k=4, stats=st, stop_on_eos=False)
    assert st.acceptance_rate == 1.0 and st.tokens_per_target_forward == 5.0
    # second emitted token, sampled at T=1, aggregated into 8 bins of the target's own conditional
    g = torch.Generator().manual_seed(0)
    c = ContiguousKV(T)
    p1 = torch.softmax(extend(T, c, prompt)[-1], -1)
    N = 1500
    first = collections.Counter()
    for _ in range(N):
        first[speculative_generate(T, D, prompt, 2, k=2, temperature=1.0, gen=g, stop_on_eos=False)[0]] += 1
    order = p1.argsort(descending=True)
    bins = [order[i::8] for i in range(8)]
    obs = [sum(first[int(t)] for t in b) for b in bins]
    exp = [float(p1[b].double().sum()) for b in bins]
    exp = [e * N / sum(exp) for e in exp]
    assert chisquare(obs, exp).pvalue > 1e-3


def test_autoregressive_baseline_matches_generate_kv_greedy():
    m = tiny(4)
    prompt = [BOS] + TOK.encode("7*8=")
    assert TOK.decode(autoregressive_generate(m, prompt, 12)) == generate_kv(m, ["7*8="], 12)[0][0]


# ------------------------------------------------------------------ quantisation
@pytest.mark.parametrize("moe", [0, 4])
def test_int8_and_nf4_quantization(moe):
    m = tiny(0, n_experts=moe)
    ids = torch.randint(3, 98, (2, 32), generator=torch.Generator().manual_seed(0))
    q8, q4 = quantize_model(m, "int8"), quantize_model(m, "nf4")
    a8, a4 = logit_agreement(m, q8, ids), logit_agreement(m, q4, ids)
    assert a8["kl_per_token"] < 1e-4 and a8["top1_agreement"] > 0.95
    assert a4["kl_per_token"] < 1e-2 and a8["kl_per_token"] < a4["kl_per_token"]
    assert model_nbytes(q4) < model_nbytes(q8) < 0.4 * model_nbytes(m)
    assert generate_kv(q8, ["ab"], 4)[0][0] is not None      # quantised modules work in the KV decoder
    with pytest.raises(ValueError):
        quantize_model(m, "int3")


# ------------------------------------------------------------------ reasoning budgets
def test_budget_controller_cap_and_early_exit():
    c = B.ThinkingBudgetController(B.BudgetConfig.for_effort("low", scale=0.01))   # 10 tokens
    acts = [c.observe(0.3) for _ in range(10)]
    assert acts[-1] == c.END and c.reason == "budget" and c.n == 10
    e = B.ThinkingBudgetController(B.BudgetConfig(max_thinking=100, min_thinking=4, window=4, tau=0.9))
    acts = [e.observe(x) for x in [0.2, 0.5, 0.95, 0.97, 0.99, 0.99, 0.99, 0.99]]
    assert e.reason == "confident_tokens" and acts.index(e.END) == 5
    probe = B.ThinkingBudgetController(B.BudgetConfig(max_thinking=1000, min_thinking=1, probe_every=10, patience=2),
                                       probe=lambda n: ("42", 0.95 if n >= 20 else 0.5))
    while probe.thinking:
        probe.observe(0.1)
    assert probe.reason == "confident_answer" and probe.n == 30
    assert B.ThinkingBudgetController(B.BudgetConfig.for_effort("none")).start_with_no_thinking()
    with pytest.raises(ValueError):
        B.BudgetConfig.for_effort("ultra")


def test_budget_logits_processor_forces_end_of_thinking_on_tiny_qwen3(tmp_path):
    transformers = pytest.importorskip("transformers")
    sys.path.insert(0, str(Path(__file__).parent))
    from helpers import make_tiny_hf
    make_tiny_hf(tmp_path)
    tok = transformers.AutoTokenizer.from_pretrained(tmp_path)
    m = transformers.AutoModelForCausalLM.from_pretrained(tmp_path).eval()
    inp = tok(["1+2="], return_tensors="pt")
    P, end = inp["input_ids"].shape[1], 7
    ctl = B.ThinkingBudgetController(B.BudgetConfig(max_thinking=5, min_thinking=5))
    lp = B.ThinkingBudgetLogitsProcessor([ctl], end_id=end, prompt_len=P)
    out = m.generate(**inp, max_new_tokens=10, do_sample=False, pad_token_id=0,
                     logits_processor=transformers.LogitsProcessorList([lp]))[0, P:].tolist()
    assert out[5] == end and ctl.reason == "budget"


# ------------------------------------------------------------------ hot swap + canary
SPEC = {"models": {"vincent-1": {"default": "stable", "aliases": {"stable": "v1"}, "versions": {
    "v1": {"backend": "mock", "reply": "one", "eval": {"macro_acc": 0.5}, "promoted": True},
    "v2": {"backend": "mock", "reply": "two"},
    "v3": {"backend": "flaky"},
    "v4": {"backend": "slow"}}}}}


class Flaky(BackendBase):
    def __init__(self, p=0.5):
        import random
        self.r, self.p = random.Random(0), p

    def stream(self, messages, max_tokens=256, temperature=0.7, stop=None):
        if self.r.random() < self.p:
            raise RuntimeError("boom")
        yield "flaky"


class Gated(MockBackend):
    def __init__(self):
        super().__init__("gated")
        self.go, self.entered = threading.Event(), threading.Event()

    def stream(self, messages, max_tokens=256, temperature=0.7, stop=None):
        self.entered.set()
        self.go.wait(5)
        yield from super().stream(messages, max_tokens, temperature, stop)


def _reg(**f):
    return ManagedRegistry(json.loads(json.dumps(SPEC)), factories=f, test_backends=tuple(f))


def test_hot_swap_inflight_requests_finish_on_old_version():
    reg = _reg()
    old_b = Gated()
    reg._cache[("vincent-1", "v1")] = old_b
    res = {}
    t = threading.Thread(target=lambda: res.setdefault("r", reg.get("vincent-1")[1].generate([{"role": "user", "content": "x"}])))
    t.start()
    assert old_b.entered.wait(5)
    old_slot = reg.hot_swap("vincent-1", "v2")
    rid, b, _ = reg.get("vincent-1")
    assert rid == "vincent-1@v2" and b.generate([{"role": "user", "content": "y"}])["text"].strip() == "two"
    assert not old_slot.drained.is_set() and old_slot.inflight == 1
    old_b.go.set()
    t.join(5)
    assert res["r"]["text"].strip() == "gated" and old_slot.drained.wait(1)
    assert reg.resolve("vincent-1")[1] == "v2"
    with pytest.raises(RuntimeError):                          # failed warm-up aborts the swap
        reg.hot_swap("vincent-1", "v1", check=lambda out: False)
    assert reg.get("vincent-1")[0] == "vincent-1@v2"


def test_canary_rollback_on_errors_and_promotion_when_healthy(monkeypatch):
    msgs = [{"role": "user", "content": "q"}]
    reg = _reg(flaky=lambda **k: Flaky(0.5))
    ro = RolloutController(reg, "vincent-1", "v3", SLO(min_requests=10), stages=(0.5, 1.0))
    ro.start()
    for _ in range(60):
        assert reg.get("vincent-1")[1].generate(msgs)["text"]     # failover hides canary errors from clients
        if ro.evaluate() != "running":
            break
    assert ro.state == "rolled_back" and "error_rate" in ro.events[-1]["reason"]
    assert reg.get("vincent-1")[0] == "vincent-1@v1" and "rolled_back" in reg.spec["models"]["vincent-1"]["versions"]["v3"]

    reg2 = _reg()
    ro2 = RolloutController(reg2, "vincent-1", "v2", SLO(min_requests=5, max_p95_ratio=1e6), stages=(0.3, 1.0), eval_fn=lambda b: 0.7)
    ro2.start()
    monkeypatch.setenv("VINCENT_API_KEY", "k")
    auth._fails.clear()
    client = TestClient(create_app(reg2))
    for _ in range(80):
        r = client.post("/v1/chat/completions", headers={"Authorization": "Bearer k"},
                        json={"model": "vincent-1", "messages": msgs})
        assert r.status_code == 200
        if ro2.evaluate() != "running":
            break
    assert ro2.state == "promoted" and reg2.resolve("vincent-1")[1] == "v2"
    assert reg2.spec["models"]["vincent-1"]["versions"]["v2"]["eval"]["macro_acc"] == 0.7
    assert client.post("/v1/chat/completions", headers={"Authorization": "Bearer k"},
                       json={"model": "vincent-1", "messages": msgs}).json()["model"] == "vincent-1@v2"


def test_canary_rollback_on_latency_and_eval_regression():
    import time as _t

    class Slow(MockBackend):
        def stream(self, *a, **k):
            _t.sleep(0.01)
            yield "slow"
    reg = _reg(slow=lambda **k: Slow())
    ro = RolloutController(reg, "vincent-1", "v4", SLO(min_requests=5, max_p95_ratio=2.0), stages=(0.5, 1.0))
    ro.start()
    for _ in range(60):
        reg.get("vincent-1")[1].generate([{"role": "user", "content": "q"}])
        if ro.evaluate() != "running":
            break
    assert ro.state == "rolled_back" and "p95" in ro.events[-1]["reason"]
    reg2 = _reg()
    ro2 = RolloutController(reg2, "vincent-1", "v2", SLO(min_requests=3), stages=(1.0,), eval_fn=lambda b: 0.3)
    ro2.start()
    for _ in range(10):
        reg2.get("vincent-1")[1].generate([{"role": "user", "content": "q"}])
    assert ro2.evaluate() == "rolled_back" and reg2.resolve("vincent-1")[1] == "v1"


# ------------------------------------------------------------------ vLLM / SGLang
def test_engine_detection_does_not_import_and_profiles_are_consistent(tmp_path):
    det = E.detect_engines()
    assert set(det) >= {"vllm", "sglang", "cuda"} and "vllm" not in sys.modules and "sglang" not in sys.modules
    paths = E.write_profiles(tmp_path)
    assert len(paths) == 5
    by = {p.stem: yaml.safe_load(p.read_text()) for p in paths}
    v = by["qwen3_32b_fp8_rtxpro6000_vllm"]
    for flag in ("--tensor-parallel-size 1", "--max-model-len 32768", "--gpu-memory-utilization 0.92", "--enable-prefix-caching",
                 "--kv-cache-dtype fp8", "--reasoning-parser qwen3", "--speculative-config"):
        assert flag in v["launch"]
    assert 4e5 < v["kv_plan"]["kv_token_capacity"] < 5e5
    a10 = by["qwen3_8b_awq_a10g_vllm"]
    assert "--quantization awq_marlin" in a10["launch"] and a10["kv_plan"]["weights_gib"] < 6
    s = by["qwen3_32b_fp8_rtxpro6000_sglang"]
    assert s["launch"].startswith("python -m sglang.launch_server") and "--mem-fraction-static" in s["launch"]
    assert E.ARCH["Qwen/Qwen3-32B"].kv_bytes_per_token() == 262144
    p = E.ServeProfile("x", "sglang", "Qwen/Qwen3-8B", "g", 24, enable_prefix_caching=False,
                       speculative={"algorithm": "EAGLE3", "draft_model": "d"})
    assert "--disable-radix-cache" in p.command() and "EAGLE3" in p.command()
    repo = Path(__file__).resolve().parents[1] / "configs" / "serve"
    assert sorted(x.name for x in repo.glob("*.yaml")) == sorted(x.name for x in paths)


def test_vllm_and_sglang_backends_against_stub_server():
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            body = {"/health": b"ok", "/v1/models": json.dumps({"data": [{"id": "vincent-1"}]}).encode(),
                    "/metrics": b"# HELP x\nvllm:num_requests_running{model=\"a\"} 3\nvllm:num_requests_running{model=\"b\"} 1\n"}[self.path]
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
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
    url = f"http://127.0.0.1:{srv.server_port}/v1"
    try:
        v = E.VLLMBackend(url, "vincent-1", enable_thinking=False)
        assert v.healthy() and v.models() == ["vincent-1"] and v.metrics()["vllm:num_requests_running"] == 4
        assert v.generate([{"role": "user", "content": "q"}])["text"] == "hello"
        assert seen[-1]["chat_template_kwargs"] == {"enable_thinking": False}
        s = E.SGLangBackend(url, "vincent-1", extra_body={"separate_reasoning": True})
        assert "".join(s.stream([{"role": "user", "content": "q"}])) == "hello" and seen[-1]["separate_reasoning"] is True
        from vincent.serve.registry import ModelRegistry
        reg = ModelRegistry({"models": {"m": {"default": "v", "versions": {"v": {"backend": "vllm", "base_url": url, "served_model": "x"}}}}})
        E.register_engine_factories(reg)
        assert isinstance(reg.get("m")[1], E.VLLMBackend)
    finally:
        srv.shutdown()
    assert not E.VLLMBackend("http://127.0.0.1:9/v1", "x").healthy()


# ------------------------------------------------------------------ API with batching backend + load test
def test_batching_backend_serves_api_and_load_test(monkeypatch):
    m = tiny(0, max_len=64)
    b = BatchingTinyLMBackend(m, EngineConfig(num_blocks=64, block_size=8), max_new=8)
    try:
        from vincent.serve.registry import ModelRegistry
        reg = ModelRegistry({"models": {"vincent-1": {"default": "v1", "versions": {"v1": {"backend": "b"}}}}}, factories={"b": lambda **k: b})
        monkeypatch.setenv("VINCENT_API_KEY", "k")
        auth._fails.clear()
        app = create_app(reg)
        c = TestClient(app)
        r = c.post("/v1/chat/completions", headers={"Authorization": "Bearer k"},
                   json={"model": "vincent-1", "temperature": 0, "max_tokens": 8, "messages": [{"role": "user", "content": "12+30="}]}).json()
        assert r["choices"][0]["message"]["content"] == generate_kv(m, ["12+30="], 8)[0][0]
        res = run_load_test(app, n_requests=16, concurrency=4, headers={"Authorization": "Bearer k"})
        assert res["errors"] == 0 and res["latency_p95_s"] >= res["latency_p50_s"] > 0 and res["throughput_rps"] > 0
    finally:
        b.close()

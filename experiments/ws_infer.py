"""ws_infer experiments (CPU, tiny models; mechanics evidence, not large-model results).

Writes docs/results/ws_infer.json.  Run:  nice -n 10 /opt/vvenv/bin/python experiments/ws_infer.py [--quick]
Sections: kv_cache, batching (continuous vs static, Poisson), prefix_cache, paged_memory, speculative, quantization,
reasoning_budget (synthetic reasoner), canary (simulated rollouts), load_test (OpenAI API).  Seeds 0,1,2 throughout.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import collections  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vincent.serve.infra import budget as B  # noqa: E402
from vincent.serve.infra.kv_decoder import generate_kv, time_fn  # noqa: E402
from vincent.serve.infra.quant import logit_agreement, model_nbytes, quantize_model  # noqa: E402
from vincent.serve.infra.scheduler import EngineConfig, poisson_trace, simulate  # noqa: E402
from vincent.serve.infra.speculative import SpecStats, autoregressive_generate, speculative_generate  # noqa: E402
from vincent.training import recipes as R  # noqa: E402
from vincent.training.tinylm import BOS, TOK, TinyConfig, TinyLM, generate  # noqa: E402

torch.set_num_threads(1)
SEEDS = (0, 1, 2)


def ms(xs):
    xs = [float(x) for x in xs]
    return {"mean": statistics.fmean(xs), "std": statistics.stdev(xs) if len(xs) > 1 else 0.0, "n": len(xs)}


def section(name):
    print(f"== {name}", flush=True)
    return time.perf_counter()


# ---------------------------------------------------------------------- 1. KV cache
def exp_kv(quick):
    t = section("kv_cache")
    out = {}
    for label, kw, new in (("d96_L3", dict(d=96, layers=3, heads=4, ff=256), 120), ("d256_L4", dict(d=256, layers=4, heads=8, ff=768), 120)):
        for bs in (1, 8):
            sp, same = [], []
            for s in SEEDS:
                m = TinyLM(TinyConfig(max_len=160, **kw), seed=s).eval()
                prompts = [f"{s}{i}+{i * 7}=" for i in range(bs)]
                a, b = generate(m, prompts, new), generate_kv(m, prompts, new)
                same.append(a == b)
                tr = time_fn(lambda: generate(m, prompts, new), 1 if quick else 2)
                tk = time_fn(lambda: generate_kv(m, prompts, new), 1 if quick else 2)
                sp.append(tr / tk)
            out[f"{label}_bs{bs}_new{new}"] = {"speedup": ms(sp), "greedy_identical": all(same)}
    out["seconds"] = time.perf_counter() - t
    return out


# ---------------------------------------------------------------------- 2-4. batching / prefix / paged memory
def exp_batching(quick):
    t = section("batching")
    n = 32 if quick else 64
    res = {}
    for rate in (50.0, 200.0):
        for pol in ("static", "continuous"):
            runs = []
            for s in SEEDS:
                m = TinyLM(TinyConfig(d=128, layers=4, heads=4, ff=384, max_len=192), seed=s).eval()
                tr = poisson_trace(n, rate, s, prompt_len=(4, 32), out_len=(8, 128))
                runs.append(simulate(m, tr, EngineConfig(num_blocks=512, block_size=16, max_num_seqs=16, policy=pol)))
            res[f"rate{int(rate)}_{pol}"] = {k: ms([r[k] for r in runs]) for k in
                                             ("throughput_tok_s", "latency_p50_s", "latency_p95_s", "ttft_p50_s", "ttft_p95_s",
                                              "engine_steps", "kv_util_paged", "kv_util_contiguous")}
    # KV-constrained: small pool forces preemption (recompute)
    runs = []
    for s in SEEDS:
        m = TinyLM(TinyConfig(d=128, layers=4, heads=4, ff=384, max_len=192), seed=s).eval()
        tr = poisson_trace(n, 200.0, s, prompt_len=(4, 32), out_len=(8, 128))
        runs.append(simulate(m, tr, EngineConfig(num_blocks=40, block_size=16, max_num_seqs=16)))
    res["rate200_continuous_kv640slots"] = {k: ms([r[k] for r in runs]) for k in ("throughput_tok_s", "latency_p95_s", "preemptions", "kv_util_paged")}
    res["seconds"] = time.perf_counter() - t
    return res


def exp_prefix(quick):
    t = section("prefix_cache")
    n = 32 if quick else 48
    res = {}
    for pc in (False, True):
        runs = []
        for s in SEEDS:
            m = TinyLM(TinyConfig(d=128, layers=4, heads=4, ff=384, max_len=192), seed=s).eval()
            sys_prompt = torch.randint(3, 98, (96,), generator=torch.Generator().manual_seed(100 + s)).tolist()
            tr = poisson_trace(n, 100.0, s, prompt_len=(4, 16), out_len=(4, 16), shared_prefix=sys_prompt, prefix_frac=0.8)
            runs.append(simulate(m, tr, EngineConfig(num_blocks=256, block_size=16, max_num_seqs=16, enable_prefix_caching=pc)))
        keys = ("throughput_tok_s", "ttft_p50_s", "ttft_p95_s", "latency_p50_s") + (("prefix_token_hit_rate",) if pc else ())
        res["on" if pc else "off"] = {k: ms([r[k] for r in runs]) for k in keys}
    res["setup"] = "96-token shared system prompt on 80% of requests, 4-16 token user suffix, 4-16 output tokens, block 16"
    res["seconds"] = time.perf_counter() - t
    return res


# ---------------------------------------------------------------------- 5. speculative decoding
def prog_data(n, seed):
    r = random.Random(seed)
    out = []
    for _ in range(n):
        a, s = r.randint(0, 150), r.randint(1, 3)
        out.append((f"{a}+{s}:", " ".join(str(a + s * i) for i in range(1, 11))))
    return out


def train_pair(seed, quick):
    d = prog_data(4000, seed)
    steps = 150 if quick else 300
    T = R.fresh(seed, d=128, layers=4, heads=4, ff=384)
    R.sft(T, d, steps=steps, bs=32, lr=3e-3, seed=seed)
    D = R.fresh(seed + 10, d=64, layers=1, heads=2, ff=128)
    R.sft(D, d, steps=steps, bs=32, lr=3e-3, seed=seed)
    return T.eval(), D.eval()


def exp_speculative(quick):
    t = section("speculative")
    pairs = {s: train_pair(s, quick) for s in SEEDS}
    res = {"setup": "target TinyLM d128 L4 (0.70M), draft d64 L1 (0.07M), both SFT on arithmetic-progression text; "
                    "one target forward verifies k drafts"}
    test = prog_data(12 if quick else 20, 99)
    for temp in (0.0, 1.0):
        for k in (2, 4, 6):
            acc, sp, tpf, ident = [], [], [], []
            for s in SEEDS:
                T, D = pairs[s]
                st = SpecStats()
                g1, g2 = torch.Generator().manual_seed(s), torch.Generator().manual_seed(s)
                prompts = [[BOS] + TOK.encode(p) for p, _ in test]
                outs = []
                ts = time_fn(lambda: outs.append([speculative_generate(T, D, p, 48, k, temp, g1, stats=st) for p in prompts]), 1)
                tb = time_fn(lambda: [autoregressive_generate(T, p, 48, temp, g2) for p in prompts], 1)
                if temp == 0:
                    ident.append(outs[0] == [autoregressive_generate(T, p, 48) for p in prompts])
                acc.append(st.acceptance_rate)
                tpf.append(st.tokens_per_target_forward)
                sp.append(tb / ts)
            r = {"acceptance_rate": ms(acc), "tokens_per_target_forward": ms(tpf), "wall_speedup": ms(sp)}
            if temp == 0:
                r["greedy_identical"] = all(ident)
            res[f"T{temp}_k{k}"] = r
    # distribution equality at T=1: 2-sample chi-square on the 4th emitted token, spec vs plain target sampling
    from scipy.stats import chi2_contingency
    T, D = pairs[0]
    prompt = [BOS] + TOK.encode("40+3:")
    N = 300 if quick else 1000
    g = torch.Generator().manual_seed(7)
    a = collections.Counter(tuple(speculative_generate(T, D, prompt, 4, 3, 1.0, g, stop_on_eos=False))[3] for _ in range(N))
    b = collections.Counter(tuple(autoregressive_generate(T, prompt, 4, 1.0, g, stop_on_eos=False))[3] for _ in range(N))
    keys = [x for x in set(a) | set(b) if a[x] + b[x] >= 10]
    other = [N - sum(a[x] for x in keys), N - sum(b[x] for x in keys)]
    table = [[a[x] for x in keys] + [other[0]], [b[x] for x in keys] + [other[1]]]
    if other[0] + other[1] == 0:
        table = [row[:-1] for row in table]
    chi = chi2_contingency(table)
    res["distribution_test"] = {"samples_each": N, "categories": len(table[0]), "chi2": float(chi.statistic), "p_value": float(chi.pvalue),
                                "note": "H0: speculative and target-only sampling have the same 4th-token distribution"}
    res["seconds"] = time.perf_counter() - t
    return res, pairs


# ---------------------------------------------------------------------- 6. quantisation
def exp_quant(pairs, quick):
    t = section("quantization")
    test = prog_data(20 if quick else 40, 123)
    rows = collections.defaultdict(lambda: collections.defaultdict(list))
    for s in SEEDS:
        T = pairs[s][0]
        ids = torch.nn.utils.rnn.pad_sequence([torch.tensor([BOS] + TOK.encode(p + " " + c)) for p, c in test[:16]], batch_first=True)
        for mode in ("fp32", "int8", "nf4"):
            m = T if mode == "fp32" else quantize_model(T, mode)
            outs = generate_kv(m, [p for p, _ in test], 40)
            rows[mode]["exact_match"].append(sum(o[0] == c for o, (_, c) in zip(outs, test)) / len(test))
            rows[mode]["weight_bytes"].append(model_nbytes(m))
            rows[mode]["decode_s"].append(time_fn(lambda: generate_kv(m, [p for p, _ in test[:8]], 40), 1))
            if mode != "fp32":
                for k, v in logit_agreement(T, m, ids).items():
                    rows[mode][k].append(v)
    res = {mode: {k: ms(v) for k, v in d.items()} for mode, d in rows.items()}
    res["note"] = "int8 uses torch._weight_int8pack_mm; NF4 dequantises per forward (CPU reference, slower than fp32)"
    res["seconds"] = time.perf_counter() - t
    return res


# ---------------------------------------------------------------------- 7. reasoning budgets (synthetic)
def exp_budget(quick):
    t = section("reasoning_budget")
    n = 150 if quick else 300
    scale = 0.125                                              # budgets 128 / 512 / 2048 thinking tokens

    def run(cfg_fn, seed):
        rng = random.Random(seed)
        correct, toks = 0, 0
        for _ in range(n):
            need = int(rng.lognormvariate(5.0, 1.0))           # thinking tokens this problem needs (median ~150)
            natural = int(need * rng.uniform(1.2, 2.5))        # the model's own </think> point (overthinking)
            ctl = B.ThinkingBudgetController(cfg_fn())
            while ctl.thinking and ctl.n < natural:
                ctl.observe(min(1.0, max(0.0, rng.gauss(0.95 if ctl.n >= need else 0.75, 0.08))))
            toks += ctl.n
            correct += 1 if ctl.n >= need else (rng.random() < 0.25)
        return correct / n, toks / n

    res = {"setup": "SYNTHETIC reasoner: needed thinking ~ LogNormal(5, 1) tokens, natural stop at need*U(1.2,2.5) "
                    "(overthinking); per-token max-prob ~ N(0.75,.08) before solving, N(0.95,.08) after; stopping before "
                    "`need` = 25% guess accuracy. Budgets = EFFORT_BUDGETS * 0.125. Validates controller mechanics only."}
    for eff in ("low", "medium", "high"):
        for tau in (None, 0.88, 0.92):
            def cfg_fn(eff=eff, tau=tau):
                return B.BudgetConfig.for_effort(eff, scale=scale, min_thinking=32, window=32, tau=tau if tau else 2.0)
            r = [run(cfg_fn, s) for s in SEEDS]
            res[f"{eff}_{'cap_only' if tau is None else f'early_exit_tau{tau}'}"] = {"accuracy": ms([a for a, _ in r]),
                                                                                    "mean_thinking_tokens": ms([b for _, b in r])}
    res["seconds"] = time.perf_counter() - t
    return res


# ---------------------------------------------------------------------- 8. canary rollouts (simulated backends)
def exp_canary(quick):
    from vincent.serve.backends import BackendBase, MockBackend
    from vincent.serve.infra.hotswap import SLO, ManagedRegistry, RolloutController
    t = section("canary")

    class Sim(BackendBase):
        def __init__(self, err, delay, seed):
            self.r, self.err, self.delay = random.Random(seed), err, delay

        def stream(self, messages, max_tokens=256, temperature=0.7, stop=None):
            if self.r.random() < self.err:
                raise RuntimeError("injected")
            time.sleep(self.delay)
            yield "ok"

    scen = {"healthy": (0.0, 0.002, 0.62), "errors_5pct": (0.05, 0.002, 0.62), "slow_3x": (0.0, 0.006, 0.62),
            "eval_regression": (0.0, 0.002, 0.40)}
    res = {}
    for name, (err, delay, ev) in scen.items():
        outcomes, reqs, client_errs = [], [], []
        for s in SEEDS:
            spec = {"models": {"m": {"default": "stable", "aliases": {"stable": "v1"}, "versions": {
                "v1": {"backend": "sim0", "eval": {"macro_acc": 0.6}, "promoted": True}, "v2": {"backend": "sim1"}}}}}
            reg = ManagedRegistry(spec, factories={"sim0": lambda **k: Sim(0.0, 0.002, s), "sim1": lambda **k: Sim(err, delay, s + 1)})
            ro = RolloutController(reg, "m", "v2", SLO(min_requests=40, max_error_rate=0.02, max_p95_ratio=1.5), seed=s,
                                   eval_fn=lambda b, ev=ev: ev)
            ro.start()
            n_req, errs = 0, 0
            while ro.state == "running" and n_req < 4000:
                try:
                    reg.get("m")[1].generate([{"role": "user", "content": "q"}])
                except Exception:
                    errs += 1
                n_req += 1
                if n_req % 10 == 0:
                    ro.evaluate()
            outcomes.append(ro.state)
            reqs.append(n_req)
            client_errs.append(errs)
        res[name] = {"outcomes": outcomes, "requests_to_decision": ms(reqs), "client_visible_errors": ms(client_errs)}
    res["setup"] = "stages 5/25/50/100%, >=40 canary requests per stage, SLO err<=2%, p95<=1.5x stable, eval>=stable-0.01; failover on"
    res["seconds"] = time.perf_counter() - t
    return res


# ---------------------------------------------------------------------- 9. API load test
def exp_load(quick):
    from vincent.serve import auth, create_app
    from vincent.serve.backends import TinyLMBackend
    from vincent.serve.infra.batching_backend import BatchingTinyLMBackend
    from vincent.serve.infra.loadtest import run_load_test
    from vincent.serve.registry import ModelRegistry
    t = section("load_test")
    os.environ["VINCENT_API_KEY"] = "loadtest-key"
    auth._fails.clear()
    H = {"Authorization": "Bearer loadtest-key"}
    res = {}
    n = 32 if quick else 64
    for conc in (1, 8):
        for name in ("mock", "tinylm_per_request", "tinylm_continuous_batching"):
            runs = []
            for s in SEEDS:
                m = TinyLM(TinyConfig(max_len=64), seed=s).eval()
                closer = None
                if name == "mock":
                    reg = ModelRegistry({"models": {"vincent-1": {"default": "v1", "versions": {"v1": {"backend": "mock"}}}}})
                else:
                    b = TinyLMBackend(m, max_new=16) if name == "tinylm_per_request" else BatchingTinyLMBackend(m, max_new=16, seed=s)
                    closer = getattr(b, "close", None)
                    reg = ModelRegistry({"models": {"vincent-1": {"default": "v1", "versions": {"v1": {"backend": "x"}}}}},
                                        factories={"x": lambda b=b, **k: b})
                try:
                    runs.append(run_load_test(create_app(reg), n, conc, headers=H))
                finally:
                    if closer:
                        closer()
            res[f"c{conc}_{name}"] = {k: ms([r[k] for r in runs]) for k in
                                      ("throughput_rps", "latency_p50_s", "latency_p95_s", "error_rate")}
    res["setup"] = f"{n} non-streaming requests/run, closed loop, uvicorn in-process + httpx.AsyncClient, max_tokens 16"
    res["seconds"] = time.perf_counter() - t
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "docs" / "results" / "ws_infer.json"))
    a = ap.parse_args()
    t0 = time.perf_counter()
    out = {"seeds": list(SEEDS), "torch_threads": torch.get_num_threads(), "quick": a.quick}
    out["kv_cache"] = exp_kv(a.quick)
    out["batching"] = exp_batching(a.quick)
    out["prefix_cache"] = exp_prefix(a.quick)
    out["speculative"], pairs = exp_speculative(a.quick)
    out["quantization"] = exp_quant(pairs, a.quick)
    out["reasoning_budget"] = exp_budget(a.quick)
    out["canary"] = exp_canary(a.quick)
    out["load_test"] = exp_load(a.quick)
    out["total_seconds"] = time.perf_counter() - t0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

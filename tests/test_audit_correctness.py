"""Independent correctness audit regressions (context budget, repo context, gates, MoE padding)."""
import json
import random

import pytest
import torch

from vincent import context_budget as cb
from vincent.improve import engine as E
from vincent.evalab import runner
from vincent.training import tinylm as T


# ---------------------------------------------------------------- context budget
def _turns(n, size, seed=0):
    rng = random.Random(seed)
    words = ["alpha", "beta", "parser_fn", "fooBar", "naïve", "日本語", "🙂"]
    return [{"role": "user" if i % 2 else "assistant",
             "content": f"#{i} " + " ".join(rng.choice(words) for _ in range(size))} for i in range(n)]


@pytest.mark.parametrize("budget", [1, 50, 100, 1024, 5000, 64000])
@pytest.mark.parametrize("n,size", [(1, 3), (7, 400), (40, 50), (600, 20)])
def test_select_history_budget_order_and_markers(budget, n, size):
    turns = _turns(n, size)
    out = cb.select_history(turns, "parser_fn foo bar", 16, budget)
    assert sum(len(m["content"]) for m in out) <= budget
    assert len(out) <= 16
    idx = [int(m["content"].split("#", 1)[1].split()[0]) if m["content"].startswith("#")
           else None for m in out]
    # every non-excerpted result keeps its original content and chronological order
    originals = {t["content"]: i for i, t in enumerate(turns)}
    pos = []
    for m in out:
        text = m["content"].replace(cb.EXCERPT_MARKER, "")
        hit = [i for c, i in originals.items() if text in c]
        assert hit, "excerpt must be extractive"
        pos.append(min(hit))
    assert pos == sorted(pos)
    del idx


def test_select_history_empty_and_degenerate():
    assert cb.select_history([], "q", 5, 100) == []
    assert cb.select_history(_turns(3, 5), "q", 0, 100) == []
    assert cb.select_history(_turns(3, 5), "", 5, 0) == []


def test_excerpt_never_exceeds_budget_with_multibyte():
    text = "日本語🙂 " * 5000 + "needle_term " + "x" * 3000
    for b in range(0, 400, 7):
        e = cb.excerpt(text, "needle_term", b)
        assert len(e) <= b


def test_fit_messages_preserves_system_and_active_and_budget():
    msgs = [{"role": "system", "content": "S" * 100}] + _turns(30, 300) + [{"role": "user", "content": "parser_fn?"}]
    out = cb.fit_messages(msgs, 8192, 1024)
    assert out[0] == msgs[0] and out[-1] == msgs[-1]
    assert cb.prompt_cost(out) <= 8192 - 1024 - 256
    assert [msgs.index(m) for m in out] == sorted(msgs.index(m) for m in out)
    with pytest.raises(ValueError):
        cb.fit_messages([{"role": "user", "content": "x" * 10000}], 4096, 1024)


@pytest.mark.parametrize("raw", ["", "{", "[1]", '{"m": true}', '{"m": 4095}', '{"m": "8192"}',
                                 '{"m": 1048577}', "[" * 5000 + "]" * 5000, json.dumps({"m": 1.5e4})])
def test_configured_window_malformed_is_none(monkeypatch, raw):
    monkeypatch.setenv("VINCENT_CONTEXT_WINDOWS", raw)
    assert cb.configured_window("m") is None


# ---------------------------------------------------------------- promotion gate
def _cfg(**kw):
    return E.EngineConfig(boot_iters=500, **kw)


def test_gate_rejects_null_nan_and_mismatched_scores():
    good = {"a": [1.0] * 20, "b": [1.0] * 20}
    for bad in ({"a": [None] * 20, "b": [1.0] * 20}, {"a": [float("nan")] * 20, "b": [1.0] * 20},
                {"a": [1.0] * 19, "b": [1.0] * 20}, {"a": [1.0] * 20}):
        assert not E.gate_decision({"a": [0.0] * 20, "b": [1.0] * 20}, bad, "a", ["b"], _cfg())["passed"]
    assert E.gate_decision({"a": [0.0] * 20, "b": [1.0] * 20}, good, "a", ["b"], _cfg())["passed"]


def test_gate_blocks_forgetting_and_bonferroni_widens():
    champ = {"a": [0.0] * 40, "b": [1.0] * 40}
    cand = {"a": [1.0] * 40, "b": [1.0] * 30 + [0.0] * 10}
    assert not E.gate_decision(champ, cand, "a", ["b"], _cfg())["passed"]
    # a marginal gain passes alone but not under a 50-way comparison correction
    c2 = {"a": [0.0] * 30, "b": [1.0] * 30}
    cand2 = {"a": [1.0] * 6 + [0.0] * 24, "b": [1.0] * 30}
    single = E.gate_decision(c2, cand2, "a", [], _cfg(), comparisons=1)
    multi = E.gate_decision(c2, cand2, "a", [], _cfg(), comparisons=50)
    assert multi["target_test"]["lo"] <= single["target_test"]["lo"]


# ---------------------------------------------------------------- evalab Bonferroni gate
def test_regression_gate_familywise_upper_bound():
    rows = lambda scores: {"rows": [{"id": i, "score": s, "domain": f"d{i % 3}"} for i, s in enumerate(scores)]}  # noqa: E731
    base = rows([1.0] * 300)
    assert runner.regression_gate(base, base)["passed"]
    assert not runner.regression_gate(rows([0.0] * 300), base)["passed"]
    pb = runner.paired_bootstrap([1, 0, 1], [0, 0, 1], iters=10, upper_tail=1e-9)
    assert pb["hi"] >= pb["delta"] - 1e-12


# ---------------------------------------------------------------- MoE padding
def _moe(seed=0):
    return T.TinyLM(T.TinyConfig(d=32, layers=2, heads=2, ff=48, max_len=24, n_experts=4, top_k=2), seed=seed)


def test_moe_right_padding_invariant_aux_logits_and_grads():
    torch.manual_seed(0)
    ids = torch.randint(3, T.ByteTok.vocab_size, (2, 10))
    padded = torch.cat([ids, torch.zeros(2, 6, dtype=torch.long)], 1)

    def run(x):
        m = _moe()
        logits = m(x)[:, :10]
        loss = logits.float().logsumexp(-1).mean() + m.aux_loss
        loss.backward()
        return logits.detach(), m.aux_loss.detach(), {n: p.grad.clone() for n, p in m.named_parameters()
                                                      if p.grad is not None}

    l1, a1, g1 = run(ids)
    l2, a2, g2 = run(padded)
    assert torch.allclose(l1, l2, atol=1e-5)
    assert torch.allclose(a1, a2, atol=1e-6)
    for n in g1:
        if n.startswith("pos"):
            continue  # extra (unused) positions only appear in the padded run
        assert torch.allclose(g1[n], g2[n], atol=1e-5), n


def test_moe_aux_gradcheck_double():
    m = _moe().double()
    moe = m.blocks[0].moe
    x = torch.randn(1, 5, 32, dtype=torch.double)
    valid = torch.tensor([[True, True, True, False, False]])

    w =moe.router.weight.detach().clone().requires_grad_(True)

    def aux_of(w):
        h = x.reshape(-1, 32)
        probs = torch.softmax(h @ w.t(), -1)
        topi = probs.topk(2, -1)[1]
        weights = valid.reshape(-1, 1).double()
        fr = (torch.nn.functional.one_hot(topi[:, 0], 4) * weights).sum(0) / weights.sum()
        return 4 * (fr * (probs * weights).sum(0) / weights.sum()).sum()

    assert torch.autograd.gradcheck(aux_of, (w,))
    moe.router.weight.data = w.detach()
    moe(x, valid)
    assert torch.allclose(moe.aux, aux_of(w).detach())



def test_fit_messages_accepts_structured_content_without_crashing():
    from vincent.context_budget import fit_messages, prompt_cost
    msgs = [{"role": "system", "content": "s"},
            {"role": "user", "content": [{"type": "text", "text": "x" * 6000}]},
            {"role": "assistant", "content": "y" * 6000},
            {"role": "user", "content": [{"type": "text", "text": "final question"}]}]
    out = fit_messages(msgs, 4096, 512)
    assert out[0]["role"] == "system" and out[-1] is msgs[-1]
    assert prompt_cost(out) <= 4096 - 512 - 256


def test_call_model_fits_tightest_fallback_window(monkeypatch):
    import json as _j
    import orchestrator as O
    key = next(k for k, v in O.REGISTRY.items() if v.get("fallback_ids"))
    fid = O.REGISTRY[key]["fallback_ids"][0]
    monkeypatch.setenv("VINCENT_CONTEXT_WINDOWS", _j.dumps({key: 200000, fid: 8192}))
    seen = {}
    monkeypatch.setattr(O, "is_available", lambda k: True)
    monkeypatch.setattr(O, "provider_cooling", lambda p: False)
    monkeypatch.setattr(O, "databricks_config_problem", lambda: None)
    for prov in O.PROVIDERS.values():
        monkeypatch.setenv(prov["env"], "x")
    monkeypatch.setenv("DATABRICKS_TOKEN", "x")
    def fake_post(url, headers, payload, left):
        seen["cost"] = sum(len(m["content"]) for m in payload["messages"])
        return {"choices": [{"message": {"content": "ok"}}]}
    monkeypatch.setattr(O, "_http_post", fake_post)
    msgs = [{"role": "user", "content": "old " * 5000}, {"role": "assistant", "content": "a"},
            {"role": "user", "content": "now"}]
    try:
        O.call_model(key, msgs, max_tokens=256)
    except Exception:
        pass
    assert seen and seen["cost"] < 8192

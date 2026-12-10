"""Workstream 4: capability-aware execution, explicit fallback boundaries, learned-vs-orchestration attribution."""
import pytest

from vincent.serve import capability as CP
from vincent.serve.backends import MockBackend


def fixed(mid, answers, source=CP.OWN, cost=1.0, sampled=None):
    """answers: family-keyed greedy answer; sampled: answer returned at temperature > 0."""
    calls = {"n": 0}

    def gen(messages, max_tokens, temperature):
        calls["n"] += 1
        fam = messages[-1]["content"].split("|")[0]
        a = answers.get(fam) if temperature == 0 or sampled is None else sampled.get(fam, answers.get(fam))
        return {"text": f"Final answer: {a}", "prompt_tokens": 3, "completion_tokens": 2}
    m = CP.LocalModel(mid, gen, source, cost)
    m.calls = calls
    return m


def msg(fam):
    return [{"role": "user", "content": f"{fam}|question"}]


def profile(m, fam_acc):
    p = CP.CapabilityProfile(m)
    for fam, (ok, n) in fam_acc.items():
        for i in range(n):
            p.record(fam, i < ok)
    return p


def test_backend_adapter_and_source_labels():
    m = CP.from_backend("mock", MockBackend("Final answer: 7"), source=CP.MOCK)
    r = m.generate([{"role": "user", "content": "x"}], 16, 0.0)
    assert "Final answer: 7" in r["text"]
    with pytest.raises(ValueError):
        CP.LocalModel("x", lambda *a: {}, source="weights-ish")


def test_cheapest_capable_local_model_answers_directly():
    cheap, big = fixed("cheap", {"a": "1"}, cost=1), fixed("big", {"a": "1"}, cost=9)
    prof = {"cheap": profile(cheap, {"a": (40, 40)}), "big": profile(big, {"a": (40, 40)})}
    r = CP.CapabilityRouter([cheap, big], prof, CP.FallbackPolicy()).execute("a", msg("a"))
    assert r.model == "cheap" and r.provenance == CP.OWN and r.learned_answer == "1" and big.calls["n"] == 0


def test_tool_is_labelled_orchestration_not_learned():
    m = fixed("m", {"a": "1"})
    router = CP.CapabilityRouter([m], {"m": profile(m, {"a": (40, 40)})}, CP.FallbackPolicy(),
                                 tools={"a": lambda text: "42"})
    r = router.execute("a", msg("a"))
    assert r.provenance == CP.TOOL and r.answer == "42" and r.learned_answer is None and m.calls["n"] == 0
    att = CP.attribution([r], [lambda a: a == "42"])
    assert att["tool_share"] == 1.0 and att["learned_acc"] is None
    off = CP.CapabilityRouter([m], {"m": profile(m, {"a": (40, 40)})}, CP.FallbackPolicy(allow_tools=False),
                              tools={"a": lambda text: "42"}).execute("a", msg("a"))
    assert off.provenance == CP.OWN


def test_orchestration_vote_when_below_threshold():
    m = fixed("m", {"a": "x"}, sampled={"a": "y"})
    prof = {"m": profile(m, {"a": (20, 40)})}             # mean .5: competent but below threshold .7
    r = CP.CapabilityRouter([m], prof, CP.FallbackPolicy(samples=5)).execute("a", msg("a"))
    assert r.provenance == "own_weights+orchestration" and r.answer == "y" and r.learned_answer == "x"
    att = CP.attribution([r], [lambda a: a == "y"])
    assert att["learned_acc"] == 0.0 and att["orchestration_lift"] == 1.0


def test_no_measured_competence_never_trusts_self_agreement():
    m = fixed("m", {"a": "wrong"})
    prof = {"m": profile(m, {"a": (0, 40)})}
    r = CP.CapabilityRouter([m], prof, CP.FallbackPolicy()).execute("a", msg("a"))
    assert r.provenance == "abstained_below_capability" and r.answer is None
    assert "no local model has measured competence" in r.fallback_reason


def test_upstream_boundary_is_explicit_and_default_off():
    m = fixed("m", {"a": "wrong"})
    up = fixed("up", {"a": "right"}, source=CP.UPSTREAM)
    prof = {"m": profile(m, {"a": (0, 40)})}
    r = CP.CapabilityRouter([m], prof, CP.FallbackPolicy(), upstream=up).execute("a", msg("a"), data_class="public")
    assert r.provenance == "abstained_below_capability" and "offline" in r.fallback_reason and up.calls["n"] == 0
    pol = CP.FallbackPolicy(offline=False, allow_upstream=True, max_upstream_calls=1)
    router = CP.CapabilityRouter([m], prof, pol, upstream=up)
    priv = router.execute("a", msg("a"), data_class="private")
    assert priv.provenance == "abstained_below_capability" and "may not leave the host" in priv.fallback_reason
    pub = router.execute("a", msg("a"), data_class="public")
    assert pub.provenance == CP.UPSTREAM and pub.answer == "right"
    again = router.execute("a", msg("a"), data_class="public")
    assert again.provenance == "abstained_below_capability" and "budget" in again.fallback_reason
    assert up.calls["n"] == 1


def test_upstream_models_cannot_masquerade_as_local():
    up = fixed("up", {}, source=CP.UPSTREAM)
    with pytest.raises(ValueError):
        CP.CapabilityRouter([up], {}, CP.FallbackPolicy())
    with pytest.raises(ValueError):
        CP.CapabilityRouter([fixed("m", {})], {}, CP.FallbackPolicy(), upstream=fixed("x", {}, source=CP.OWN))


def test_profile_lower_bound_is_conservative_and_measure_uses_checker():
    m = fixed("m", {"a": "1"})
    p = CP.CapabilityProfile(m).measure([("a", msg("a"), lambda t: "1" in t)] * 10)
    assert p.n("a") == 10 and p.mean("a") > p.lower("a") > 0.6
    q = CP.CapabilityProfile(m).measure([("a", msg("a"), lambda t: False)] * 3)
    assert q.lower("a") < 0.1


def test_provenance_follows_model_source_never_relabelled_as_own_weights():
    mock = fixed("mock", {"a": "1"}, source=CP.MOCK)
    r = CP.CapabilityRouter([mock], {"mock": profile(mock, {"a": (40, 40)})}, CP.FallbackPolicy()).execute("a", msg("a"))
    assert r.provenance == CP.MOCK
    att = CP.attribution([r], [lambda a: a == "1"])
    assert att["own_weights_share"] == 0.0 and att["final_acc_local_models"] == 1.0

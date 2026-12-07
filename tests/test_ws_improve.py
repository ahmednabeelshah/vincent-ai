import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

from vincent.improve import stats  # noqa: E402
from vincent.improve.resultsdb import ResultsDB, flatten  # noqa: E402

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------ results DB
def test_flatten_arbitrary_shapes():
    f = flatten({"a": 1, "b": {"c": [1.5, {"d": True}], "s": "x", "n": None}, "inf": float("inf")})
    assert f == {"a": 1.0, "b.c[0]": 1.5, "b.c[1].d": 1.0}
    assert flatten([1, 2]) == {"[0]": 1.0, "[1]": 2.0}
    assert flatten(3) == {"value": 3.0}


def test_resultsdb_insert_query_compare(tmp_path):
    with ResultsDB(tmp_path / "r.db") as db:
        for s in range(4):
            db.insert("ws_x", {"acc": 0.5 + 0.01 * s}, name="ctrl", hypothesis="h1", config={"lr": 1e-3}, seed=s, commit="abc")
            db.insert("ws_x", {"acc": 0.8 + 0.01 * s}, name="treat", hypothesis="h1", config={"lr": 3e-3}, seed=s, commit="abc")
        rows = db.query(workstream="ws_x", name="treat")
        assert len(rows) == 4 and rows[0]["config"] == {"lr": 3e-3} and rows[0]["git_commit"] == "abc"
        c = db.compare("acc", {"name": "ctrl"}, {"name": "treat"})
        assert c["welch"]["p"] < 0.01 and c["bootstrap"]["lo"] > 0.25
        assert db.leaderboard("acc", top=1)[0]["name"] == "treat"
        assert "acc" in db.metric_keys("ws_x")
        assert db.compare("acc", {"name": "nope"}, {"name": "treat"})["error"]


def test_importer_robust_and_idempotent(tmp_path):
    d = tmp_path / "results"
    d.mkdir()
    (d / "ws_a.json").write_text(json.dumps({"seed": 3, "git_commit": "deadbeef", "E1": {"acc": 0.9, "rows": [{"x": 1}, {"x": 2}]}}))
    (d / "ws_b.json").write_text(json.dumps([1, 2, {"y": 4}]))
    (d / "ws_c.json").write_text("{not json")
    (d / "ws_d.json").write_text("42")
    with ResultsDB(tmp_path / "r.db") as db:
        db.import_dir(d)
        db.import_dir(d)                                       # re-import replaces, does not duplicate
        rows = {r["workstream"]: r for r in db.query()}
        assert len(db.query()) == 4
        assert rows["ws_a"]["seed"] == 3 and rows["ws_a"]["git_commit"] == "deadbeef"
        assert rows["ws_a"]["metrics"]["E1.rows[1].x"] == 2.0
        assert rows["ws_b"]["metrics"]["[2].y"] == 4.0
        assert rows["ws_c"]["status"] == "parse_error"
        assert rows["ws_d"]["metrics"] == {"value": 42.0}
        assert db.raw(rows["ws_a"]["id"])["E1"]["acc"] == 0.9
        assert db.metric_values("E1.acc", workstream="ws_a") == [0.9]


def test_importer_on_repo_results(tmp_path):
    with ResultsDB(tmp_path / "r.db") as db:
        res = db.import_dir(ROOT / "docs" / "results")
        assert len(res) >= 1 and all(r["status"] in ("imported", "parse_error") for r in db.query())


# ------------------------------------------------------------------ stats
def test_holm_and_bh():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.benjamini_hochberg([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.04, 0.04])


def test_welch_and_bootstrap():
    a, b = [0.1, 0.12, 0.11, 0.13], [0.3, 0.32, 0.29, 0.31]
    assert stats.welch(a, b, "greater")["p"] < 1e-4 and stats.welch(a, b, "less")["p"] > 0.99
    assert stats.welch([1, 1], [1, 1])["p"] == 1.0 and stats.welch([0, 0], [1, 1])["p"] == 0.0
    pb = stats.paired_bootstrap([1] * 50 + [0] * 50, [0] * 50 + [0] * 50)
    assert pb["delta"] == 0.5 and pb["lo"] > 0.35
    assert stats.hedges_g(a, b) > 5


def test_paired_bootstrap_matches_evalab():
    from vincent.evalab.runner import paired_bootstrap as ref
    import random
    rng = random.Random(0)
    a = [float(rng.random() < 0.7) for _ in range(200)]
    b = [float(rng.random() < 0.6) for _ in range(200)]
    mine, theirs = stats.paired_bootstrap(a, b, 4000), ref(a, b, 4000)
    assert mine["delta"] == pytest.approx(theirs["delta"])
    assert mine["lo"] == pytest.approx(theirs["lo"], abs=0.02) and mine["hi"] == pytest.approx(theirs["hi"], abs=0.02)


# ------------------------------------------------------------------ skills
from vincent.improve import autoexp as A  # noqa: E402
from vincent.improve import engine as E  # noqa: E402
from vincent.improve import skills as S  # noqa: E402
from vincent.training import recipes as R  # noqa: E402


def test_skill_generation_exact_verified_and_partitioned():
    for name in S.SKILL_NAMES:
        tr = S.make(name, 200, 1, "train")
        gate = S.make(name, 50, 1, "gate")
        assert len(tr) == 200 and len(gate) == 50
        assert all(S.skill_of(p) == name for p, _ in tr + gate)
        assert all(S.verify_example(p, a) for p, a in tr + gate)
        assert not {p for p, _ in tr} & {p for p, _ in gate}
        assert {S.split_of(p) for p, _ in gate} == {"gate"}
    assert S.make("add_2d_carry", 5, 7) == S.make("add_2d_carry", 5, 7)


def test_verifier_rejects_corruption_and_error_types():
    data = S.make("sub_2d_borrow", 50, 0)
    kept, rej = S.verify_batch(S.corrupt(data, 0))
    assert kept == [] and rej == 50
    assert S.error_type("27+15=", "32") == "dropped_carry"
    assert S.error_type("42-17=", "35") == "borrow_error"
    assert S.error_type("3-15=", "12") == "sign_error"
    assert S.error_type("3-15=", "x") == "non_numeric" and S.error_type("3-15=", "-12") == "correct"
    assert S.features("57+68=") == {"op": "+", "len_a": 2, "len_b": 2, "carries": 2, "borrow": False, "negative": False, "len_result": 3}
    ea = S.error_analysis(["27+15=", "12+13="], ["32", "25"])
    assert ea["skills"]["add_2d_carry"]["acc"] == 0 and ea["skills"]["add_2d_nocarry"]["acc"] == 1


# ------------------------------------------------------------------ engine
def test_replay_buffer_reservoir():
    import random
    rb = E.ReplayBuffer(10, 0)
    rb.add("a", [(str(i), "x") for i in range(1000)])
    assert len(rb.items["a"]) == 10 and rb.seen["a"] == 1000
    assert len(rb.sample(7, random.Random(0))) == 7 and rb.sample(3, random.Random(0), ["missing"]) == []


def test_ewc_fisher_and_penalty():
    m = R.fresh(0, d=32, layers=1, heads=2, ff=64)
    F = E.fisher_diag(m, S.make("add_2d_nocarry", 64, 0), n_batches=2, bs=8)
    mean = sum(f.sum() for f in F.values()) / sum(f.numel() for f in F.values())
    assert float(mean) == pytest.approx(1.0, rel=1e-4)
    anchor = {n: p.detach().clone() for n, p in m.named_parameters()}
    assert float(E.ewc_penalty(m, anchor, F)) == 0.0
    with torch.no_grad():
        next(m.parameters()).add_(0.1)
    assert float(E.ewc_penalty(m, anchor, F)) > 0


def test_lora_merge_and_unwrap_exact():
    from vincent.training import lora
    m = R.fresh(0, d=32, layers=1, heads=2, ff=64)
    lora.apply_lora(m, r=4, alpha=8)
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, lora.LoRALinear):
                mod.B.normal_(0, 0.1)
    ids = torch.randint(3, 50, (2, 6))
    y0 = m(ids)
    E.merge_and_unwrap(m)
    assert not any(isinstance(x, lora.LoRALinear) for x in m.modules())
    assert torch.allclose(m(ids), y0, atol=1e-5) and all(p.requires_grad for p in m.parameters())


def test_gate_promotes_gain_and_rejects_forgetting():
    cfg = E.EngineConfig(min_gain=0.05, tol=0.05, boot_iters=500)
    champ = {"t": [0.0] * 50, "m": [1.0] * 50}
    good = {"t": [1.0] * 30 + [0.0] * 20, "m": [1.0] * 49 + [0.0]}
    forget = {"t": [1.0] * 30 + [0.0] * 20, "m": [1.0] * 40 + [0.0] * 10}
    useless = {"t": [0.0] * 50, "m": [1.0] * 50}
    assert E.gate_decision(champ, good, "t", ["m"], cfg)["passed"]
    d = E.gate_decision(champ, forget, "t", ["m"], cfg)
    assert not d["passed"] and "forgetting" in d["reasons"][0]
    assert not E.gate_decision(champ, useless, "t", ["m"], cfg)["passed"]


def test_engine_cycle_runs_and_logs():
    m = R.fresh(0, d=32, layers=1, heads=2, ff=64)
    cfg = E.EngineConfig(steps=4, dev_n=4, gate_n=6, gen_n=20, bs=8, boot_iters=50, replay_capacity=20)
    eng = E.CompoundingEngine(m, cfg, seed=0, skills=["add_2d_nocarry", "sub_neg"],
                              base_data={"add_2d_nocarry": S.make("add_2d_nocarry", 20, 0)})
    rec = eng.run_cycle(1, [E.corrupted_label_candidate])
    assert rec["target"] in ("add_2d_nocarry", "sub_neg") and len(rec["candidates"]) == 2
    assert rec["generation"]["verified"] == 20 and rec["candidates"][1]["verified_data"] is False
    assert rec["candidates"][1]["decision"] == "rejected"
    assert eng.train_steps_used == 8 and json.dumps(E.summarize_log(eng.log))


# ------------------------------------------------------------------ autonomous experimenter
def _toy_trial(cfg, seed):
    import random
    return {"m": cfg["mu"] + random.Random(seed).gauss(0, 0.01)}


def _slow_trial(cfg, seed):
    import time
    time.sleep(5)
    return {"m": 0.0}


def _bad_trial(cfg, seed):
    raise RuntimeError("boom")


def test_generators():
    assert len(A.grid({"a": [1, 2], "b": [3, 4, 5]})) == 6
    sp = {"lr": A.LogUniform(1e-4, 1e-2), "r": A.Choice((4, 8, 16)), "n": A.IntRange(1, 3), "u": A.Uniform(0, 1)}
    for cs in (A.random_configs(sp, 8, 0), A.sobol_configs(sp, 8, 0)):
        assert len(cs) == 8 and all(1e-4 <= c["lr"] <= 1e-2 and c["r"] in (4, 8, 16) and 1 <= c["n"] <= 3 for c in cs)
    assert A.sobol_configs(sp, 4, 1) == A.sobol_configs(sp, 4, 1)


def test_executor_isolation_timeout_error_budget():
    ex = A.BoundedExecutor(timeout_s=1.0, cpu_s=10, total_budget_s=100)
    assert ex.run(_toy_trial, {"mu": 1.0}, 0).status == "ok"
    assert ex.run(_slow_trial, {}, 0).status == "timeout"
    r = ex.run(_bad_trial, {}, 0)
    assert r.status == "error" and "boom" in r.error
    ex.spent = 1e9
    assert ex.run(_toy_trial, {"mu": 1.0}, 0).status == "skipped_budget"


def test_autoexperimenter_decisions_holm_and_reproduction():
    ex = A.BoundedExecutor(isolate=False)
    ae = A.AutoExperimenter({"toy": _toy_trial}, ex)

    def mk(name, c, t, d="greater", mfx=0.05):
        return A.Hypothesis(name, name, "m", d, mfx, {"mu": c}, {"mu": t}, "toy", [0, 1, 2, 3], [10, 11, 12])
    hs = [mk("real", 0.0, 0.5), mk("null", 0.0, 0.0), mk("wrong_way", 0.5, 0.0), mk("tiny", 0.0, 0.03)]
    res = {r.hypothesis["name"]: r for r in ae.run(hs)}
    assert res["real"].decision == "accepted" and res["real"].reproduction["status"] == "reproduced"
    assert res["null"].decision == "not_supported"
    assert res["wrong_way"].decision == "refuted"
    assert res["tiny"].decision == "not_supported_below_min_effect"
    assert res["real"].p_holm >= res["real"].welch["p"]
    rec = ae.recommend("toy", "m", [{"mu": 0.1}, {"mu": 0.9}, {"mu": 0.5}], [0, 1])
    assert rec["best"]["config"] == {"mu": 0.9} and rec["best_vs_runner_up"]["p"] < 0.05

"""HARNESS TESTS for vincent.benchmarks.realeval against an in-process fake OpenAI-compatible server.
These validate the harness (refusal, budget, resume, scoring, recording); they are not model results."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from vincent.benchmarks.realeval import __main__ as cli
from vincent.benchmarks.realeval import harness as H
from vincent.benchmarks.realeval import suites as S
from vincent.improve.resultsdb import ResultsDB

ALL = list(S.SUITES)


def _oracle(plan):
    """Answers from the plan's known golds; planning is played by the environment's reference policy;
    self-correction is deliberately wrong on the first attempt of every other item."""
    by_prompt = {}
    for items in plan.items.values():
        for it in items:
            by_prompt[it.prompt] = it

    def answer(messages):
        first_user = next(m["content"] for m in messages if m["role"] == "user")
        it = by_prompt[first_user]
        if it.kind == "agent":
            env = S.PlanningEnv(it.meta["env"])
            for m in messages:
                if m["role"] == "assistant":
                    env.step(S.parse_action(m["content"]))
            return "Thinking.\nACTION: " + env.oracle_action()
        if it.kind == "selfcorrect" and sum(m["role"] == "assistant" for m in messages) == 0 and hash(it.id) % 2 == 0:
            return "Final answer: definitely-wrong\n\\boxed{123456789}"
        return S.reference_reply(it)
    return answer


class Fake:
    def __init__(self, answer, key="sk-test", usage=True):
        self.calls, self.seeds = 0, []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.headers.get("Authorization") != f"Bearer {key}":
                    self.send_response(401)
                    self.end_headers()
                    return
                outer.calls += 1
                outer.seeds.append(body.get("seed"))
                text = answer(body["messages"])
                data = {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}
                if usage:
                    data["usage"] = {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70}
                raw = json.dumps(data).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *a):
                pass
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_port}/v1"


def _models(tmp_path, url, **extra):
    row = {"id": "fake", "base_url": url, "model": "fake-1", "api_key_env": "REALEVAL_TEST_KEY", "label": "harness-test",
           "max_tokens": 256, "price_per_mtok": {"input": 1.0, "output": 2.0}, **extra}
    p = tmp_path / "models.yaml"
    p.write_text(json.dumps({"models": [row]}))
    return p


def test_reference_replies_pass_and_known_wrong_fail():
    for suite in ("math", "logic", "longctx", "selfcorrect"):
        for it in S.build(suite, 0):
            assert S.score(it, S.reference_reply(it)).ok, it.id
            assert not S.score(it, "Final answer: zzz-wrong\n\\boxed{987654321}").ok, it.id
            assert not S.score(it, "I am not sure.").ok
    for it in S.build("planning", 0):                          # the reference policy solves every world optimally
        env = S.PlanningEnv(it.meta["env"])
        while not env.opened:
            env.step(env.oracle_action())
        assert env.steps == it.meta["optimal_steps"] <= it.meta["max_steps"]


def test_plan_is_deterministic_and_hash_bound(tmp_path):
    specs = H.load_models(_models(tmp_path, "http://127.0.0.1:9/v1"))
    a = H.build_plan(specs, ALL, n_per_suite=3, seed=7)
    b = H.build_plan(specs, ALL, n_per_suite=3, seed=7)
    c = H.build_plan(specs, ALL, n_per_suite=3, seed=8)
    assert a.describe() == b.describe() and a.plan_hash != c.plan_hash
    assert a.estimate()["worst_case_total"]["requests"] > 6 * 3      # agent + self-correction worst cases included


def test_models_file_rejects_inline_keys_and_missing_prices(tmp_path):
    p = tmp_path / "m.yaml"
    p.write_text(json.dumps({"models": [{"id": "x", "base_url": "https://h/v1", "model": "m", "api_key": "sk-1",
                                         "price_per_mtok": {"input": 1, "output": 1}}]}))
    with pytest.raises(H.ConfigError):
        H.load_models(p)
    p.write_text(json.dumps({"models": [{"id": "x", "base_url": "https://h/v1", "model": "m"}]}))
    with pytest.raises(H.ConfigError):
        H.load_models(p)
    p.write_text(json.dumps({"models": [{"id": "x", "base_url": "https://u:p@h/v1", "model": "m",
                                         "price_per_mtok": {"input": 1, "output": 1}}]}))
    with pytest.raises(H.ConfigError):
        H.load_models(p)


def test_cli_refuses_without_flag_and_sends_nothing(tmp_path, capsys, monkeypatch):
    fake = Fake(lambda m: "x")
    monkeypatch.setenv("REALEVAL_TEST_KEY", "sk-test")
    models = _models(tmp_path, fake.url)
    rc = cli.main(["--models", str(models), "--suites", "math,logic", "--n-per-suite", "2", "--out", str(tmp_path / "o"), "--no-db"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 2 and "refused" in out and out["plan"]["cost_estimate"]["worst_case_total"]["usd"] > 0
    assert fake.calls == 0 and not (tmp_path / "o").exists()
    rc = cli.main(["--models", str(models), "--suites", "math", "--out", str(tmp_path / "o"), "--allow-provider-calls", "--no-db"])
    assert rc == 2 and fake.calls == 0                                # flag without a hard budget is refused too


def test_end_to_end_all_suites_records_to_resultsdb(tmp_path, monkeypatch):
    monkeypatch.setenv("REALEVAL_TEST_KEY", "sk-test")
    specs = H.load_models(_models(tmp_path, "http://unused/v1"))
    plan = H.build_plan(specs, ALL, n_per_suite=3, seed=1)
    fake = Fake(_oracle(plan))
    models = _models(tmp_path, fake.url)
    db = tmp_path / "r.db"
    rc = cli.main(["--models", str(models), "--n-per-suite", "3", "--seed", "1", "--out", str(tmp_path / "o"), "--db", str(db),
                   "--allow-provider-calls", "--max-requests", "1000", "--max-tokens", "10000000", "--max-usd", "100"])
    report = json.loads((tmp_path / "o" / "report.json").read_text())
    assert rc == 0 and report["complete"]
    summ = report["summary"]["fake"]
    for suite in ("math", "logic", "planning", "selfcorrect", "longctx"):
        assert summ[suite]["accuracy"] == 1.0, (suite, summ[suite])
    assert summ["coding"]["correct"] + summ["coding"]["skipped"] == 3        # skipped only if no sandbox
    sc = summ["selfcorrect"]
    assert sc["fixed_after_feedback"] == 3 - sc["first_attempt_correct"]
    assert summ["planning"]["mean_steps_over_optimal"] == 1.0
    assert summ["math"]["latency_p95_s"] >= summ["math"]["latency_p50_s"] > 0
    assert summ["math"]["total_tokens"] == 70 * 3 and summ["math"]["accuracy_per_1k_tokens"] > 0
    assert report["budget"]["requests"] == fake.calls
    with ResultsDB(db) as r:
        rows = r.query(workstream="realeval")
        assert len(rows) == 6 and {x["status"] for x in rows} == {"harness_test"}
        cfg = json.loads(rows[0]["config"]) if isinstance(rows[0]["config"], str) else rows[0]["config"]
        assert cfg["plan_hash"] == report["plan"]["plan_hash"] and cfg["suite_sha256"] and cfg["prompts_sha256"]
        assert "sk-test" not in json.dumps([dict(x) for x in rows], default=str)


def test_budget_enforced_before_call_and_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("REALEVAL_TEST_KEY", "sk-test")
    specs = H.load_models(_models(tmp_path, "http://unused/v1"))
    plan = H.build_plan(specs, ["math", "logic"], n_per_suite=4, seed=3)
    fake = Fake(_oracle(plan))
    plan = H.build_plan(H.load_models(_models(tmp_path, fake.url)), ["math", "logic"], n_per_suite=4, seed=3)
    out = tmp_path / "o"
    r1 = H.run(plan, out, H.Budget(3, 10 ** 9, 100.0))
    assert not r1["complete"] and r1["units_done"] == 3 and fake.calls == 3 and "request cap" in r1["stopped"]
    # token cap: worst case of the next call exceeds what is left -> refused BEFORE sending
    r2 = H.run(plan, out, H.Budget(100, r1["budget"]["tokens"] + 10, 100.0))
    assert fake.calls == 3 and "token cap" in r2["stopped"] and r2["units_done"] == 3
    r3 = H.run(plan, out, H.Budget(100, 10 ** 9, 100.0))
    assert r3["complete"] and r3["units_done"] == 8 and r3["resumed_units"] == 3 and fake.calls == 8
    assert r3["budget"]["requests"] == 8                                   # restored spend from the journal
    assert len(set(fake.seeds)) == 8
    other = H.build_plan(plan.models, ["math"], n_per_suite=2, seed=3)
    with pytest.raises(H.ConfigError):
        H.run(other, out, H.Budget(100, 10 ** 9, 100.0))


def test_usd_cap_and_missing_usage_charged_worst_case(tmp_path, monkeypatch):
    monkeypatch.setenv("REALEVAL_TEST_KEY", "sk-test")
    specs = H.load_models(_models(tmp_path, "http://unused/v1"))
    plan0 = H.build_plan(specs, ["logic"], n_per_suite=2, seed=0)
    fake = Fake(_oracle(plan0), usage=False)
    plan = H.build_plan(H.load_models(_models(tmp_path, fake.url)), ["logic"], n_per_suite=2, seed=0)
    r = H.run(plan, tmp_path / "o", H.Budget(10, 10 ** 9, 1e-9))
    assert fake.calls == 0 and "USD cap" in r["stopped"]
    r = H.run(plan, tmp_path / "o2", H.Budget(10, 10 ** 9, 10.0))
    assert r["complete"] and r["summary"]["fake"]["logic"]["usage_reported_fraction"] == 0.0
    assert r["summary"]["fake"]["logic"]["completion_tokens"] == 2 * 256          # unknown usage -> worst case


def test_unreachable_endpoint_is_an_error_not_a_pass(tmp_path, monkeypatch):
    monkeypatch.setenv("REALEVAL_TEST_KEY", "sk-test")
    plan = H.build_plan(H.load_models(_models(tmp_path, "http://127.0.0.1:9/v1", timeout=2)), ["logic"], n_per_suite=2)
    r = H.run(plan, tmp_path / "o", H.Budget(10, 10 ** 9, 10.0))
    s = r["summary"]["fake"]["logic"]
    assert s["correct"] == 0 and s["errors"] == 2 and s["latency_p50_s"] is None

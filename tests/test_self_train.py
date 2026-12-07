import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import pytest
import orchestrator as o
import memory_store as ms
import self_train as st
from vincent.code_checks import Check

GOOD = "```python\nimport logging\n\ndef main() -> None:\n    logging.info('ok')\n\nif __name__ == '__main__':\n    main()\n```"
STUB = "```python\ndef main():\n    # TODO: implement\n    pass\n```"
PROMPTS = [
    "PASSCASE: implement an async orderbook matching engine with price-time priority and Decimal math.",
    "FIXEDCASE: build a ccxt market-making bot with inventory skew and rate-limit backoff.",
    "STUBCASE: write a Solidity reentrancy auditor CLI that parses contracts and reports findings.",
    "DEGRADEDCASE: create a FastAPI wallet-signing microservice with HSM-style key isolation.",
    "FIXEDSTUBCASE: build a websocket orderbook mirror that reconciles snapshots and diffs.",
]
SUITE = "a" * 64
WRONG = GOOD.replace("logging.info", "logging.debug")
STUBBY = "```python\ndef main() -> None:\n    # TODO: finish this\n    pass\n" + "# padding\n" * 12 + "```"


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABRICKS_HOST", "dbx.example.com")
    monkeypatch.setenv("DATABRICKS_TOKEN", "tok")
    monkeypatch.setenv("GEMINI_API_KEY", "gk")
    monkeypatch.setenv("VINCENT_MEMORY_PATH", str(tmp_path / "mem.jsonl"))
    for k in ("OPENROUTER_API_KEY", "UPSTASH_REDIS_REST_URL", "UPSTASH_REDIS_REST_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(o, "_EMBED_FAIL_UNTIL", 0.0)
    monkeypatch.setattr(o, "_COOLDOWN_UNTIL", {})


def install(monkeypatch, prompts=PROMPTS, generator_error=False, execution=False):
    calls = []
    if execution:
        monkeypatch.setattr(o, "load_contract", lambda prompt: ("main", [], SUITE) if prompt in prompts else None)
        monkeypatch.setattr(o, "check_reply", lambda reply, contract, seconds: Check(
            "passed" if reply == GOOD else "failed", "fixture", SUITE))

    def post(url, headers, payload, timeout):
        if "databricks-bge-large-en" in url:
            raise o.ModelError("HTTP 503")
        model = payload.get("model") or next(s["id"] for s in o.REGISTRY.values() if s["id"] in url)
        text = payload["messages"][-1]["content"]
        calls.append((model, text))
        if "curriculum" in text.lower():
            if generator_error:
                raise o.ModelError("HTTP 500")
            return {"choices": [{"message": {"content": "```json\n" + json.dumps(prompts) + "\n```"}}]}
        degraded_case = "DEGRADEDCASE" in text
        if "STAGE: ARCHITECT" in text:
            if degraded_case:
                raise o.ModelError("HTTP 429")           # architect skipped -> degraded run
            out = "blueprint"
        elif "STAGE: CODER" in text:
            out = STUB if "STUBCASE" in text else WRONG if execution and "FIXEDCASE" in text else GOOD
        elif execution and text.startswith("Repair the Python"):
            out = GOOD if "FIXEDCASE" in text else STUB
        elif "STAGE: AUDITOR" in text:
            if "FIXEDSTUBCASE" in text:
                out = "VERDICT: FAIL\n" + STUBBY            # auditor "fixes" it but stubs remain
            elif "FIXEDCASE" in text:
                out = "VERDICT: FAIL\n" + GOOD + "\n# rewritten\n"
            else:
                out = "VERDICT: PASS"
        else:
            out = "plain"
        return {"choices": [{"message": {"content": out}}]}

    monkeypatch.setattr(o, "_http_post", post)
    return calls


def test_parse_prompts():
    assert st._parse_prompts('```json\n["a b", "c"]\n```') == ["a b", "c"]
    long = "x" * 50
    assert st._parse_prompts(f"1. {long}\n2) {long}y") == [long, long + "y"]


def test_evaluate_filter():
    ok = {"verified": True, "frontier": True, "pipeline": [{"stage": "coder"}], "degraded": False, "verification": {"status": "passed", "stubs": [], "suite": SUITE}, "reply": GOOD}
    assert st.evaluate(ok) is None
    assert st.evaluate({**ok, "degraded": True}) == "degraded"
    fixed = {**ok, "verification": {"status": "fixed", "stubs": []}}
    assert st.evaluate(fixed) == "not_verified"
    assert st.evaluate({**ok, "verified": False}) == "not_verified"
    assert st.evaluate({**ok, "verification": {"status": "passed", "suite": SUITE, "stubs": ["bare `pass`"]}}) == "stubs"
    assert st.evaluate({**fixed, "degraded": True}) == "degraded"
    assert st.evaluate({**ok, "verification": {"status": "skipped", "stubs": []}}) == "not_verified"
    assert st.evaluate({**ok, "reply": STUB}) == "stubs"
    assert st.evaluate({**ok, "frontier": False}) == "no_pipeline"
    assert st.evaluate({**ok, "pipeline": []}) == "no_pipeline"


def test_run_saves_only_strictly_verified(monkeypatch, tmp_path):
    install(monkeypatch, execution=True)
    dataset = tmp_path / "data" / "self_train_dataset.jsonl"
    s = st.run("crypto topic", 5, dataset, log=lambda *_: None)
    assert s["generated"] == 5 and s["passed_and_learned"] == 2 and (s["passed"], s["fixed"]) == (2, 0)
    assert s["rejected"] == 3
    assert dict(s["rejections"]) == {"degraded": 3}   # stub case, architect-down case, fixed-but-stubs-remain case
    assert s["models_used"]["qwen3"] >= 4

    # A first pass and a successful retest carry the same execution provenance.
    recs = {r["instruction"]: r for r in ms.get_store().all()}
    assert set(recs) == {PROMPTS[0], PROMPTS[1]}
    assert recs[PROMPTS[0]]["output"] == GOOD and recs[PROMPTS[0]]["source"] == f"execution:{SUITE}"
    assert recs[PROMPTS[1]]["source"] == f"execution:{SUITE}" and recs[PROMPTS[1]]["output"] == GOOD
    assert not o.find_stubs(recs[PROMPTS[1]]["output"])
    # ShareGPT dataset: same two pairs with the same tags
    rows = [json.loads(l) for l in dataset.read_text().splitlines()]
    assert [r["metadata"]["source"] for r in rows] == [f"execution:{SUITE}", f"execution:{SUITE}"]
    conv = rows[0]["conversations"]
    assert [m["from"] for m in conv] == ["system", "human", "gpt"]
    assert conv[1]["value"] == PROMPTS[0] and conv[2]["value"] == GOOD and "You are Vincent" in conv[0]["value"]
    # the stub-bearing "fixed" run never reaches memory or the dataset
    assert all("TODO" not in r["output"] for r in recs.values())


def test_rerun_does_not_duplicate(monkeypatch, tmp_path):
    install(monkeypatch, execution=True)
    dataset = tmp_path / "d.jsonl"
    st.run("t", 5, dataset, log=lambda *_: None)
    st.run("t", 5, dataset, log=lambda *_: None)
    assert len(dataset.read_text().splitlines()) == 2 and ms.get_store().count() == 2


def test_generator_fallback_and_failure(monkeypatch, tmp_path):
    calls = install(monkeypatch, prompts=PROMPTS[:2])
    real = o._http_post
    def gemini_down(url, headers, payload, timeout):
        if payload.get("model") in ("gemini-3.8-flash", "gemini-3.5-flash-lite") and "curriculum" in payload["messages"][-1]["content"].lower():
            raise o.ModelError("HTTP 429")
        return real(url, headers, payload, timeout)
    monkeypatch.setattr(o, "_http_post", gemini_down)
    assert st.generate_prompts("t", 2, log=lambda *_: None) == PROMPTS[:2]     # gpt_120b fallback worked
    install(monkeypatch, generator_error=True)
    assert st.generate_prompts("t", 2, log=lambda *_: None) == []


@pytest.fixture
def cli_args(tmp_path, monkeypatch):
    path = tmp_path / "prompts.json"
    path.write_text(json.dumps(PROMPTS))
    monkeypatch.setattr(o, "load_contract", lambda prompt: ("main", [], SUITE) if prompt in PROMPTS else None)
    return ["--contract-prompts", str(path), "--allow-provider-calls"]


def test_main_summary_table_and_exit_codes(monkeypatch, tmp_path, capsys, cli_args):
    install(monkeypatch, execution=True)
    rc = st.main(cli_args + ["--count", "5", "--topic", "x", "--delay", "0", "--dataset", str(tmp_path / "d.jsonl")])
    out = capsys.readouterr().out
    assert rc == 0
    for label in ("generated", "passed_and_learned", "rejected", "models_used"):
        assert label in out
    assert "| 5" in out and "2 (passed=2, fixed=0)" in out and "3 (degraded=3)" in out
    with pytest.raises(SystemExit) as denied:
        st.main(cli_args[:-1] + ["--count", "2"])
    assert denied.value.code == 2
    monkeypatch.delenv("DATABRICKS_HOST"); monkeypatch.delenv("GEMINI_API_KEY")
    assert st.main(cli_args + ["--count", "1"]) == 2


def test_generator_third_fallback_or_r1(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "ok")
    install(monkeypatch, prompts=PROMPTS[:2])
    real = o._http_post
    def only_r1(url, headers, payload, timeout):
        if payload.get("model") in ("gemini-3.8-flash", "gemini-3.5-flash-lite") or "gpt-oss-120b" in url:
            raise o.ModelError("HTTP 400: bad")
        return real(url, headers, payload, timeout)
    monkeypatch.setattr(o, "_http_post", only_r1)
    assert st.GENERATOR_CHAIN == ["gpt_120b", "gemini_pro", "or_r1"]
    assert st.generate_prompts("t", 2, log=lambda *_: None) == PROMPTS[:2]


def test_main_rejects_bad_databricks_host(monkeypatch, tmp_path, capsys, cli_args):
    install(monkeypatch)
    for host in ("https://databricks.com", ""):
        monkeypatch.setenv("DATABRICKS_HOST", host)
        assert st.main(cli_args + ["--count", "1", "--delay", "0", "--dataset", str(tmp_path / "d.jsonl")]) == 2
        err = capsys.readouterr().err
        assert "Configuration error" in err and "https://dbc-xxxx.cloud.databricks.com" in err


def test_delay_between_problems_and_defaults(monkeypatch, tmp_path):
    install(monkeypatch)
    slept = []
    st.run("t", 4, tmp_path / "d.jsonl", log=lambda *_: None, delay=12, sleep=slept.append)
    assert slept == [12, 12, 12]                    # between problems only, not before the first or after the last
    slept.clear()
    st.run("t", 4, tmp_path / "e.jsonl", log=lambda *_: None, delay=0, sleep=slept.append)
    assert slept == []
    assert st.DEFAULT_DELAY == 12.0
    for needle in ("NumPy, Numba JIT, parallel workers, and CPU/GPU throttled", "quant trading architectures"):
        assert needle in st.DEFAULT_TOPIC


def test_cli_delay_flag_parsed(monkeypatch, tmp_path, cli_args):
    install(monkeypatch)
    got = {}
    def fake_run(topic, count, dataset, **kw):
        got.update(kw, topic=topic)
        return {"generated": 1, "passed_and_learned": 0, "rejected": 1, "rejections": st.Counter(),
                "models_used": st.Counter(), "seconds": 0, "memory_backend": "local"}
    monkeypatch.setattr(st, "run", fake_run)
    assert st.main(cli_args + ["--count", "1", "--dataset", str(tmp_path / "d.jsonl")]) == 0
    assert got["delay"] == 12.0 and got["topic"] == st.DEFAULT_TOPIC
    st.main(cli_args + ["--count", "1", "--delay", "3", "--dataset", str(tmp_path / "d.jsonl")])
    assert got["delay"] == 3.0


def test_solver_gets_offline_time_budget_and_3072_tokens(monkeypatch, tmp_path):
    install(monkeypatch)
    got = {}
    class Spy:
        def chat(self, prompt, **kw):
            got.update(kw)
            return o.chat(prompt, **kw)
    st.run("t", 1, tmp_path / "d.jsonl", engine=Spy(), log=lambda *_: None)
    assert got["time_budget_s"] == 150.0 and got["max_tokens"] == 3072 and got["frontier_mode"] is True and got["fast_audit"] is False


def test_generator_prefers_gpt_120b_and_skips_cooled_gemini(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "ok")
    calls = install(monkeypatch, prompts=PROMPTS[:2])
    assert st.generate_prompts("t", 2, log=lambda *_: None) == PROMPTS[:2]
    assert [m for m, _ in calls][0] == "databricks-gpt-oss-120b"                    # primary now

    real = o._http_post
    hits = []
    def quota(url, headers, payload, timeout):
        if url.startswith("https://generativelanguage"):
            hits.append(1)
            raise o.QuotaExceeded("HTTP 429: RESOURCE_EXHAUSTED per day", daily=True)
        if "gpt-oss-120b" in url:
            raise o.ModelError("HTTP 500")
        return real(url, headers, payload, timeout)
    monkeypatch.setattr(o, "_http_post", quota)
    assert st.generate_prompts("t", 2, log=lambda *_: None) == PROMPTS[:2]          # or_r1 took over after gemini's daily 429
    assert len(hits) == 1 and o.provider_cooling("gemini")
    st.generate_prompts("t", 2, log=lambda *_: None)
    assert len(hits) == 1                                                            # cooled provider skipped instantly


def test_problems_are_solved_in_parallel_with_two_workers(monkeypatch, tmp_path):
    import threading, time as _t
    install(monkeypatch, execution=True)
    lock, state = threading.Lock(), {"now": 0, "max": 0}
    class Spy:
        def chat(self, prompt, **kw):
            with lock:
                state["now"] += 1
                state["max"] = max(state["max"], state["now"])
            _t.sleep(0.15)
            try:
                return o.chat(prompt, **kw)
            finally:
                with lock:
                    state["now"] -= 1
    s = st.run("t", 5, tmp_path / "d.jsonl", engine=Spy(), log=lambda *_: None)
    assert state["max"] == 2 and st.DEFAULT_WORKERS == 2 and s["workers"] == 2
    assert s["generated"] == 5 and s["passed_and_learned"] == 2 and s["rejected"] == 3
    # learning order stays deterministic (prompt order) even though solving is concurrent
    rows = [json.loads(l) for l in (tmp_path / "d.jsonl").read_text().splitlines()]
    assert [r["metadata"]["source"] for r in rows] == [f"execution:{SUITE}", f"execution:{SUITE}"]
    state.update(now=0, max=0)
    st.run("t", 3, tmp_path / "e.jsonl", engine=Spy(), log=lambda *_: None, workers=1)
    assert state["max"] == 1


def test_solving_starts_before_generation_finishes(monkeypatch, tmp_path):
    order = []
    def fake_iter(topic, count, log=print):
        for p in PROMPTS[:2]:
            order.append("gen")
            yield p
    class Spy:
        def chat(self, prompt, **kw):
            order.append("solve")
            return o.chat(prompt, **kw)
    install(monkeypatch)
    monkeypatch.setattr(st, "iter_prompts", fake_iter)
    st.run("t", 2, tmp_path / "d.jsonl", engine=Spy(), log=lambda *_: None, workers=1)
    assert order.count("gen") == 2 and order.count("solve") == 2


def test_fast_audit_flag_plumbing(monkeypatch, tmp_path, cli_args):
    install(monkeypatch)
    got = []
    class Spy:
        def chat(self, prompt, **kw):
            got.append(kw["fast_audit"])
            return o.chat(prompt, **kw)
    st.run("t", 2, tmp_path / "d.jsonl", engine=Spy(), log=lambda *_: None, fast_audit=True)
    assert got == [True, True]
    seen = {}
    monkeypatch.setattr(st, "run", lambda topic, count, dataset, **kw: seen.update(kw) or {
        "generated": 0, "passed_and_learned": 0, "rejected": 0, "rejections": st.Counter(),
        "models_used": st.Counter(), "seconds": 0, "memory_backend": "local", "workers": 2})
    st.main(cli_args + ["--count", "1", "--fast-audit", "--delay", "0", "--dataset", str(tmp_path / "x.jsonl")])
    assert seen["fast_audit"] is True and seen["workers"] == 2
    st.main(cli_args + ["--count", "1", "--delay", "0", "--workers", "1", "--dataset", str(tmp_path / "x.jsonl")])
    assert seen["fast_audit"] is False and seen["workers"] == 1

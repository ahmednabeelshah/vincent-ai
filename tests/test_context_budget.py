import json

import pytest

import orchestrator
from vincent import context_budget as cb
from vincent.repo_context import repository_context


def test_excerpt_keeps_late_matching_identifier():
    text = "irrelevant prelude " * 200 + "Critical detail: cache_deadline must be exclusive."
    output = cb.excerpt(text, "cache deadline", 200)
    assert len(output) <= 200
    assert "cache_deadline must be exclusive" in output
    assert cb.EXCERPT_MARKER in output
    assert cb.excerpt("short", "", 10) == "short"


def test_history_reserves_room_for_relevant_old_evidence():
    old = {"role": "user", "content": "API constraint: radix_limit must equal 47."}
    filler = {"role": "assistant", "content": "unrelated material " * 250}
    latest = {"role": "user", "content": "Implement the change now."}
    result = cb.select_history([old] + [filler] * 10 + [latest], "radix limit", 5, 600)
    assert result[0] == old
    assert result[-1] == latest
    assert len(result) <= 5
    assert sum(len(item["content"]) for item in result) <= 600


def test_history_scans_extended_window_only_with_operator_budget(monkeypatch):
    old = {"role": "user", "content": "Unique invariant: nonce_counter starts at 93."}
    filler = {"role": "assistant", "content": "unrelated"}
    history = [old] + [filler] * 300
    monkeypatch.setenv("VINCENT_HISTORY_CHARS", "64000")
    assert old not in orchestrator._sanitize_history(history, limit=5, query="nonce counter")
    monkeypatch.setenv("VINCENT_HISTORY_CHARS", "128000")
    assert old in orchestrator._sanitize_history(history, limit=5, query="nonce counter")
    monkeypatch.setenv("VINCENT_HISTORY_CHARS", "999999999")
    assert cb.history_budget() == cb.MAX_HISTORY_CHARS
    monkeypatch.setenv("VINCENT_HISTORY_CHARS", "invalid")
    assert cb.history_budget() == cb.DEFAULT_HISTORY_CHARS


def test_configured_window_is_explicit_and_bounded(monkeypatch):
    monkeypatch.delenv("VINCENT_CONTEXT_WINDOWS", raising=False)
    assert cb.configured_window("qwen3") is None
    monkeypatch.setenv("VINCENT_CONTEXT_WINDOWS", json.dumps({
        "qwen3": 131072, "bad": True, "small": 100, "huge": 2000000,
    }))
    assert cb.configured_window("qwen3") == 131072
    assert cb.configured_window("bad") is None
    assert cb.configured_window("small") is None
    assert cb.configured_window("huge") is None
    monkeypatch.setenv("VINCENT_CONTEXT_WINDOWS", "not json")
    assert cb.configured_window("qwen3") is None


def test_provider_budget_preserves_protected_content_and_utf8_bytes():
    system = {"role": "system", "content": "Use exact code."}
    old = {"role": "assistant", "content": "x" * 5000}
    relevant = {"role": "user", "content": "The target is cache_deadline."}
    current = {"role": "user", "content": "Change cache deadline."}
    messages = [system, relevant, old, current]
    result = cb.fit_messages(messages, 4096, 512)
    assert result == [system, relevant, current]
    assert cb.prompt_cost(result) + 512 + 256 <= 4096
    assert cb.prompt_cost([{"role": "user", "content": "漢" * 50}]) > 150
    with pytest.raises(ValueError, match="Active request"):
        cb.fit_messages([system, {"role": "user", "content": "x" * 5000}], 4096, 512)


def test_model_transport_strict_budget_and_no_sibling_retry(monkeypatch):
    monkeypatch.setattr(orchestrator, "is_available", lambda key: True)
    monkeypatch.setattr(orchestrator, "provider_cooling", lambda key: False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-placeholder")
    monkeypatch.setenv("VINCENT_CONTEXT_WINDOWS", '{"gemini_pro":4096}')
    calls = []

    def post(url, headers, payload, timeout):
        calls.append(dict(payload))
        return {"choices": [{"message": {"content": "ok"}}]}

    monkeypatch.setattr(orchestrator, "_http_post", post)
    messages = [
        {"role": "system", "content": "Instruction"},
        {"role": "assistant", "content": "x" * 5000},
        {"role": "user", "content": "Fix it"},
    ]
    assert orchestrator.call_model("gemini_pro", messages, max_tokens=50,
                                   strict_max_tokens=True) == "ok"
    assert calls[0]["max_tokens"] == 50
    assert calls[0]["messages"] == [messages[0], messages[-1]]
    with pytest.raises(orchestrator.ModelError, match="Active request"):
        orchestrator.call_model("gemini_pro", [messages[1]], max_tokens=50,
                                strict_max_tokens=True)
    assert len(calls) == 1

    def fail(url, headers, payload, timeout):
        calls.append(dict(payload))
        raise orchestrator.ModelError("HTTP 503")

    monkeypatch.setattr(orchestrator, "_http_post", fail)
    with pytest.raises(orchestrator.ModelError, match="HTTP 503"):
        orchestrator.call_model("gemini_pro", [messages[-1]], max_tokens=50,
                                strict_max_tokens=True)
    assert len(calls) == 2


def test_repository_reference_budget_exclusions_and_revision(tmp_path, monkeypatch):
    commit = "a" * 40
    chunks = [
        {"path": "selected.py", "line": 1, "text": "def refresh_cache(): return 1"},
        {"path": "helper.py", "line": 1, "text": "def cache_deadline(): return 2"},
        {"path": "helper.py", "line": 36, "text": "def cache_deadline2(): return 3"},
        {"path": "helper.py", "line": 71, "text": "def cache_deadline3(): return 4"},
        {"path": "other.py", "line": 1, "text": "cache deadline documentation"},
    ]
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"commit": commit, "chunks": chunks}))
    monkeypatch.setenv("VINCENT_REPO_CONTEXT", str(index))
    ref = repository_context("cache deadline", exclude_paths=["selected.py"],
                             expected_commit=commit, max_chars=1000)
    assert len(ref) <= 1000
    payload = json.loads(ref.split("\n", 1)[1])
    assert payload["commit"] == commit
    paths = [chunk["path"] for chunk in payload["excerpts"]]
    assert "selected.py" not in paths
    assert "helper.py" in paths and "other.py" in paths
    assert paths.count("helper.py") <= 2
    assert repository_context("cache deadline", expected_commit="b" * 40) == ""


def test_term_counter_matches_slice_tokenisation():
    import random
    rng = random.Random(7)
    pieces = ["parser_fn", "parserFn", "fooBar", "foo", "bar", "radix", "limit", "radix_limit", "x.y", "c++", "c#",
              "fn1", "FN", "a-b", "a/b", "naïve", "日本", "K", "İx", "  ", "\n", ".", "_", "AbC", "aB9", "9Z"]
    for _ in range(600):
        text = "".join(rng.choice(pieces) + rng.choice(["", " ", "_", ".", "-", "", "Q"])
                       for _ in range(rng.randint(0, 25)))
        if rng.random() < 0.5:
            text = text.replace("K", "K").replace("İ", "I")      # exercise the fast path
        query = " ".join(rng.choice(pieces) for _ in range(rng.randint(1, 4)))
        terms = cb.search_terms(query)
        counter = cb.TermCounter(text, terms)
        for _ in range(10):
            a = rng.randint(0, len(text))
            b = rng.randint(a, len(text))
            assert counter.count(a, b) == len(terms & cb.search_terms(text[a:b])), (text, query, a, b)
        assert counter.count() == len(terms & cb.search_terms(text))


def test_select_history_identical_to_reference_path():
    import random
    rng = random.Random(3)
    words = ["alpha", "beta", "parser_fn", "parserFn", "radix_limit", "deploy", "fn", "naïve", "x" * 30, "Kel"]
    turns = [{"role": "user" if i % 2 else "assistant",
              "content": " ".join(rng.choice(words) for _ in range(rng.randint(1, 900)))} for i in range(30)]
    for budget in (50, 700, 5000, 40000):
        fast = cb.select_history(turns, "parser fn radix_limit deploy", 8, budget)
        cb.TermCounter.force_reference = True
        try:
            ref = cb.select_history(turns, "parser fn radix_limit deploy", 8, budget)
        finally:
            cb.TermCounter.force_reference = False
        assert fast == ref

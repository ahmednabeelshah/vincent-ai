import unittest
from urllib.error import HTTPError
from scripts import vincent_qwen_adviser as q

def catalog(*models):
    return {"data": [{"id": m, "pricing": {"prompt": "0", "completion": "0", "request": "0"}} for m in models]}

def reply(model, cost=0, content="rank"):
    return {"model": model, "usage": {"cost": cost}, "choices": [{"message": {"content": content}}]}

class TestQwen(unittest.TestCase):
    def test_price_guard(self):
        data = catalog(q.PRIMARY)
        self.assertTrue(q.admitted(data, q.PRIMARY))
        data["data"][0]["pricing"]["request"] = "0.01"
        self.assertFalse(q.admitted(data, q.PRIMARY))
        self.assertFalse(q.admitted(catalog(q.PRIMARY.removesuffix(":free")), q.PRIMARY))
    def test_exact_model_and_zero_ceiling(self):
        def mock(path, key, payload, timeout):
            if path == "/models":
                self.assertEqual(key, "")
                return catalog(q.PRIMARY, q.FALLBACK)
            self.assertEqual(payload["model"], q.PRIMARY)
            self.assertEqual(payload["provider"]["max_price"], {"prompt": 0, "completion": 0})
            self.assertFalse(payload["provider"]["allow_fallbacks"])
            self.assertNotIn("private_marker", str(payload))
            return reply(q.PRIMARY)
        self.assertEqual(q.advise({"rank": {"n": 2, "mechanism_dev_sum": .2, "test": "private_marker"}}, key="secret", transport=mock)["mutation"], "rank")
    def test_free_fallback(self):
        calls = []
        def mock(path, key, payload, timeout):
            if path == "/models": return catalog(*q.MODELS)
            calls.append(payload["model"])
            if payload["model"] == q.PRIMARY:
                raise HTTPError("", 503, "", {}, None)
            return reply(q.FALLBACK)
        self.assertEqual(q.advise({}, key="secret", transport=mock)["model"], q.FALLBACK)
        self.assertEqual(calls, [q.PRIMARY, q.FALLBACK])
    def test_rate_limit_stops(self):
        calls = []
        def mock(path, key, payload, timeout):
            if path == "/models": return catalog(*q.MODELS)
            calls.append(payload["model"])
            raise HTTPError("", 429, "", {}, None)
        self.assertEqual(q.advise({}, key="secret", transport=mock)["status"], "PROVIDER_REFUSED")
        self.assertEqual(calls, [q.PRIMARY])
    def test_no_paid_or_unlisted_request(self):
        def mock(path, key, payload, timeout):
            self.assertEqual(path, "/models")
            return catalog(q.PRIMARY.removesuffix(":free"))
        self.assertEqual(q.advise({}, key="secret", transport=mock, primary_only=True)["status"], "NO_VERIFIED_FREE_MODEL")
    def test_router_when_named_models_absent(self):
        calls = []
        def mock(path, key, payload, timeout):
            if path == "/models": return catalog(q.PRIMARY.removesuffix(":free"))
            calls.append(payload["model"])
            self.assertEqual(payload["provider"]["max_price"], {"prompt": 0, "completion": 0})
            self.assertEqual(payload["plugins"], [])
            return reply("example/free-model:free")
        result = q.advise({}, key="secret", transport=mock)
        self.assertEqual(calls, [q.ROUTER])
        self.assertEqual(result["model"], q.ROUTER)
        self.assertEqual(result["served_model"], "example/free-model:free")
        self.assertEqual(result["cost_usd"], 0)
    def test_router_reject_nonzero_or_unknown_usage(self):
        for amount in (0.01, None):
            def mock(path, key, payload, timeout):
                return catalog() if path == "/models" else reply("example/model", amount)
            self.assertEqual(q.advise({}, key="secret", transport=mock)["status"], "COST_UNVERIFIED")
    def test_router_reject_contradictory_catalog(self):
        data = catalog(q.ROUTER)
        data["data"][0]["pricing"]["request"] = "0.01"
        def mock(path, key, payload, timeout):
            self.assertEqual(path, "/models")
            return data
        self.assertEqual(q.advise({}, key="secret", transport=mock)["status"], "NO_VERIFIED_FREE_MODEL")
    def test_router_reject_bad_model_id(self):
        def mock(path, key, payload, timeout):
            return catalog() if path == "/models" else reply("bad response\n")
        self.assertEqual(q.advise({}, key="secret", transport=mock)["status"], "MODEL_MISMATCH")
    def test_untrusted_output(self):
        for cost, content, status in [(1, "rank", "COST_UNVERIFIED"), (0, "run shell", "INVALID_ADVICE")]:
            def mock(path, key, payload, timeout):
                return catalog(q.PRIMARY) if path == "/models" else reply(q.PRIMARY, cost, content)
            self.assertEqual(q.advise({}, key="secret", transport=mock)["status"], status)
    def test_deterministic_exploration_and_selection(self):
        receipt = {"status": "OK", "model": q.PRIMARY, "cost_usd": 0, "mutation": "rank"}
        stats = {op: {"n": 2} for op in q.OPS}
        self.assertEqual(q.reviewed_choice({}, "continue", receipt), "continue")
        self.assertEqual(q.reviewed_choice(stats, "continue", receipt), "rank")
        self.assertEqual(q.reviewed_choice(stats, "continue", {**receipt, "cost_usd": 1}), "continue")
    def test_missing_secret(self):
        self.assertEqual(q.advise({}, key="")["status"], "NO_SECRET")

if __name__ == "__main__":
    unittest.main()

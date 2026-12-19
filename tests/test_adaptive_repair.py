import json
import unittest

from vincent.agents.adaptive_repair import Config, Verdict, digest, repair
from experiments.agentic_repair_fixture import PATH, source, verifier, benchmark


class Backend:
    def __init__(self, answers):
        self.answers = iter(answers)
        self.calls = 0
    def generate(self, messages, max_tokens, temperature):
        self.calls += 1
        x = next(self.answers)
        return {"text": x, "prompt_tokens": 5, "completion_tokens": 10}


def response(op, path=PATH, sha=None):
    return json.dumps({"path": path, "expected_sha256": sha or digest(source("-")),
                       "replacement": source(op)})


class RepairTests(unittest.TestCase):
    def run_repair(self, answers, check=None, **kw):
        original = {PATH: source("-")}
        result = repair(Backend(answers), original, PATH, "fix", check or verifier("+", "public"),
                        allowed_paths=frozenset([PATH]), **kw)
        self.assertEqual(original[PATH], source("-"))
        return result

    def test_candidate(self):
        r = self.run_repair([response("+")])
        self.assertEqual(r.status, "verified_candidate")
        self.assertEqual(r.candidate, source("+"))

    def test_bad_json_then_repair(self):
        r = self.run_repair(["bad", response("+")])
        self.assertEqual([x.status for x in r.attempts], ["invalid_proposal", "verified_candidate"])

    def test_regression_rejected(self):
        r = self.run_repair([response("*"), response("+")])
        self.assertEqual([x.status for x in r.attempts], ["regression", "verified_candidate"])

    def test_duplicate(self):
        r = self.run_repair([response("-"), response("-"), response("-")])
        self.assertEqual(r.status, "exhausted")
        self.assertTrue(all(x.status == "duplicate" for x in r.attempts))
        self.assertIsNone(r.candidate)

    def test_path_and_stale_hash(self):
        r = self.run_repair([response("+", "../x.py"), response("+", sha="bad"), response("+")])
        self.assertEqual([x.status for x in r.attempts], ["invalid_proposal", "invalid_proposal", "verified_candidate"])

    def test_protected_paths(self):
        for p in ("../x.py", "vincent/training/a.py", "vincent/security/a.py", "vincent/agents/adaptive_repair.py"):
            with self.assertRaises(ValueError):
                repair(Backend([]), {p:"x"}, p, "fix", verifier("+",""),
                       allowed_paths=frozenset([p]))

    def test_preexisting_regression(self):
        r = self.run_repair([], lambda view: Verdict(0,2,1,2))
        self.assertEqual(r.status, "baseline_regression_failed")

    def test_already_passes(self):
        r = self.run_repair([], verifier("-", ""))
        self.assertEqual(r.status, "already_passing")

    def test_budget(self):
        r = self.run_repair([], config=Config(max_prompt_chars=5))
        self.assertEqual(r.status, "context_budget")

    def test_completion_budget(self):
        r = self.run_repair([response("-"), response("+")],
                            config=Config(max_total_completion_tokens=10))
        self.assertEqual(len(r.attempts),1)
        self.assertEqual(r.status,"exhausted")

    def test_incomparable_verdict(self):
        def check(view):
            return Verdict(0,2,2,2) if view[PATH] == source("-") else Verdict(1,1,1,1)
        self.assertEqual(self.run_repair([response("+")],check).status,"verifier_error")

    def test_readonly(self):
        def check(view):
            view[PATH] = "overwrite"
            return Verdict(0,2,2,2)
        self.assertEqual(self.run_repair([], check).status,"baseline_verifier_error")

    def test_benchmark(self):
        r = benchmark()
        self.assertFalse(r["actual_model"])
        self.assertEqual(r["results"]["adaptive_feedback"]["cases"],150)
        self.assertGreater(r["results"]["adaptive_feedback"]["accepted"],
                           r["results"]["one_shot"]["accepted"])
        self.assertGreaterEqual(r["results"]["adaptive_feedback"]["accepted"],
                                r["results"]["matched_open_loop"]["accepted"])


if __name__ == "__main__":
    unittest.main()

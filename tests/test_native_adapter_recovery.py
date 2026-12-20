"""Pure source-level orchestration tests; no native model, torch or network."""
import ast
import pathlib
import tempfile
import unittest

PATH = pathlib.Path(__file__).resolve().parents[1] / "notebooks/research/cpu_native_adapter_cycle.py"
SOURCE = PATH.read_text()
TREE = ast.parse(SOURCE)
NS = {"Path": pathlib.Path}
for name in ("find_root", "resume_campaign"):
    node = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(PATH), "exec"), NS)

class RecoveryTests(unittest.TestCase):
    def test_root_without_git_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            file = root / "experiments/vincent_unified/native_autonomous_worker.py"
            file.parent.mkdir(parents=True)
            file.touch()
            start = root / "notebooks/research"
            start.mkdir(parents=True)
            self.assertEqual(NS["find_root"](start), root)

    def test_resume_uses_remaining_budget(self):
        calls = []
        def worker(root, tickets):
            calls.append(tickets)
            return {"status": "RUNNING" if len(calls) == 1 else "COMPLETE"}
        NS["resume_campaign"](worker, "campaign", {"max_ticks": 10}, lambda: {"ticks": 1})
        self.assertEqual(calls, [1, 9])

    def test_resume_existing_journal(self):
        calls = []
        def worker(root, tickets):
            calls.append(tickets)
            return {"status": "RUNNING" if len(calls) == 1 else "COMPLETE"}
        NS["resume_campaign"](worker, "campaign", {"max_ticks": 10}, lambda: {"ticks": 8})
        self.assertEqual(calls, [1, 2])

    def test_completed_campaign_no_repeat(self):
        calls = []
        def worker(root, tickets):
            calls.append(tickets)
            return {"status": "COMPLETE"}
        first, second = NS["resume_campaign"](worker, "campaign", {"max_ticks": 10}, lambda: self.fail("read"))
        self.assertEqual(calls, [1])
        self.assertEqual(first, second)

    def test_exhausted_budget_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "NO_REMAINING"):
            NS["resume_campaign"](lambda *_: {"status": "RUNNING"}, "campaign",
                                  {"max_ticks": 10}, lambda: {"ticks": 10})

    def test_hold_never_retries(self):
        calls = []
        def worker(root, tickets):
            calls.append(tickets)
            return {"status": "HOLD"}
        with self.assertRaisesRegex(ValueError, "FIRST_WORKER_HOLD"):
            NS["resume_campaign"](worker, "campaign", {"max_ticks": 10}, lambda: self.fail("read"))
        self.assertEqual(calls, [1])

    def test_notebook_compiles(self):
        compile(SOURCE, str(PATH), "exec")

if __name__ == "__main__":
    unittest.main()

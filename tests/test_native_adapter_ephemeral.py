import ast
import unittest
from pathlib import Path
SOURCE=Path(__file__).resolve().parents[1]/"notebooks/research/cpu_native_adapter_ephemeral.py"
TREE=ast.parse(SOURCE.read_text())
NODE=next(n for n in TREE.body if isinstance(n,ast.FunctionDef) and n.name=="resume_campaign")
NS={}
exec(compile(ast.Module(body=[NODE],type_ignores=[]),str(SOURCE),"exec"),NS)
class EphemeralTests(unittest.TestCase):
    def test_batch_remaining(self):
        calls=[]
        def worker(root,n):
            calls.append(n)
            return {"status":"COMPLETE" if sum(calls)==34 else "RUNNING"}
        NS["resume_campaign"](worker,"root",{"max_ticks":34},lambda:{"ticks":sum(calls)})
        self.assertEqual(calls,[1,20,13])
    def test_nonadvancing_journal_stops(self):
        calls=[]
        def worker(root,n):
            calls.append(n)
            return {"status":"RUNNING"}
        with self.assertRaisesRegex(ValueError,"NO_REMAINING"):
            NS["resume_campaign"](worker,"root",{"max_ticks":34},lambda:{"ticks":1})
        self.assertEqual(calls,[1,20])
    def test_compile(self):
        compile(SOURCE.read_text(),str(SOURCE),"exec")

import ast
import unittest
from pathlib import Path

class ActualContract(unittest.TestCase):
    def test_scope_and_order(self):
        root=Path(__file__).parent
        tree=ast.parse((root/"runtime.py").read_text())
        run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="run")
        self.assertEqual([a.arg for a in run.args.kwonlyargs],["representation"])
        self.assertIsNone(run.args.kw_defaults[0])
        text=(root/"runtime.py").read_text()
        self.assertLess(text.index("report[\"rate_decision\"]"),text.index("report[\"stage\"]=\"ACTUAL_CACHE_PARITY\""))
        self.assertIn("require(reference_proof==proof",text)
        self.assertIn("require(p1==p2 and o1==o2",text)
        self.assertIn("private();require(source_exact(root)",text)
        self.assertIn("inventory(VOLUME)==before",text)
    def test_selection(self):
        text=(Path(__file__).parent/"selection.py").read_text()
        ast.parse(text)
        self.assertIn("candidates[1:3]",text)
        self.assertIn("quarantine(sigs,answers,deny)",text)
        self.assertIn("verify(s)",text)
        self.assertIn("len({x.key for x,y,t in fit+cal})==8",text)

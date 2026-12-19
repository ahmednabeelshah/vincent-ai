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

    def test_entry_and_accuracy_order(self):
        root=Path(__file__).resolve().parents[2]
        entry=root/"notebooks/research/cpu_r7_actual_rate_calibration.py"
        tree=ast.parse(entry.read_text())
        pins=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=="SOURCE_PINS" for x in n.targets))
        import hashlib
        for name,expected in pins.items():
            data=(root/name).read_bytes()
            self.assertEqual(hashlib.sha1(b"blob "+str(len(data)).encode()+bytes((0,))+data,usedforsecurity=False).hexdigest(),expected)
        self.assertIn('representation="answer_only"',entry.read_text())
        text=(Path(__file__).parent/"runtime.py").read_text()
        self.assertLess(text.index('report["rate_decision"]'),text.index('report["generated_calibration_selected"]'))
        self.assertIn('size<=300*MIB',text)
        self.assertIn('available_memory()>=size+3072*MIB',text)
        self.assertIn('tensors(m.state_dict().items())==best_digest',text)

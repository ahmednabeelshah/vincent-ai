import unittest, json
from study import run, inputs, HERE
from audit_r3 import source_audit
from ledger import fit, bank, parse
from ledger_data import SIGN, EFFECT, EVENTS, STATES, lessons, allowed

class Study(unittest.TestCase):
    def test_exact_scores(self):
        actual=run()
        frozen=json.loads((HERE/"results/study.json").read_text())
        # Retain all score checks, ignore machine-dependent BLAS weight hashes.
        for obj in (actual,frozen):
            for row in obj["seeds"]:
                row.pop("weights"); row.pop("frozen")
        self.assertEqual(json.loads(json.dumps(actual)),frozen)
    def test_exclusions(self):
        self.assertEqual(source_audit(inputs()[2]),json.loads((HERE/"results/audit.json").read_text()))
    def test_holdout(self):
        rows=lessons()
        for i,w in enumerate(EVENTS):
            for j,q in enumerate(STATES):
                self.assertEqual(any(w in s.split() and q in s.split() for s,*_ in rows),allowed(i,j))
        with self.assertRaises(ValueError): parse("Start 1\namount 2 or 3\nend")
    def test_pairing(self):
        for prompts,y in inputs()[1].values():
            for a,b in zip(prompts[::2],prompts[1::2]):
                self.assertEqual(sum(x!=z for x,z in zip(a.split(),b.split())),1)
                self.assertEqual(len(a.split()),len(b.split()))

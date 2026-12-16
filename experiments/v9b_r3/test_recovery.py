import unittest
from audit_r3 import source_audit
from gates import decide, EXPECTED, INV
from attribution import PAIRS, P, B
from evaluation import fixed, blind_scores

class Recovery(unittest.TestCase):
    def test_recover(self):
        report=source_audit()
        self.assertEqual(sum(x[0] for x in report["historical_receipt_only"].values()),12)
        self.assertEqual(report["interface"]["controlled"]["wins"],32)
        self.assertEqual(report["interface"]["controlled"]["regressions"],0)
        self.assertEqual([len(P),len(B),len(PAIRS),len(report["datasets"])],[27,56,1891,29])
        self.assertEqual(sum(not x["block_id"] for x in INV["blocks"]),9)
    def test_lock(self):
        self.assertTrue(decide(None).startswith("HOLD"))
        self.assertTrue(decide(EXPECTED.copy()).startswith("HOLD"))
        with self.assertRaises(ValueError):
            decide(dict(EXPECTED,run_id=532974384678282))
    def test_retention(self):
        baseline=[j<8 or 20<=j<24 for j in range(176)]
        mask=[j<20 for j in range(176)]
        candidate=[True]*176
        self.assertTrue(fixed(baseline,candidate,mask,INV["blocked_panel"])["passes"])
        candidate[22]=False
        self.assertFalse(fixed(baseline,candidate,mask,INV["blocked_panel"])["passes"])
        with self.assertRaises(ValueError):
            blind_scores({}, {}, [], [], [], {}, peer_kd=False)

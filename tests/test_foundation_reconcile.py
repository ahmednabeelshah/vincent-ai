import copy
import unittest
import json
from experiments.foundation_reconcile import RECEIPT,reconcile_proposal,ABS_BOUND

class CrossRunnerRecoveryTests(unittest.TestCase):
    def setUp(self):
        doc=json.loads(RECEIPT.read_text())
        self.record=next(e["neural_proposer"] for e in doc["receipt"]["memory"]["experiments"].values() if e["neural_proposer"] is not None)
    def test_pinned_neural_decision(self):
        result=reconcile_proposal(self.record)
        self.assertTrue(result["parameter_digest_exact"])
        self.assertTrue(result["decision_parity"])
        self.assertLessEqual(result["max_abs_scalar_reference_drift"],ABS_BOUND)
    def test_weight_corruption_fails_closed(self):
        bad=copy.deepcopy(self.record)
        bad["state"]["net.0.bias"][0]+=1
        with self.assertRaisesRegex(ValueError,"parameter digest"):
            reconcile_proposal(bad)
    def test_score_drift_fails_closed(self):
        bad=copy.deepcopy(self.record)
        bad["scores"][0]+=.01
        with self.assertRaisesRegex(ValueError,"score drift"):
            reconcile_proposal(bad)
    def test_wrong_selected_config_fails_closed(self):
        bad=copy.deepcopy(self.record)
        bad["selected"]=bad["fixed"]
        with self.assertRaisesRegex(ValueError,"config mismatch"):
            reconcile_proposal(bad)

import tempfile
import unittest
from pathlib import Path
from progress_receipt import atomic_json, bounded_deadline_args, timeout_receipt

class ProgressContracts(unittest.TestCase):
    def test_deadline_gap(self):
        self.assertEqual(bounded_deadline_args(["--deadline-minutes","25"],1500,"full"),["--deadline-minutes","24.0"])
        self.assertEqual(bounded_deadline_args(["--deadline-minutes","10"],1500,"full"),["--deadline-minutes","10.0"])
        self.assertEqual(bounded_deadline_args([],1500,"layer"),[])
    def test_fallback_identity(self):
        with tempfile.TemporaryDirectory() as d:
            p=str(Path(d)/"receipt.progress.json")
            self.assertIsNone(timeout_receipt(p,"10","abc")["last_observed"])
            obj={"status":"IN_PROGRESS","scope":"last_completed_boundary","github_run_id":"10","github_sha":"abc","next_layer":10,"transport":{"response_body_bytes":42}}
            atomic_json(p,obj)
            r=timeout_receipt(p,"10","abc")
            self.assertFalse(r["complete"])
            self.assertEqual(r["last_observed"],obj)
            self.assertIsNone(timeout_receipt(p,"11","abc")["last_observed"])
            self.assertIsNone(timeout_receipt(p,"10","def")["last_observed"])
            atomic_json(p,{**obj,"next_layer":11})
            self.assertEqual(timeout_receipt(p,"10","abc")["last_observed"]["next_layer"],11)
            self.assertFalse(Path(p+".tmp").exists())

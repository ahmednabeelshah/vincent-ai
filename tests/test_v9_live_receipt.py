"""Audit a recorded provider result offline without re-running training."""
import json
import math
import re
import unittest
from pathlib import Path


class LiveAudit(unittest.TestCase):
    def test_live(self):
        root = Path(__file__).resolve().parents[1]/"vincent/neural_fusion"
        path = root/"V9_RETENTION_LIVE_RECEIPT.json"
        if not path.exists():
            self.skipTest("No terminal V9 evidence")
        receipt = json.loads(path.read_text())
        parent = json.loads((root/"V8_PROGRESSIVE_LIVE_RECEIPT.json").read_text())["provider"]
        result = receipt["provider"]
        self.assertTrue(result["v9_retention_verified"])
        self.assertEqual((result["state"],result["result"],result["task_result"],result["journal_status"]),
                         ("TERMINATED","SUCCESS","SUCCESS","TERMINAL"))
        q = result["report"]
        self.assertEqual(q["source_v8_run"],parent["run_id"])
        self.assertEqual(q["parent_manifest_sha256"],parent["report"]["checkpoint_manifest_sha256"])
        self.assertTrue(q["reload_exact"] and q["parent_parity"])
        self.assertEqual(q["checkpoint"]["status"],"PRIVATE_CHECKPOINT_READBACK_VERIFIED")
        self.assertEqual(q["checkpoint"]["manifest_sha256"],q["checkpoint_manifest_sha256"])
        for key in ("checkpoint_manifest_sha256","report_sha256"):
            self.assertTrue(re.fullmatch("[a-f0-9]{64}",q[key]))
        self.assertFalse(any(q[k] for k in ("promotion_allowed","production_ready","quality_acceptance","full_fusion")))
        self.assertTrue(q["general_phase_locked"])
        self.assertEqual((q["post_training_peers"],q["post_training_blocks"],q["new_blocks"]),(27,56,9))
        self.assertEqual((q["retained_datasets"],q["external_datasets_admitted"]),(29,0))
        self.assertTrue(q["new_decoded_elements"]>0 and q["new_payload_bytes"]>0)
        self.assertEqual(q["task_provenance"]["task_sha256"],parent["report"]["task_provenance"]["task_sha256"])
        metrics = q["quality"]["overall"]
        self.assertEqual((metrics["tested"],metrics["v7_correct"],metrics["v8_correct"]),(176,12,9))
        families = q["quality"]["families"]
        for key,value in metrics.items():
            self.assertEqual(sum(f[key] for f in families.values()),value)
        for row in [metrics,*families.values()]:
            for v in ("v7","v8"):
                self.assertEqual(row["v9_correct"]-row[v+"_correct"],row["wins_vs_"+v]-row["regressions_vs_"+v])
                self.assertTrue(0<=row["regressions_vs_"+v]<=row[v+"_correct"]<=row["tested"])
                self.assertTrue(0<=row["wins_vs_"+v]<=row["tested"]-row[v+"_correct"])
        for version in ("v7","v8","v9"):
            t=q["transfer_diagnostics"][version]
            self.assertEqual(t["tested"],24)
            self.assertEqual(set(t["correct"]),{"code","language","math","knowledge","logic","trading"})
            self.assertTrue(all(0<=n<=4 for n in t["correct"].values()))
            self.assertTrue(math.isfinite(t["seconds"]) and t["seconds"]>0)

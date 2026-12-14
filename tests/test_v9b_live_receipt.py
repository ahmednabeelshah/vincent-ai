"""Cross-check V9B against the V9 terminal receipt and immutable baselines."""
import json
import unittest
from pathlib import Path


class RecoveryAudit(unittest.TestCase):
    def test_recovery(self):
        root = Path(__file__).resolve().parents[1]/"vincent/neural_fusion"
        a,b = [json.loads((root/(p+"_LIVE_RECEIPT.json")).read_text())["provider"]
               for p in ("V9_RETENTION","V9B_RECOVERY")]
        self.assertEqual((b["state"],b["result"],b["task_result"],b["journal_status"]),
                         ("TERMINATED","SUCCESS","SUCCESS","TERMINAL"))
        old,q = a["report"], b["report"]
        self.assertEqual(q["source_v9_run"],a["run_id"])
        self.assertEqual(q["parent_manifest_sha256"],old["checkpoint_manifest_sha256"])
        self.assertEqual(q["checkpoint_manifest_sha256"],q["checkpoint"]["manifest_sha256"])
        self.assertNotEqual(q["checkpoint_manifest_sha256"],q["parent_manifest_sha256"])
        self.assertEqual(q["checkpoint"]["status"],"PRIVATE_CHECKPOINT_READBACK_VERIFIED")
        self.assertTrue(q["reload_exact"] and q["v7_probe_parity"])
        self.assertEqual((q["post_training_peers"],q["post_training_blocks"],q["new_decoded_elements"]),(27,56,0))
        self.assertEqual(q["task_provenance"],old["task_provenance"])
        self.assertFalse(any(q[k] for k in ("promotion_allowed","production_ready","quality_acceptance","full_fusion")))
        self.assertTrue(q["general_phase_locked"])
        self.assertEqual((q["retained_datasets"],q["external_datasets_admitted"]),(29,0))
        for version in ("v7","v8","v9"):
            self.assertEqual(q["transfer_diagnostics"][version],old["transfer_diagnostics"][version])
        self.assertEqual(q["transfer_diagnostics"]["v9b"]["tested"],24)
        rows = q["quality"]["families"]
        overall = q["quality"]["overall"]
        for key,count in overall.items():
            self.assertEqual(sum(r[key] for r in rows.values()),count)
        for family,row in [*rows.items(),("overall",overall)]:
            prior = old["quality"]["families"][family] if family!="overall" else old["quality"]["overall"]
            for v in ("v7","v8","v9"):
                self.assertEqual(prior[v+"_correct"],row[v+"_correct"])
                self.assertEqual(row["v9b_correct"]-row[v+"_correct"],row["wins_vs_"+v]-row["regressions_vs_"+v])
                self.assertTrue(0<=row["regressions_vs_"+v]<=row[v+"_correct"]<=row["tested"])
                self.assertTrue(0<=row["wins_vs_"+v]<=row["tested"]-row[v+"_correct"])

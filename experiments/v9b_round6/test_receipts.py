"""Reconcile published evidence without rerunning completed screens."""
import json
from pathlib import Path
import unittest

DOCS = Path(__file__).resolve().parents[2] / "docs/research"


class Published(unittest.TestCase):
    def test_actual_coverage(self):
        r=json.loads((DOCS/"round45_actual_inference_282529321754040.json").read_text())
        self.assertEqual(r["run_id"],282529321754040)
        self.assertEqual((r["cases"],r["incremental_exact_cases"],r["fallback_count"]),(9,9,0))
        self.assertTrue(r["parent_unchanged"] and r["model_unchanged"])
        self.assertEqual(round(r["reference_seconds"]/r["incremental_seconds"],2),4.78)
        self.assertGreater(r["cached_seconds"]+r["cache_setup_seconds"],r["reference_seconds"])
        self.assertEqual((r["retention_parts_found"],r["optimizer_steps"]),(0,0))

    def test_all_arms_and_parent(self):
        r=json.loads((DOCS/"round6/screen.json").read_text())
        self.assertEqual(r["scope"],"synthetic")
        self.assertFalse(r["promotion"])
        self.assertEqual(r["run"],49941014744)
        self.assertEqual([t["seed"] for t in r["trials"]],[13,29,47])
        self.assertEqual(len({t["draws"] for t in r["trials"]}),1)
        totals=dict(control=[15,9],prefix=[12,7],head=[16,10],credit=[15,9],
                    align=[15,9],guard=[16,10],joint=[16,8])
        for arm,expected in totals.items():
            self.assertEqual([sum(t["arms"][arm]["correct"][i] for t in r["trials"])
                              for i in range(2)],expected)
        for trial in r["trials"]:
            self.assertEqual(set(trial["arms"]),set(totals))
            for row in trial["arms"].values():
                self.assertEqual(row["steps"],10)
                for key,base in (("vs_parent",trial["parent"]),
                                 ("vs_control",trial["arms"]["control"]["correct"])):
                    for old,current,counts in zip(base,row["correct"],row[key],strict=True):
                        self.assertEqual(old+counts["wins"]-counts["losses"],current)

import copy
import json
import unittest
from scripts import vincent_campaign as V


def previous():
    return {"native_evidence": {"state": "REJECT_SCALE", "actual_model": True,
        "run": 554421616622376, "scored_paths": 399, "matched_exact": 0,
        "unbounded_exact": 0},
        "protected_feedback": {"state": "RUNNING_OR_UNKNOWN", "health": "HEALTHY"}}


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.plan = V.research_engine(previous())
        self.spec = self.plan["campaign"]

    def report(self):
        def arm(x):
            return {"generated_exact": x, "steps": 300, "template_accuracy": 0.9,
                    "retention_ce": 4.0}
        return {"campaign_id": self.plan["campaign_id"], "actual_model": True,
                "paid_compute": False, "parent_unchanged": True,
                "semantic_coefficients": 617426443, "registered_parameters": 73586059,
                "source_sha": "a"*40, "review_digest": "b"*64,
                "parent_sha256": "c"*64, "split_sha256": "d"*64, "run_id": 5,
                "seeds": [{"seed": i, "candidate": arm(0.4), "matched_control": arm(0.3),
                           "mechanism_null": arm(0.32)} for i in range(3)]}

    def test_stable_plan_existing_claude(self):
        self.assertEqual(self.plan, V.research_engine(previous()))
        self.assertEqual(self.spec["owner"], "Claude")
        self.assertFalse(self.spec["standing_policy"])

    def test_no_plan_unverified(self):
        x = previous()
        x["native_evidence"]["actual_model"] = False
        self.assertIsNone(V.research_engine(x)["campaign"])

    def test_no_plan_wrong_run(self):
        x = previous()
        x["native_evidence"]["run"] = 123
        self.assertEqual(V.research_engine(x)["state"], "EVIDENCE_HOLD")

    def test_generated_source_is_stable_and_compiles(self):
        a = V.coding_engine(self.plan)
        self.assertEqual(a, V.coding_engine(self.plan))
        compile(a["source"], "generated.py", "exec")
        self.assertFalse(a["arbitrary_coding_verified"])

    def test_no_generation_on_plan_tamper(self):
        plan = copy.deepcopy(self.plan)
        plan["campaign"]["owner"] = "Other"
        with self.assertRaises(ValueError):
            V.coding_engine(plan)

    def test_busy_never_launches(self):
        result = V.snapshot(previous())
        self.assertEqual(result["training"]["state"], "RECONCILE_PRIVATE_RUN")
        self.assertFalse(result["training"]["compute_submitted"])
        self.assertFalse(result["standing_policy"])
        self.assertEqual(result["evaluation"]["state"], "REJECT_PREVIOUS_SCALE")

    def test_ready_does_not_grant_approval(self):
        x = previous()
        x["protected_feedback"]["state"] = "READY"
        result = V.snapshot(x)
        self.assertFalse(result["training"]["compute_submitted"])
        self.assertTrue(result["training"]["owner_campaign_approval_required"])

    def test_bad_connection_holds(self):
        x = previous()
        x["protected_feedback"]["health"] = "STALE"
        self.assertEqual(V.snapshot(x)["training"]["state"], "RECOVER_EXISTING_CONNECTION")

    def test_pass_never_promotes(self):
        result = V.evaluate_campaign(self.spec, self.report())
        self.assertEqual(result["state"], "NUMERIC_GATES_PASSED_REVIEW_REQUIRED")
        self.assertFalse(result["quality_claim_allowed"])
        self.assertFalse(result["promotion_authorized"])

    def test_requires_beating_null(self):
        r = self.report()
        for row in r["seeds"]:
            row["mechanism_null"]["generated_exact"] = 0.5
        self.assertEqual(V.evaluate_campaign(self.spec, r)["state"], "NUMERIC_GATES_FAILED")

    def test_retention_loss_rejects(self):
        r = self.report()
        r["seeds"][1]["candidate"]["retention_ce"] = 4.2
        self.assertEqual(V.evaluate_campaign(self.spec, r)["state"], "NUMERIC_GATES_FAILED")

    def test_missing_seed_or_wrong_steps(self):
        r = self.report()
        r["seeds"][1]["candidate"]["steps"] = 301
        self.assertEqual(V.evaluate_campaign(self.spec, r)["state"], "EVIDENCE_HOLD")
        r = self.report()
        r["seeds"][2]["seed"] = 1
        self.assertEqual(V.evaluate_campaign(self.spec, r)["state"], "EVIDENCE_HOLD")

    def test_paid_or_parent_change_holds(self):
        for key, value in (("paid_compute", True), ("parent_unchanged", False),
                           ("actual_model", False), ("campaign_id", "wrong")):
            r = self.report()
            r[key] = value
            self.assertEqual(V.evaluate_campaign(self.spec, r)["state"], "EVIDENCE_HOLD")

    def test_nan_holds(self):
        r = self.report()
        r["seeds"][0]["candidate"]["generated_exact"] = float("nan")
        self.assertEqual(V.evaluate_campaign(self.spec, r)["state"], "EVIDENCE_HOLD")

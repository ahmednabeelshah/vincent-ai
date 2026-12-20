"""Synthetic policy fixtures only: no real native model or private data."""
import copy
import hashlib
import hmac
import unittest

from experiments.vincent_unified.growth_controller import (
    ADMISSION, BASE_PARAMETERS, BASE_PERSISTENT, canonical, digest, evaluate_growth,
)

NOW = 1_800_000_000
SECRET = b"synthetic fixture only; not an authority"
PLAN = dict(parent="1"*64, source="2"*64, tokenizer="3"*64, data="4"*64,
            seed=1, arms=[{"rank": 8, "lr": .001}, {"rank": 16, "lr": .001}],
            steps=8, max_bytes=1_000_000)


def sign(e):
    e = copy.deepcopy(e)
    e.pop("signature", None)
    e["signature"] = hmac.new(SECRET, canonical(e), hashlib.sha256).hexdigest()
    return e


def verify(payload, sig):
    return hmac.compare_digest(hmac.new(SECRET, payload, hashlib.sha256).hexdigest(), sig)


def fixture():
    control = dict(examples=8, tokens=1024, updates=8, cpu_ms=1000,
                   rss_bytes=100000, snapshot_bytes=50000)
    e = dict(schema="native-growth-evidence-1", campaign=digest(PLAN),
             **{k: PLAN[k] for k in ("parent", "source", "tokenizer", "data")},
             issued_at=NOW-10, expires_at=NOW+10, width=128,
             base_parameters=BASE_PARAMETERS, base_persistent=BASE_PERSISTENT,
             control_rank=8, candidate_rank=16, lr=.001, next_seed=4,
             admission={k: True for k in ADMISSION},
             limits=dict(max_added_parameters=5000, max_rss_bytes=200000,
                         max_snapshot_bytes=200000, max_cpu_ms=1200,
                         compute_tolerance_bp=1000, min_gain_bp=500, plateau_bp=100),
             replicates=[dict(seed=i, run_id=digest(i), coding_panel="5"*64,
                              reasoning_panel="6"*64, retention_panel="7"*64,
                              coding_n=100, prior_correct=30, control_correct=40,
                              pilot_correct=60, gains=20, losses=0, reasoning_n=50,
                              reasoning_lost=0, retention_n=50, retention_lost=0,
                              control=copy.deepcopy(control),
                              pilot=dict(control, cpu_ms=1050, rss_bytes=120000))
                         for i in (1, 2, 3)])
    return sign(e)


class GrowthPolicy(unittest.TestCase):
    def decide(self, e):
        return evaluate_growth(PLAN, sign(e), verify_evidence=verify, now=NOW)

    def hold(self, e, reason):
        d = self.decide(e)
        self.assertEqual(d["status"], "HOLD")
        self.assertEqual(d["reason"], reason)
        self.assertFalse(d["execution_allowed"])
        self.assertFalse(d["promotion_allowed"])

    def test_replication_creates_bounded_confirmation_only(self):
        d = self.decide(fixture())
        self.assertEqual(d["status"], "PROPOSE_GROWTH")
        self.assertEqual(d["reason"], "REPLICATED_PROGRESS_AND_CAPACITY_GAIN")
        self.assertEqual(d["next_arms"], PLAN["arms"])
        self.assertEqual(d["candidate_added_trainable_parameters"], 4096)
        self.assertEqual(d["incremental_trainable_parameters_vs_control"], 2048)
        self.assertEqual(d["candidate_semantic_coefficients"], 617426443+4096)
        self.assertFalse(d["execution_allowed"])
        self.assertFalse(d["promotion_allowed"])

    def test_plateau_requires_larger_pilot_gain(self):
        e=fixture()
        for r in e["replicates"]:
            r["prior_correct"]=r["control_correct"]
        self.assertEqual(self.decide(e)["status"],"PROPOSE_GROWTH")
        for r in e["replicates"]:
            r.update(pilot_correct=41,gains=1)
        self.hold(e,"CAPACITY_GAIN_NOT_REPLICATED")

    def test_no_trust_root(self):
        self.assertEqual(evaluate_growth(PLAN, fixture(), now=NOW)["reason"],
                         "INDEPENDENT_VERIFIER_UNAVAILABLE")

    def test_invalid_signature_and_tampering(self):
        e=fixture();e["limits"]["max_cpu_ms"]=2000
        self.assertEqual(evaluate_growth(PLAN,e,verify_evidence=verify,now=NOW)["reason"],
                         "INDEPENDENT_VERIFICATION_FAILED")

    def test_false_or_missing_attestation(self):
        for key in ADMISSION:
            with self.subTest(key=key):
                e=fixture();e["admission"][key]=False
                self.hold(e,"ADMISSION_HOLD")
        e=fixture();del e["admission"]["dataset_admitted"]
        self.hold(e,"ADMISSION_HOLD")

    def test_expired_evidence(self):
        e=fixture();e["expires_at"]=NOW
        self.hold(e,"STALE_OR_INVALID_EVIDENCE")

    def test_lineage_binding(self):
        for key in ("parent","source","tokenizer","data","campaign"):
            with self.subTest(key=key):
                e=fixture();e[key]="f"*64
                self.hold(e,"CAMPAIGN_BINDING_MISMATCH")

    def test_inventory_not_inflated(self):
        e=fixture();e["base_parameters"]=617426443
        self.hold(e,"NATIVE_PARENT_INVENTORY_MISMATCH")

    def test_unreviewed_and_oversized_rank(self):
        e=fixture();e["candidate_rank"]=24
        self.hold(e,"UNREVIEWED_PILOT_MENU")
        e["candidate_rank"]=65
        self.hold(e,"UNSUPPORTED_RESIDUAL_GROWTH")

    def test_duplicate_replicates_and_reused_confirmation(self):
        e=fixture();e["replicates"][2]["seed"]=2
        self.hold(e,"DUPLICATE_OR_INVALID_REPLICATE")
        e=fixture();e["next_seed"]=2
        self.hold(e,"CAMPAIGN_OR_CONFIRMATION_SEED_MISMATCH")

    def test_learning_and_retention_regressions(self):
        e=fixture();e["replicates"][0]["prior_correct"]=50
        self.hold(e,"LEARNING_REGRESSION")
        for field in ("reasoning_lost","retention_lost"):
            e=fixture();e["replicates"][0][field]=1
            self.hold(e,"REASONING_OR_RETENTION_REGRESSION")

    def test_paired_and_panel_integrity(self):
        e=fixture();e["replicates"][1]["pilot_correct"]=90
        self.hold(e,"INVALID_PAIRED_CODING_COUNTS")
        e=fixture();e["replicates"][1]["coding_panel"]="8"*64
        self.hold(e,"PANEL_IDENTITY_MISMATCH")

    def test_resources_and_matched_controls(self):
        e=fixture();e["limits"]["max_added_parameters"]=1024
        self.hold(e,"PARAMETER_BUDGET_HOLD")
        for field in ("cpu_ms","rss_bytes","snapshot_bytes"):
            e=fixture();e["replicates"][0]["pilot"][field]=9_999_999
            self.hold(e,"MEASURED_RESOURCE_HOLD")
        e=fixture();e["replicates"][0]["pilot"]["tokens"]+=1
        self.hold(e,"UNMATCHED_TRAINING_CONTROL")
        e=fixture();e["replicates"][0]["pilot"]["cpu_ms"]=1150
        self.hold(e,"UNMATCHED_TRAINING_CONTROL")

    def test_synthetic_evidence_cannot_claim_native(self):
        e=fixture();e["admission"]["actual_native"]=False
        self.hold(e,"ADMISSION_HOLD")

    def test_malformed_receipt_fails_closed(self):
        for e in (None, [], {}, {"signature": "x"}):
            self.assertEqual(evaluate_growth(PLAN,e,verify_evidence=verify,now=NOW)["status"],"HOLD")


if __name__ == "__main__":
    unittest.main()

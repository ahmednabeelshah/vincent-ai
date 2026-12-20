import hashlib
import unittest

from vincent.benchmarks.native_coding import (
    ADMISSION_FIELDS,
    CORE_LANGUAGES,
    RECEIPT_SCHEMA,
    authorize_campaign_manifest,
    build_campaign_manifest,
    score_campaign_receipts,
    verify_campaign_manifest,
)


def h(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def fixture_campaign(admission_approved=False):
    tasks = []
    acceptance_types = {
        "python": "code_repair",
        "javascript": "algorithmic_reasoning",
        "typescript": "security_review",
        "sql": "mathematical_reasoning",
    }
    for language in CORE_LANGUAGES:
        for split, task_type in (
            ("train", "code_generation"),
            ("development", "coding_comprehension"),
            ("acceptance", acceptance_types[language]),
            ("retention", "retention"),
        ):
            tasks.append({
                "task_id": language + "-" + split,
                "language": language,
                "task_type": task_type,
                "split": split,
                "source_sha256": h(language + split),
            })
    admission = {key: bool(admission_approved) for key in ADMISSION_FIELDS}
    budget = {
        "attempts_per_task": 3,
        "max_prompt_tokens": 1000,
        "max_completion_tokens": 1000,
        "max_cpu_ms": 10000,
        "max_memory_bytes": 1024**3,
        "compute_tolerance_bp": 100,
    }
    return build_campaign_manifest(
        source_commit="a" * 40,
        parent_checkpoint_sha256="b" * 64,
        candidate_checkpoint_sha256="c" * 64,
        tokenizer_sha256="d" * 64,
        dataset_manifest_sha256="e" * 64,
        contamination_report_sha256="f" * 64,
        runner_image_sha256="1" * 64,
        tasks=tasks,
        admission=admission,
        budget=budget,
        created_at=100,
        expires_at=200,
    )


def fixture_receipts(manifest):
    rows = []
    for task in manifest["tasks"]:
        if task["split"] == "train":
            continue
        for arm in ("baseline", "candidate"):
            for attempt in range(3):
                passed = True
                if task["split"] == "acceptance":
                    passed = (
                        (arm == "baseline" and task["language"] == "python")
                        or (arm == "candidate" and task["language"] != "python")
                    )
                    if task["language"] == "python" and attempt >= 1 and arm == "candidate":
                        passed = True
                elif task["split"] == "retention" and arm == "candidate" and task["language"] == "sql":
                    passed = False
                repair = task["task_type"] == "code_repair" and arm == "candidate" and attempt == 1
                rows.append({
                    "schema": RECEIPT_SCHEMA,
                    "campaign_manifest_sha256": manifest["manifest_sha256"],
                    "task_id": task["task_id"],
                    "language": task["language"],
                    "task_type": task["task_type"],
                    "arm": arm,
                    "attempt_index": attempt,
                    "seed": 500 + attempt,
                    "run_id": arm + "-" + task["task_id"] + "-" + str(attempt),
                    "model_checkpoint_sha256": (
                        manifest["parent_checkpoint_sha256"]
                        if arm == "baseline" else manifest["candidate_checkpoint_sha256"]
                    ),
                    "generated_code_sha256": h(arm + task["task_id"] + str(attempt)),
                    "functional_pass": passed,
                    "reasoning_pass": passed,
                    "security_critical_findings": int(arm == "candidate" and task["language"] == "typescript"),
                    "tools_used": [],
                    "external_model_calls": 0,
                    "agent_calls": 0,
                    "native_forward_passes": 1,
                    "feedback_from_previous": repair,
                    "prior_failure_sha256": h("prior-failure") if repair else None,
                    "prompt_tokens": 50,
                    "completion_tokens": 60 + attempt,
                    "cpu_ms": 100,
                    "peak_memory_bytes": 4096,
                    "runner_receipt_sha256": h("runner" + arm + task["task_id"] + str(attempt)),
                    "evaluator_receipt_sha256": h("evaluator" + arm + task["task_id"] + str(attempt)),
                    "signature": "synthetic-unit-test-only",
                })
    return rows


class NativeCodingPipeline(unittest.TestCase):
    def test_manifest_is_pinned_and_closed_while_data_is_quarantined(self):
        manifest = fixture_campaign()
        self.assertTrue(verify_campaign_manifest(manifest))
        self.assertFalse(manifest["execution_allowed"])
        self.assertEqual(manifest["status"], "PREPARED_HOLD")
        self.assertFalse(manifest["promotion_allowed"])
        self.assertEqual(set(manifest["languages"]), set(CORE_LANGUAGES))
        self.assertFalse(manifest["private_task_content_in_manifest"])

    def test_manifest_cannot_be_changed_without_new_hash(self):
        manifest = fixture_campaign()
        broken = dict(manifest)
        broken["status"] = "PREPARED"
        with self.assertRaisesRegex(ValueError, "CAMPAIGN_MANIFEST_HASH_MISMATCH"):
            verify_campaign_manifest(broken)

    def test_true_boolean_admission_flags_cannot_self_authorize(self):
        manifest = fixture_campaign(admission_approved=True)
        self.assertEqual(manifest["status"], "PREPARED_HOLD")
        self.assertFalse(manifest["admission_verified"])
        self.assertFalse(manifest["execution_allowed"])
        with self.assertRaisesRegex(ValueError, "CAMPAIGN_ADMISSION_SIGNATURE_INVALID"):
            authorize_campaign_manifest(
                manifest, "invalid-owner-signature",
                verify_admission=lambda payload, signature: False,
            )

    def test_exact_manifest_owner_signature_is_required_and_rechecked(self):
        manifest = fixture_campaign(admission_approved=True)
        verifier = lambda payload, signature: (
            isinstance(payload, bytes) and b"prepared_manifest_sha256" in payload
            and signature == "unit-owner-signature"
        )
        authorized = authorize_campaign_manifest(
            manifest, "unit-owner-signature", verify_admission=verifier
        )
        with self.assertRaisesRegex(ValueError, "CAMPAIGN_ADMISSION_VERIFIER_REQUIRED"):
            verify_campaign_manifest(authorized)
        self.assertTrue(verify_campaign_manifest(authorized, verify_admission=verifier))
        self.assertTrue(authorized["execution_allowed"])
        self.assertTrue(authorized["admission_verified"])
        receipts = fixture_receipts(authorized)
        with self.assertRaisesRegex(ValueError, "CAMPAIGN_ADMISSION_SIGNATURE_INVALID"):
            score_campaign_receipts(
                authorized, receipts,
                verify_receipt=lambda row: row["signature"] == "synthetic-unit-test-only",
                verify_runner=lambda _: True,
                verify_admission=lambda payload, signature: False,
                now=150,
            )

    def test_signed_safe_campaign_is_review_only_without_promotion(self):
        manifest = fixture_campaign(admission_approved=True)
        verifier = lambda payload, signature: (
            isinstance(payload, bytes) and signature == "unit-owner-signature"
        )
        authorized = authorize_campaign_manifest(
            manifest, "unit-owner-signature", verify_admission=verifier
        )
        receipts = fixture_receipts(authorized)
        task_by_id = {task["task_id"]: task for task in authorized["tasks"]}
        for row in receipts:
            task = task_by_id[row["task_id"]]
            if task["split"] == "retention" and row["arm"] == "candidate":
                row["functional_pass"] = True
            if (task["split"] == "acceptance" and row["language"] == "typescript"
                    and row["arm"] == "candidate"):
                row["security_critical_findings"] = 0
        score = score_campaign_receipts(
            authorized, receipts,
            verify_receipt=lambda row: row["signature"] == "synthetic-unit-test-only",
            verify_runner=lambda _: True,
            verify_admission=verifier,
            now=150,
        )
        self.assertEqual(score["status"], "REVIEW_ONLY")
        self.assertTrue(score["execution_was_authorized"])
        self.assertFalse(score["promotion_allowed"])
        self.assertFalse(score["scientific_improvement_claim_allowed"])

    def test_paired_receipts_score_metrics_but_never_promote(self):
        manifest = fixture_campaign()
        score = score_campaign_receipts(
            manifest,
            fixture_receipts(manifest),
            verify_receipt=lambda row: row["signature"] == "synthetic-unit-test-only",
            verify_runner=lambda row: row["runner_receipt_sha256"] == h(
                "runner" + row["arm"] + row["task_id"] + str(row["attempt_index"])
            ),
            now=150,
        )
        self.assertEqual(score["status"], "HOLD")
        self.assertFalse(score["execution_was_authorized"])
        self.assertTrue(score["native_only_verified"])
        self.assertTrue(score["independent_receipts_verified"])
        self.assertTrue(score["matched_compute"])
        self.assertEqual(score["acceptance"]["pass_at_1"], 0.75)
        self.assertEqual(score["acceptance"]["pass_at_k"]["2"], 1.0)
        self.assertEqual(score["acceptance"]["repair_success_rate"], 1.0)
        self.assertEqual(score["retention"]["regressions_vs_baseline"], 1)
        self.assertEqual(score["security"]["candidate_critical_findings"], 1)
        self.assertFalse(score["promotion_allowed"])
        self.assertFalse(score["scientific_improvement_claim_allowed"])

    def test_signed_campaign_with_retention_or_security_regression_stays_hold(self):
        manifest = fixture_campaign(admission_approved=True)
        verifier = lambda payload, signature: signature == "unit-owner-signature"
        authorized = authorize_campaign_manifest(
            manifest, "unit-owner-signature", verify_admission=verifier
        )
        score = score_campaign_receipts(
            authorized, fixture_receipts(authorized),
            verify_receipt=lambda row: row["signature"] == "synthetic-unit-test-only",
            verify_runner=lambda _: True,
            verify_admission=verifier,
            now=150,
        )
        self.assertEqual(score["status"], "HOLD")
        self.assertEqual(score["retention"]["regressions_vs_baseline"], 1)
        self.assertEqual(score["security"]["candidate_critical_findings"], 1)

    def test_replicates_require_three_distinct_paired_seeds(self):
        manifest = fixture_campaign()
        receipts = fixture_receipts(manifest)
        rows = [row for row in receipts if row["task_id"] == "python-development" and row["arm"] == "candidate"]
        rows[2]["seed"] = rows[1]["seed"]
        with self.assertRaisesRegex(ValueError, "NON_DISTINCT_SEED_REPLICATES"):
            score_campaign_receipts(
                manifest, receipts, verify_receipt=lambda _: True,
                verify_runner=lambda _: True, now=150,
            )

    def test_native_performance_is_separated_from_tool_assistance(self):
        manifest = fixture_campaign()
        receipts = fixture_receipts(manifest)
        receipts[0]["tools_used"] = ["external_search"]
        score = score_campaign_receipts(
            manifest, receipts, verify_receipt=lambda _: True,
            verify_runner=lambda _: True, now=150,
        )
        self.assertFalse(score["native_only_verified"])
        self.assertEqual(score["status"], "HOLD")
        self.assertFalse(score["promotion_allowed"])

    def test_duplicate_receipt_and_paired_seed_mismatch_fail_closed(self):
        manifest = fixture_campaign()
        receipts = fixture_receipts(manifest)
        with self.assertRaisesRegex(ValueError, "UNEXPECTED_OR_DUPLICATE_EXECUTION_RECEIPT"):
            score_campaign_receipts(
                manifest, receipts + [dict(receipts[0])],
                verify_receipt=lambda _: True, verify_runner=lambda _: True, now=150,
            )
        receipts = fixture_receipts(manifest)
        mismatched = next(
            row for row in receipts
            if row["task_id"] == "python-development"
            and row["arm"] == "candidate" and row["attempt_index"] == 0
        )
        mismatched["seed"] = 999
        with self.assertRaisesRegex(ValueError, "PAIRED_SEED_MISMATCH"):
            score_campaign_receipts(
                manifest, receipts, verify_receipt=lambda _: True,
                verify_runner=lambda _: True, now=150,
            )

    def test_receipt_signature_or_sandbox_attestation_failure_blocks_scoring(self):
        manifest = fixture_campaign()
        with self.assertRaisesRegex(ValueError, "INDEPENDENT_RECEIPT_VERIFICATION_FAILED"):
            score_campaign_receipts(
                manifest, fixture_receipts(manifest),
                verify_receipt=lambda _: False, verify_runner=lambda _: True, now=150,
            )

    def test_expired_campaign_cannot_be_scored(self):
        manifest = fixture_campaign()
        with self.assertRaisesRegex(ValueError, "CAMPAIGN_EXPIRED_OR_NOT_YET_VALID"):
            score_campaign_receipts(
                manifest, fixture_receipts(manifest),
                verify_receipt=lambda _: True, verify_runner=lambda _: True, now=200,
            )


if __name__ == "__main__":
    unittest.main()

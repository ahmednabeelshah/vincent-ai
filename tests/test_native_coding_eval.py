"""Synthetic fixtures for native coding campaign and signed scorecard contracts."""
import copy
import unittest

from experiments.vincent_unified.native_coding_eval import (
    ADMISSION_FIELDS,
    CORE_LANGUAGES,
    authorize_coding_campaign,
    build_coding_campaign,
    digest,
    score_coding_campaign,
)


def sha(label):
    return digest(label)


def fixture(admission=None):
    tasks = []
    for split in ("train", "development", "acceptance", "retention"):
        for language in CORE_LANGUAGES:
            key = f"{split}-{language}"
            tasks.append({
                "task_id": key,
                "item_sha256": sha("item:" + key),
                "prompt_sha256": sha("prompt:" + key),
                "source_sha256": sha("source:" + key),
                "language": language,
                "task_type": "sql" if language == "sql" else "algorithmic",
                "split": split,
            })
    return build_coding_campaign(
        source_commit="a" * 40,
        parent_checkpoint_sha256="1" * 64,
        candidate_checkpoint_sha256="2" * 64,
        tokenizer_sha256="3" * 64,
        dataset_manifest_sha256="4" * 64,
        contamination_report_sha256="5" * 64,
        runner_image_sha256="6" * 64,
        evaluator_id="isolated-coding-evaluator-v1",
        seeds=[11, 17, 23],
        tasks=tasks,
        limits={
            "max_cpu_ms": 10000,
            "max_tokens": 4096,
            "max_memory_bytes": 2**30,
            "compute_tolerance_bp": 1000,
        },
        admission=dict(admission or {key: True for key in ADMISSION_FIELDS}),
    )


def signed_receipts(manifest, *, candidate_overrides=None, baseline_overrides=None):
    candidate_overrides = candidate_overrides or {}
    baseline_overrides = baseline_overrides or {}
    baseline, candidate = [], []
    task_map = {row["task_id"]: row for row in manifest["tasks"]}
    for task in manifest["tasks"]:
        if task["split"] not in {"acceptance", "retention"}:
            continue
        for seed in manifest["seeds"]:
            for target, checkpoint, overrides, rows in (
                ("baseline", manifest["parent_checkpoint_sha256"], baseline_overrides, baseline),
                ("candidate", manifest["candidate_checkpoint_sha256"], candidate_overrides, candidate),
            ):
                correct = target == "candidate" and task["split"] == "acceptance"
                retention_ok = True
                payload = {
                    "schema": "vincent-native-coding-receipt-v1",
                    "campaign_sha256": manifest["manifest_sha256"],
                    "task_id": task["task_id"],
                    "item_sha256": task["item_sha256"],
                    "source_sha256": task["source_sha256"],
                    "language": task["language"],
                    "task_type": task["task_type"],
                    "split": task["split"],
                    "seed": seed,
                    "attempt": 0,
                    "checkpoint_sha256": checkpoint,
                    "runner_image_sha256": manifest["runner_image_sha256"],
                    "evaluator_id": manifest["evaluator_id"],
                    "native_forward_passes": 12,
                    "tool_calls": 0,
                    "delegated_model_calls": 0,
                    "agent_orchestration_calls": 0,
                    "cpu_ms": 1000,
                    "token_count": 128,
                    "peak_memory_bytes": 64 * 1024**2,
                    "compute_budget_cpu_ms": manifest["limits"]["max_cpu_ms"],
                    "compute_budget_tokens": manifest["limits"]["max_tokens"],
                    "functional_correct": correct,
                    "reasoning_correct": correct,
                    "repair_success": correct,
                    "retention_passed": retention_ok,
                    "security_critical_findings": 0,
                    "pass_at_k": 0.8 if correct else 0.3,
                }
                payload.update(overrides.get(task["task_id"], {}))
                rows.append({"payload": payload, "signature": "fixture-signature"})
    return baseline, candidate


def verify_receipt(payload, signature):
    return bool(payload) and signature == "fixture-signature"


def verify_admission(payload, signature):
    return bool(payload) and signature == "fixture-owner-signature"


class NativeCodingEvaluation(unittest.TestCase):
    def authorize(self, manifest):
        return authorize_coding_campaign(
            manifest, "fixture-owner-signature", verify_admission=verify_admission
        )

    def test_manifest_is_pinned_and_never_executable(self):
        manifest = fixture()
        self.assertEqual(manifest["status"], "PREPARED")
        self.assertFalse(manifest["execution_allowed"])
        self.assertFalse(manifest["promotion_allowed"])
        self.assertFalse(manifest["receipt_review_allowed"])
        self.assertEqual(set(manifest["core_languages"]), set(CORE_LANGUAGES))
        self.assertEqual(len(manifest["tasks"]), 16)
        self.assertTrue(all(set(row) == {
            "task_id", "item_sha256", "prompt_sha256", "source_sha256",
            "language", "task_type", "split"
        } for row in manifest["tasks"]))
        self.assertEqual(manifest["manifest_sha256"], digest({
            key: value for key, value in manifest.items()
            if key not in {"manifest_sha256", "status", "execution_allowed",
                           "receipt_review_allowed", "promotion_allowed"}
        }))

    def test_manifest_rejects_missing_core_language_and_duplicate_source(self):
        manifest = fixture()
        tasks = [copy.deepcopy(row) for row in manifest["tasks"]]
        tasks = [row for row in tasks if not (
            row["split"] == "acceptance" and row["language"] == "sql"
        )]
        with self.assertRaisesRegex(ValueError, "CODING_CORE_LANGUAGE_COVERAGE_MISSING"):
            fixture_tasks(tasks)
        tasks = [copy.deepcopy(row) for row in manifest["tasks"]]
        tasks[-1]["source_sha256"] = tasks[0]["source_sha256"]
        with self.assertRaisesRegex(ValueError, "CODING_TASK_CONTAMINATION_OR_DUPLICATE"):
            fixture_tasks(tasks)

    def test_campaign_is_held_when_any_external_admission_is_missing(self):
        flags = {key: True for key in ADMISSION_FIELDS}
        flags["dataset_admitted"] = False
        manifest = fixture(admission=flags)
        self.assertEqual(manifest["status"], "HOLD")
        baseline, candidate = signed_receipts(manifest)
        self.assertEqual(score_coding_campaign(
            manifest, baseline, candidate, verify_receipt=verify_receipt,
            verify_admission=verify_admission
        )["status"], "HOLD")

    def test_missing_or_invalid_admission_signature_holds_scorecard(self):
        prepared = fixture()
        baseline, candidate = signed_receipts(prepared)
        self.assertEqual(score_coding_campaign(
            prepared, baseline, candidate, verify_receipt=verify_receipt,
            verify_admission=verify_admission
        )["status"], "HOLD")
        manifest = self.authorize(fixture())
        manifest["admission_signature"] = "invalid-signature"
        baseline, candidate = signed_receipts(manifest)
        self.assertEqual(score_coding_campaign(
            manifest, baseline, candidate, verify_receipt=verify_receipt,
            verify_admission=verify_admission
        )["status"], "HOLD")

    def test_signed_receipts_create_nonpromotable_language_scorecard(self):
        manifest = self.authorize(fixture())
        baseline, candidate = signed_receipts(manifest)
        score = score_coding_campaign(
            manifest, baseline, candidate, verify_receipt=verify_receipt,
            verify_admission=verify_admission
        )
        self.assertEqual(score["status"], "REVIEW_REQUIRED")
        self.assertEqual(score["paired_receipts"], 24)
        self.assertEqual(set(score["by_language"]), set(CORE_LANGUAGES))
        self.assertEqual(set(score["by_task_type"]), {"algorithmic", "sql"})
        self.assertTrue(score["candidate_functional_improved_all_core_languages"])
        python = score["by_language"]["python"]
        self.assertEqual(python["baseline_functional_correct"], 0.0)
        self.assertEqual(python["candidate_functional_correct"], 1.0)
        self.assertEqual(python["baseline_repair_success"], 0.0)
        self.assertEqual(python["candidate_repair_success"], 1.0)
        self.assertEqual(python["baseline_cpu_ms"], 1000.0)
        self.assertEqual(python["candidate_token_count"], 128.0)
        self.assertEqual(python["candidate_peak_memory_bytes"], 64 * 1024**2)
        self.assertTrue(score["matched_compute"])
        self.assertTrue(score["native_forward_only"])
        self.assertFalse(score["promotion_allowed"])
        self.assertFalse(score["scientific_improvement_claim_allowed"])

    def test_missing_receipt_pair_holds(self):
        manifest = self.authorize(fixture())
        baseline, candidate = signed_receipts(manifest)
        candidate.pop()
        score = score_coding_campaign(
            manifest, baseline, candidate, verify_receipt=verify_receipt,
            verify_admission=verify_admission
        )
        self.assertEqual(score["status"], "HOLD")

    def test_unverified_receipt_holds(self):
        manifest = self.authorize(fixture())
        baseline, candidate = signed_receipts(manifest)
        candidate[0]["signature"] = "not-signed"
        score = score_coding_campaign(
            manifest, baseline, candidate, verify_receipt=verify_receipt,
            verify_admission=verify_admission
        )
        self.assertEqual(score["status"], "HOLD")

    def test_tool_delegation_is_not_native_coding_evidence(self):
        manifest = self.authorize(fixture())
        baseline, candidate = signed_receipts(manifest)
        candidate[0]["payload"]["tool_calls"] = 1
        score = score_coding_campaign(
            manifest, baseline, candidate, verify_receipt=verify_receipt,
            verify_admission=verify_admission
        )
        self.assertEqual(score["status"], "HOLD")

    def test_candidate_checkpoint_and_compute_are_pinned(self):
        manifest = self.authorize(fixture())
        baseline, candidate = signed_receipts(manifest)
        candidate[0]["payload"]["checkpoint_sha256"] = "f" * 64
        self.assertEqual(score_coding_campaign(
            manifest, baseline, candidate, verify_receipt=verify_receipt,
            verify_admission=verify_admission
        )["status"], "HOLD")
        baseline, candidate = signed_receipts(manifest)
        candidate[0]["payload"]["compute_budget_tokens"] += 1
        self.assertEqual(score_coding_campaign(
            manifest, baseline, candidate, verify_receipt=verify_receipt,
            verify_admission=verify_admission
        )["status"], "HOLD")

    def test_unmatched_token_budget_holds(self):
        manifest = self.authorize(fixture())
        baseline, candidate = signed_receipts(manifest)
        candidate[0]["payload"]["token_count"] *= 2
        score = score_coding_campaign(
            manifest, baseline, candidate, verify_receipt=verify_receipt,
            verify_admission=verify_admission
        )
        self.assertEqual(score["status"], "HOLD")

    def test_non_string_task_categories_fail_cleanly(self):
        manifest = fixture()
        tasks = [copy.deepcopy(row) for row in manifest["tasks"]]
        tasks[0]["language"] = []
        with self.assertRaisesRegex(ValueError, "CODING_TASK_CATEGORY_INVALID"):
            fixture_tasks(tasks)

    def test_retention_and_security_regressions_hold(self):
        manifest = self.authorize(fixture())
        baseline, candidate = signed_receipts(
            manifest, candidate_overrides={
                "retention-python": {"retention_passed": False},
                "acceptance-sql": {"security_critical_findings": 1},
            },
        )
        score = score_coding_campaign(
            manifest, baseline, candidate, verify_receipt=verify_receipt,
            verify_admission=verify_admission
        )
        self.assertEqual(score["status"], "HOLD")
        self.assertEqual(score["reason"], "RETENTION_OR_SECURITY_REGRESSION")

    def test_wrong_source_and_duplicate_receipt_are_rejected(self):
        manifest = self.authorize(fixture())
        baseline, candidate = signed_receipts(manifest)
        candidate[0]["payload"]["source_sha256"] = "e" * 64
        self.assertEqual(score_coding_campaign(
            manifest, baseline, candidate, verify_receipt=verify_receipt,
            verify_admission=verify_admission
        )["status"], "HOLD")
        baseline, candidate = signed_receipts(manifest)
        candidate.append(copy.deepcopy(candidate[0]))
        self.assertEqual(score_coding_campaign(
            manifest, baseline, candidate, verify_receipt=verify_receipt,
            verify_admission=verify_admission
        )["status"], "HOLD")


def fixture_tasks(tasks):
    return build_coding_campaign(
        source_commit="a"*40,
        parent_checkpoint_sha256="1"*64,
        candidate_checkpoint_sha256="2"*64,
        tokenizer_sha256="3"*64,
        dataset_manifest_sha256="4"*64,
        contamination_report_sha256="5"*64,
        runner_image_sha256="6"*64,
        evaluator_id="isolated-coding-evaluator-v1",
        seeds=[11,17,23],
        tasks=tasks,
        limits={"max_cpu_ms":10000,"max_tokens":4096,
                "max_memory_bytes":2**30,"compute_tolerance_bp":1000},
        admission={key:True for key in ADMISSION_FIELDS},
    )


if __name__ == "__main__":
    unittest.main()

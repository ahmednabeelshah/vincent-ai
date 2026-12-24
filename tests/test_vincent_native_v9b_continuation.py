import unittest
from datetime import datetime, timezone
from pathlib import Path

from scripts.vincent_native_v9b_continuation import (
    FOLD_PROGRESS_SCHEMA,
    MAX_RESUME_ATTEMPTS,
    PROGRESS_SCHEMA,
    STAGES,
    next_action,
    next_stage,
    resumable_fold,
    resumable_h003,
    should_admit_native_continuation,
    stage_chain_accepted,
)


class NativeContinuationTests(unittest.TestCase):
    def receipt(self, stage, parent="51525093692", **changes):
        value = {
            "stage": stage,
            "parent_run_id": parent,
            "actual_model": True,
            "asset_sha256_verified": True,
            "checkpoint_inventory_verified": True,
            "checkpoint_writes": 0,
            "model_or_data_published": False,
            "release_id": 484448688,
            "asset_count": 6,
            "semantic_coefficients": 617_426_443,
            "neural_banks": 27,
            "expansion_blocks": 56,
        }
        if stage == "H-003":
            value.update(status="BASELINE_MATCH", tested=176, exact_correct=12,
                         historical_reference_exact=12)
        elif stage == "H-007":
            value.update(
                status="ACCEPTED", tested=50, finite=True, model_state_unchanged=True,
                checkpoint_writes=0,
                accuracy={"tested": 50, "exact": 7},
                baseline_accuracy={"tested": 50, "exact": 7},
                max_absolute_logit_error=1e-5,
                max_relative_logit_error=1e-5,
                relative_l2_logit_error=1e-5,
                kl_divergence_mean=1e-6,
                total_variation_mean=1e-5,
                fallback_count=0,
                greedy_token_agreement=1.0, token_positions_agreement=1.0,
                speedup_vs_unfolded_fp32=1.75, speedup_vs_existing_engine=1.2,
                selected_candidate="bridge_fold_fp32",
            )
        else:
            value.update(status="ACCEPTED", finite=True, seed_count=3)
        value.update(changes)
        return value

    def progress(self, parent="51525093692", **changes):
        value = {
            "schema": PROGRESS_SCHEMA,
            "status": "PARTIAL_PROGRESS_SAVED",
            "stage": "H-003",
            "release_id": 484448688,
            "tested": 176,
            "completed_count": 64,
            "resume_attempts": 1,
            "last_parent_run_id": parent,
            "checkpoint_writes": 0,
            "model_or_data_published": False,
        }
        value.update(changes)
        return value

    def state(self, index, stage, parent="51525093692", **changes):
        prior = []
        if index >= 2:
            prior.append(self.receipt("H-003", str(int(parent) - 1)))
        if index >= 3:
            prior.append(self.receipt("H-004", str(int(parent) - 2)))
        if index >= 4:
            prior.append(self.receipt("H-006", str(int(parent) - 3)))
        latest = self.receipt(stage, parent, **changes)
        return {"stage_index": index, "last_parent_run_id": parent,
                "receipts": prior + [latest]}

    def test_h003_advances_only_after_historical_baseline_match(self):
        self.assertEqual(next_stage(self.state(1, "H-003"), "51525093692"), "H-004")
        for changes in (
            {"status": "BASELINE_DRIFT", "exact_correct": 0},
            {"exact_correct": 11},
            {"tested": 175},
            {"historical_reference_exact": 13},
        ):
            with self.subTest(changes=changes):
                self.assertIsNone(next_stage(
                    self.state(1, "H-003", **changes), "51525093692"
                ))

    def test_h004_advances_only_after_accepted_finite_three_seed_result(self):
        self.assertEqual(next_stage(self.state(2, "H-004"), "51525093692"), "H-006")
        for changes in (
            {"status": "INCONCLUSIVE"},
            {"status": "REJECTED"},
            {"finite": False},
            {"seed_count": 2},
        ):
            with self.subTest(changes=changes):
                self.assertIsNone(next_stage(
                    self.state(2, "H-004", **changes), "51525093692"
                ))

    def test_later_stage_cannot_bypass_an_earlier_drifted_stage(self):
        state = self.state(2, "H-004")
        state["receipts"][0]["status"] = "BASELINE_DRIFT"
        state["receipts"][0]["exact_correct"] = 0
        self.assertIsNone(next_stage(state, "51525093692"))

    def test_h006_advances_to_h007_and_h007_is_terminal(self):
        self.assertEqual(next_stage(self.state(3, "H-006"), "51525093692"), "H-007")
        self.assertIsNone(next_stage(self.state(4, "H-007"), "51525093692"))

    def test_h007_acceptance_requires_exact_parity_and_1_5x_speedup(self):
        self.assertEqual(STAGES, ("H-003", "H-004", "H-006", "H-007"))
        self.assertTrue(stage_chain_accepted(self.state(4, "H-007"), 4))
        for changes in (
            {"status": "REJECTED"},
            {"tested": 49},
            {"finite": False},
            {"model_state_unchanged": False},
            {"greedy_token_agreement": 0.98},
            {"token_positions_agreement": 0.99},
            {"speedup_vs_unfolded_fp32": 1.49},
            {"speedup_vs_existing_engine": 0.99},
            {"selected_candidate": None},
            {"max_absolute_logit_error": 1e-2},
            {"max_relative_logit_error": 1e-2},
            {"relative_l2_logit_error": 1e-2},
            {"kl_divergence_mean": 1e-2},
            {"total_variation_mean": 1e-2},
            {"fallback_count": 1},
            {"accuracy": {"tested": 50, "exact": 6}},
            {"baseline_accuracy": {"tested": 49, "exact": 7}},
        ):
            with self.subTest(changes=changes):
                self.assertFalse(stage_chain_accepted(self.state(4, "H-007", **changes), 4))

    def fold_progress(self, parent="51525093693", **changes):
        digest = "a" * 64
        value = {
            "schema": FOLD_PROGRESS_SCHEMA,
            "status": "PARTIAL_PROGRESS_SAVED",
            "stage": "H-007",
            "release_id": 484448688,
            "tested": 50,
            "chunk_size": 5,
            "completed_count": 5,
            "resume_cursor": 5,
            "resume_attempts": 1,
            "chunks": [{"start": 0, "count": 5}],
            "panel_sha256": digest,
            "script_sha256": digest,
            "fold_source_sha256": digest,
            "fold_driver_sha256": digest,
            "last_parent_run_id": parent,
            "checkpoint_writes": 0,
            "model_or_data_published": False,
        }
        value.update(changes)
        return value

    def test_resumable_h007_is_source_bound_and_does_not_skip_prior_gates(self):
        state = self.state(3, "H-006")
        progress = self.fold_progress()
        self.assertTrue(resumable_fold(progress, "51525093693"))
        zero_progress = self.fold_progress(
            completed_count=0, resume_cursor=0, chunks=[]
        )
        self.assertTrue(resumable_fold(zero_progress, "51525093693"))
        self.assertEqual(next_action(state, progress, "51525093692"), "H-007-RESUME")
        self.assertEqual(next_action(state, None, "51525093692"), "H-007")
        for bad in (
            {"completed_count": 50, "resume_cursor": 50},
            {"resume_attempts": MAX_RESUME_ATTEMPTS},
            {"checkpoint_writes": 1},
            {"model_or_data_published": True},
            {"last_parent_run_id": "999"},
            {"fold_source_sha256": "bad"},
            {"fold_driver_sha256": "bad"},
            {"schema": "bad"},
        ):
            with self.subTest(bad=bad):
                self.assertFalse(resumable_fold(self.fold_progress(**bad), "51525093693"))
        expired = datetime(2027, 1, 1, 0, 0, tzinfo=timezone.utc)
        self.assertFalse(resumable_fold(progress, "51525093693", now=expired))

    def test_no_receipt_or_stage_zero(self):
        self.assertIsNone(next_stage({"stage_index": 0, "receipts": []}, "51525093692"))

    def test_wrong_parent_is_rejected(self):
        self.assertIsNone(next_stage(self.state(1, "H-003"), "51525093693"))

    def test_wrong_stage_is_rejected(self):
        self.assertIsNone(next_stage(self.state(1, "H-004"), "51525093692"))

    def test_synthetic_or_unverified_model_is_rejected(self):
        self.assertIsNone(next_stage(self.state(1, "H-003", actual_model=False), "51525093692"))
        self.assertIsNone(next_stage(self.state(1, "H-003", asset_sha256_verified=False), "51525093692"))
        self.assertIsNone(next_stage(self.state(1, "H-003", checkpoint_inventory_verified=False), "51525093692"))

    def test_mutation_or_publication_is_rejected(self):
        self.assertIsNone(next_stage(self.state(1, "H-003", checkpoint_writes=1), "51525093692"))
        self.assertIsNone(next_stage(self.state(1, "H-003", model_or_data_published=True), "51525093692"))

    def test_complete_native_inventory_is_required(self):
        for changes in (
            {"release_id": 484448687},
            {"asset_count": 5},
            {"semantic_coefficients": 617_426_442},
            {"neural_banks": 26},
            {"expansion_blocks": 55},
        ):
            with self.subTest(changes=changes):
                self.assertIsNone(next_stage(
                    self.state(1, "H-003", **changes), "51525093692"
                ))

    def test_expired_authorization_is_terminal(self):
        self.assertIsNone(next_stage(
            self.state(1, "H-003"), "51525093692",
            now=datetime(2027, 1, 1, 0, 0, tzinfo=timezone.utc),
        ))

    def test_malformed_parent_is_rejected(self):
        self.assertIsNone(next_stage(self.state(1, "H-003"), "not-a-run-id"))

    def test_malformed_history_entries_are_rejected(self):
        self.assertIsNone(next_stage({"stage_index": True, "last_parent_run_id": "51525093692", "receipts": [self.receipt("H-003")]}, "51525093692"))
        self.assertIsNone(next_stage({"stage_index": 1, "last_parent_run_id": "51525093692", "receipts": ["bad-entry"]}, "51525093692"))
        self.assertIsNone(next_stage(self.state(1, "H-003", parent="bad-parent"), "51525093692"))

    def test_h003_recovery_preserves_failed_historical_receipt(self):
        failed = self.receipt("H-003", "51529421201", status="BASELINE_DRIFT", exact_correct=0)
        recovered = self.receipt("H-003", "51535500000", status="BASELINE_MATCH", exact_correct=12)
        state = {"stage_index": 1, "last_parent_run_id": "51535500000", "receipts": [failed, recovered]}
        self.assertEqual(next_stage(state, "51535500000"), "H-004")

    def test_resumable_h003_continuation_is_bounded_and_never_skips_gate(self):
        self.assertTrue(resumable_h003(self.progress(), "51525093692"))
        self.assertEqual(
            next_action({"stage_index": 0, "receipts": []}, self.progress(), "51525093692"),
            "H-003-RESUME",
        )
        # Accepted H-003 advances to H-004 rather than resuming.
        self.assertEqual(
            next_action(self.state(1, "H-003"), self.progress(), "51525093692"),
            "H-004",
        )
        # Completed or drifted state without partial progress stops.
        self.assertIsNone(next_action({"stage_index": 0, "receipts": []}, None, "51525093692"))
        for bad in (
            {"status": "COMPLETED"},
            {"stage": "H-004"},
            {"release_id": 484448687},
            {"completed_count": 0},
            {"completed_count": 176},
            {"resume_attempts": MAX_RESUME_ATTEMPTS},
            {"checkpoint_writes": 1},
            {"model_or_data_published": True},
            {"last_parent_run_id": "999"},
            {"schema": "bad"},
        ):
            with self.subTest(bad=bad):
                self.assertFalse(resumable_h003(self.progress(**bad), "51525093692"))
        self.assertFalse(resumable_h003(
            self.progress(),
            "51525093692",
            now=datetime(2027, 1, 1, 0, 0, tzinfo=timezone.utc),
        ))


    def test_decoupled_native_continuation_ignores_external_coding_failure(self):
        # Unrelated external-coding failures do not block native continuation.
        self.assertTrue(
            should_admit_native_continuation({
                "cycle": "success",
                "external-coding-propose": "failure",
                "external-coding-publish": "failure",
            })
        )
        # Native-specific failure or cancellation still fails closed.
        self.assertFalse(
            should_admit_native_continuation({
                "cycle": "failure",
                "external-coding-propose": "success",
            })
        )
        self.assertFalse(
            should_admit_native_continuation({
                "cycle": "success",
                "native-continuation-admission": "cancelled",
            })
        )

if __name__ == "__main__":
    unittest.main()

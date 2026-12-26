import unittest
from datetime import datetime, timezone
from pathlib import Path

from scripts.vincent_native_v9b_continuation import (
    MAX_RESUME_ATTEMPTS,
    PROGRESS_SCHEMA,
    next_action,
    next_stage,
    native_stage_to_run,
    resumable_h003,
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
        prior = [self.receipt("H-003", str(int(parent) - 1))] if index == 2 else []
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
        self.assertEqual(
            next_stage(self.state(2, "H-004", status="INCONCLUSIVE"),
                       "51525093692"),
            "H-004-FACTORED",
        )
        for changes in (
            {"status": "REJECTED"},
            {"finite": False},
            {"seed_count": 2},
            {"actual_model": False},
            {"checkpoint_writes": 1},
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

    def test_h006_is_terminal(self):
        state = {
            "stage_index": 4,
            "last_parent_run_id": "51525093692",
            "receipts": [
                self.receipt("H-003", "51525093690"),
                self.receipt("H-004", "51525093691"),
                self.receipt("H-006", "51525093692"),
            ],
        }
        self.assertIsNone(next_stage(state, "51525093692"))

    def test_factored_retry_requires_accepted_three_seed_native_receipt_before_h006(self):
        h003 = self.receipt("H-003", "51525093690")
        h004 = self.receipt("H-004", "51525093691", status="INCONCLUSIVE")
        accepted = self.receipt("H-004-FACTORED", "51525093692")
        state = {
            "stage_index": 3,
            "last_parent_run_id": "51525093692",
            "receipts": [h003, h004, accepted],
        }
        self.assertEqual(native_stage_to_run(state), "H-006")
        self.assertEqual(next_stage(state, "51525093692"), "H-006")

        failed = dict(accepted, status="INCONCLUSIVE")
        state["receipts"][-1] = failed
        self.assertIsNone(native_stage_to_run(state))
        self.assertIsNone(next_stage(state, "51525093692"))

    def test_factored_retry_is_one_shot_and_requires_original_h004_inconclusive(self):
        state = self.state(2, "H-004", status="INCONCLUSIVE")
        self.assertEqual(native_stage_to_run(state), "H-004-FACTORED")
        factored = self.receipt("H-004-FACTORED", "51525093692",
                                status="INCONCLUSIVE")
        state["receipts"].append(factored)
        self.assertIsNone(native_stage_to_run(state))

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



    def test_factored_optimizer_adapter_updates_only_active_parameters(self):
        import torch
        from torch import nn
        from experiments.v9b_r3.native_factored_optimizer import FactoredRMSAdapter

        model = nn.Linear(3, 2, bias=True)
        optimizer = FactoredRMSAdapter(model, lr=3e-4)
        weight_before = model.weight.detach().clone()
        bias_before = model.bias.detach().clone()
        model.weight.grad = torch.ones_like(model.weight)
        model.bias.grad = None

        changed = optimizer.step(["weight"], audit=True)
        self.assertEqual(changed, ["weight"])
        self.assertFalse(torch.equal(model.weight, weight_before))
        self.assertTrue(torch.equal(model.bias, bias_before))
        self.assertIsNone(model.weight.grad)
        self.assertEqual(optimizer.resident, 20)
        self.assertEqual(optimizer.max_state, 28)
        self.assertTrue(torch.isfinite(model.weight).all())

        model.bias.grad = torch.ones_like(model.bias)
        optimizer.step(["bias"])
        self.assertFalse(torch.equal(model.bias, bias_before))
        self.assertEqual(optimizer.resident, 28)
        optimizer.close()
        self.assertEqual(optimizer.resident, 0)


    def test_factored_retry_progress_is_resumeable_only_for_exact_stage_and_script(self):
        from scripts.vincent_native_v9b_diagnostics import (
            HYP_PROGRESS_SCHEMA,
            validate_hypothesis_progress,
        )
        progress = {
            "schema": HYP_PROGRESS_SCHEMA,
            "status": "PARTIAL_PROGRESS_SAVED",
            "stage": "H-004-FACTORED",
            "release_id": 484448688,
            "script_sha256": "a" * 64,
            "tested": 3,
            "completed_count": 1,
            "resume_attempts": 0,
            "results": [{"seed": 261213}],
            "last_parent_run_id": "51525093692",
            "model_or_data_published": False,
            "checkpoint_writes": 0,
        }
        self.assertTrue(validate_hypothesis_progress(
            progress, stage="H-004-FACTORED", release_id=484448688,
            script_sha256="a" * 64,
        ))
        self.assertFalse(validate_hypothesis_progress(
            progress, stage="H-004", release_id=484448688,
            script_sha256="a" * 64,
        ))
        self.assertFalse(validate_hypothesis_progress(
            progress, stage="H-004-FACTORED", release_id=484448688,
            script_sha256="b" * 64,
        ))
        for changes in (
            {"checkpoint_writes": 1},
            {"model_or_data_published": True},
            {"tested": 2},
            {"completed_count": 2},
            {"last_parent_run_id": "not-a-run"},
            {"resume_attempts": MAX_RESUME_ATTEMPTS},
            {"results": [{"seed": 261214}]},
            {"status": "COMPLETED"},
        ):
            corrupted = dict(progress)
            corrupted.update(changes)
            with self.subTest(changes=changes):
                self.assertFalse(validate_hypothesis_progress(
                    corrupted, stage="H-004-FACTORED", release_id=484448688,
                    script_sha256="a" * 64,
                ))


    def test_factored_retry_rejects_receipts_not_bound_to_latest_parent(self):
        state = self.state(2, "H-004", status="INCONCLUSIVE")
        state["last_parent_run_id"] = "51525093693"
        self.assertIsNone(native_stage_to_run(state))
        self.assertIsNone(next_stage(state, "51525093693"))

if __name__ == "__main__":
    unittest.main()


    def test_decoupled_native_continuation_ignores_external_coding_failure(self):
        from scripts.vincent_native_v9b_continuation import should_admit_native_continuation

        # Unrelated external-coding-propose failure does NOT block native continuation
        self.assertTrue(
            should_admit_native_continuation(
                {
                    "cycle": "success",
                    "external-coding-propose": "failure",
                    "external-coding-publish": "failure",
                }
            )
        )
        # Native-specific failure DOES fail closed
        self.assertFalse(
            should_admit_native_continuation(
                {
                    "cycle": "failure",
                    "external-coding-propose": "success",
                }
            )
        )
        self.assertFalse(
            should_admit_native_continuation(
                {
                    "cycle": "success",
                    "native-continuation-admission": "cancelled",
                }
            )
        )

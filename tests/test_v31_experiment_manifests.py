import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from experiments.vincent_unified.a0_a4_manifests import (
    ADMISSION_FIELDS,
    _authorization_body,
    build_experiment_manifest,
    canonical_json,
    manifest_templates,
    publish_immutable_manifest,
    verify_experiment_manifest,
)


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha(value):
    return hashlib.sha1(value.encode("utf-8")).hexdigest()


def admission(value=False):
    return {key: value for key in ADMISSION_FIELDS}


def limits():
    return {
        "max_train_steps": 100,
        "max_cpu_ms": 60000,
        "max_memory_bytes": 2 * 1024**3,
        "max_tokens": 100000,
        "max_storage_bytes": 1024**3,
        "compute_tolerance_bp": 100,
    }


def build(stage, *, flags=None, verifier=None, mechanism=None, evaluator="eval-a", baseline_evaluator=None, seeds=(11, 29, 47)):
    paired = stage != "A0"
    return build_experiment_manifest(
        stage=stage,
        source_commit=sha("source-commit"),
        parent_checkpoint_sha256=digest("parent"),
        candidate_checkpoint_sha256=digest("candidate") if paired else None,
        dataset_manifest_sha256=digest("datasets"),
        task_inventory_sha256=digest("task-inventory"),
        tokenizer_sha256=digest("tokenizer"),
        runner_image_sha256=digest("runner-image"),
        admission_evidence_sha256=digest("admission-evidence"),
        evaluator_id=evaluator,
        baseline_evaluator_id=baseline_evaluator,
        seeds=list(seeds),
        limits=limits(),
        admission=admission() if flags is None else flags,
        created_at=1797730000,
        expires_at=1797816400,
        mechanism=mechanism,
        verify_admission=verifier,
    )


class A0A4ManifestTests(unittest.TestCase):
    def test_all_five_templates_are_explicitly_non_executable(self):
        templates = manifest_templates()
        self.assertEqual(set(templates), {"A0", "A1", "A2", "A3", "A4"})
        for stage, template in templates.items():
            self.assertEqual(template["stage"], stage)
            self.assertEqual(template["status"], "TEMPLATE_HOLD")
            self.assertFalse(template["execution_allowed"])
            self.assertFalse(template["promotion_allowed"])
            self.assertIn("parent_checkpoint_sha256", template["required_real_pins"])
            self.assertIn("admission_evidence_sha256", template["required_real_pins"])

    def test_all_stages_are_content_pinned_but_quarantined(self):
        for stage in ("A0", "A1", "A2", "A3", "A4"):
            manifest = build(stage, mechanism="residual_growth" if stage == "A1" else None,
                             baseline_evaluator="baseline-eval" if stage == "A4" else None,
                             evaluator="independent-eval" if stage == "A4" else "eval-a")
            self.assertTrue(verify_experiment_manifest(manifest))
            self.assertEqual(manifest["status"], "PREPARED_HOLD")
            self.assertFalse(manifest["execution_allowed"])
            self.assertFalse(manifest["training_allowed"])
            self.assertFalse(manifest["promotion_allowed"])
            self.assertFalse(manifest["gpu_allowed"])
            self.assertFalse(manifest["paid_compute_allowed"])
            self.assertEqual(len(manifest["seeds"]), 3)
            self.assertEqual(manifest["source_commit"], sha("source-commit"))

    def test_true_flags_cannot_self_authorize_without_external_signature(self):
        manifest = build("A2", flags=admission(True))
        self.assertEqual(manifest["status"], "PREPARED_HOLD")
        self.assertFalse(manifest["execution_allowed"])
        unsigned = build("A2", flags=admission(True))
        expected_auth_sha = unsigned["authorization_message_sha256"]
        verifier = lambda auth_sha, evidence_sha, flags, stage: (
            auth_sha == expected_auth_sha
            and evidence_sha == digest("admission-evidence")
            and stage == "A2"
            and all(flags.values())
        )
        approved = build("A2", flags=admission(True), verifier=verifier)
        self.assertTrue(approved["execution_allowed"])
        self.assertTrue(verify_experiment_manifest(approved, verify_admission=verifier))
        with self.assertRaisesRegex(ValueError, "A0_A4_ADMISSION_VERIFIER_REQUIRED"):
            verify_experiment_manifest(approved)
        with self.assertRaisesRegex(ValueError, "A0_A4_ADMISSION_SIGNATURE_INVALID"):
            verify_experiment_manifest(approved, verify_admission=lambda *_: False)

    def test_external_authorization_is_bound_to_manifest_pins(self):
        unsigned = build("A2", flags=admission(True))
        expected_auth_sha = unsigned["authorization_message_sha256"]
        verifier = lambda auth_sha, evidence_sha, flags, stage: (
            auth_sha == expected_auth_sha
            and evidence_sha == digest("admission-evidence")
            and stage == "A2"
            and all(flags.values())
        )
        manifest = build("A2", flags=admission(True), verifier=verifier)
        changed = dict(manifest)
        changed["seeds"] = [101, 102, 103]
        changed.pop("manifest_sha256")
        changed["manifest_sha256"] = hashlib.sha256(canonical_json(changed)).hexdigest()
        with self.assertRaisesRegex(ValueError, "A0_A4_AUTHORIZATION_MESSAGE_MISMATCH"):
            verify_experiment_manifest(changed, verify_admission=verifier)
        changed_pin = build("A2", flags=admission(True), verifier=verifier, seeds=(101, 102, 103))
        self.assertFalse(changed_pin["execution_allowed"])

    def test_a1_requires_exactly_one_supported_mechanism(self):
        with self.assertRaisesRegex(ValueError, "A1_REQUIRES_EXACTLY_ONE_SUPPORTED_MECHANISM"):
            build("A1")
        good = build("A1", mechanism="global_hidden_width_growth")
        self.assertEqual(good["stage"], "A1")
        self.assertTrue(good["design"]["single_mechanism"])

    def test_a4_requires_distinct_independent_evaluator(self):
        with self.assertRaisesRegex(ValueError, "A4_INDEPENDENT_EVALUATOR_REQUIRED"):
            build("A4")
        with self.assertRaisesRegex(ValueError, "A4_EVALUATOR_MUST_BE_INDEPENDENT"):
            build("A4", evaluator="same", baseline_evaluator="same")
        manifest = build("A4", evaluator="independent", baseline_evaluator="baseline")
        self.assertTrue(manifest["independent_replication_required"])

    def test_invalid_pins_duplicate_seeds_and_limits_reject(self):
        with self.assertRaisesRegex(ValueError, "INVALID_A0_A4_SOURCE_COMMIT"):
            build_experiment_manifest(
                stage="A0", source_commit="not-a-commit",
                parent_checkpoint_sha256=digest("parent"),
                dataset_manifest_sha256=digest("datasets"),
                task_inventory_sha256=digest("tasks"),
                tokenizer_sha256=digest("tokenizer"),
                runner_image_sha256=digest("runner"),
                admission_evidence_sha256=digest("admission-evidence"),
                evaluator_id="eval", seeds=[1, 2, 3], limits=limits(),
                admission=admission(), created_at=1, expires_at=2,
            )
        with self.assertRaisesRegex(ValueError, "A0_A4_REQUIRES_THREE_UNIQUE_SEEDS"):
            build("A0", seeds=(1, 1, 2))
        bad_limits = limits()
        bad_limits["max_cpu_ms"] = 0
        with self.assertRaisesRegex(ValueError, "A0_A4_LIMIT_VALUE_INVALID"):
            build_experiment_manifest(
                stage="A0", source_commit=sha("source"),
                parent_checkpoint_sha256=digest("parent"),
                dataset_manifest_sha256=digest("datasets"),
                task_inventory_sha256=digest("tasks"),
                tokenizer_sha256=digest("tokenizer"),
                runner_image_sha256=digest("runner"),
                admission_evidence_sha256=digest("admission-evidence"),
                evaluator_id="eval", seeds=[1, 2, 3], limits=bad_limits,
                admission=admission(), created_at=1, expires_at=2,
            )

    def test_expired_and_not_yet_valid_manifests_fail_closed(self):
        manifest = build("A0")
        with self.assertRaisesRegex(ValueError, "A0_A4_MANIFEST_EXPIRED_OR_NOT_YET_VALID"):
            verify_experiment_manifest(manifest, now=manifest["created_at"] - 1)
        with self.assertRaisesRegex(ValueError, "A0_A4_MANIFEST_EXPIRED_OR_NOT_YET_VALID"):
            verify_experiment_manifest(manifest, now=manifest["expires_at"])

    def test_verification_rejects_boolean_or_float_timestamp(self):
        manifest = build("A0")
        for invalid in (True, False, 1.5, "1797730000"):
            with self.subTest(now=invalid):
                with self.assertRaisesRegex(ValueError, "A0_A4_MANIFEST_EXPIRED_OR_NOT_YET_VALID"):
                    verify_experiment_manifest(manifest, now=invalid)

    def test_authorized_manifest_publication_requires_same_verifier(self):
        verifier = lambda *_: True
        manifest = build("A2", flags=admission(True), verifier=verifier)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            root.chmod(0o700)
            with self.assertRaisesRegex(ValueError, "A0_A4_ADMISSION_VERIFIER_REQUIRED"):
                publish_immutable_manifest(root, manifest)
            path = publish_immutable_manifest(root, manifest, verify_admission=verifier)
            self.assertTrue(path.is_file())

    def test_manifest_verifier_rejects_missing_or_coerced_admission_fields(self):
        manifest = build("A0")
        manifest["admission"].pop("license_verified")
        body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
        body["authorization_message_sha256"] = hashlib.sha256(canonical_json(_authorization_body(body))).hexdigest()
        manifest["authorization_message_sha256"] = body["authorization_message_sha256"]
        manifest["manifest_sha256"] = hashlib.sha256(canonical_json(body)).hexdigest()
        with self.assertRaisesRegex(ValueError, "A0_A4_ADMISSION_FIELDS_INVALID"):
            verify_experiment_manifest(manifest)
        malformed = build("A0")
        malformed["admission"]["dataset_admitted"] = 1
        body = {key: value for key, value in malformed.items() if key != "manifest_sha256"}
        body["authorization_message_sha256"] = hashlib.sha256(canonical_json(_authorization_body(body))).hexdigest()
        malformed["authorization_message_sha256"] = body["authorization_message_sha256"]
        malformed["manifest_sha256"] = hashlib.sha256(canonical_json(body)).hexdigest()
        with self.assertRaisesRegex(ValueError, "A0_A4_ADMISSION_FIELDS_INVALID"):
            verify_experiment_manifest(malformed)

    def test_manifest_tampering_is_detected(self):
        manifest = build("A0")
        broken = dict(manifest)
        broken["limits"] = dict(manifest["limits"], max_train_steps=999)
        with self.assertRaisesRegex(ValueError, "A0_A4_MANIFEST_HASH_MISMATCH"):
            verify_experiment_manifest(broken)

    def test_local_publication_is_owner_only_and_immutable(self):
        manifest = build("A0")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            root.chmod(0o700)
            path = publish_immutable_manifest(root, manifest)
            self.assertTrue(path.is_file())
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(publish_immutable_manifest(root, manifest), path)
            path.write_bytes(b"changed")
            path.chmod(0o600)
            with self.assertRaisesRegex(ValueError, "A0_A4_IMMUTABLE_MANIFEST_CONFLICT"):
                publish_immutable_manifest(root, manifest)

    def test_authorized_manifest_publication_rechecks_external_admission(self):
        unsigned = build("A0", flags=admission(True))
        expected_auth_sha = unsigned["authorization_message_sha256"]
        verifier = lambda auth_sha, evidence_sha, flags, stage: (
            auth_sha == expected_auth_sha
            and evidence_sha == digest("admission-evidence")
            and stage == "A0"
            and all(flags.values())
        )
        approved = build("A0", flags=admission(True), verifier=verifier)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            root.chmod(0o700)
            with self.assertRaisesRegex(ValueError, "A0_A4_ADMISSION_VERIFIER_REQUIRED"):
                publish_immutable_manifest(root, approved)
            path = publish_immutable_manifest(root, approved, verify_admission=verifier)
            self.assertTrue(path.is_file())

    def test_authorized_manifest_rejects_incomplete_admission(self):
        manifest = build("A0")
        manifest["admission"]["dataset_admitted"] = True
        manifest["authorization_message_sha256"] = hashlib.sha256(
            canonical_json(_authorization_body(manifest))
        ).hexdigest()
        manifest["execution_allowed"] = True
        manifest["training_allowed"] = True
        manifest["admission_verified"] = True
        manifest["status"] = "PREPARED"
        manifest["manifest_sha256"] = hashlib.sha256(canonical_json({
            key: value for key, value in manifest.items() if key != "manifest_sha256"
        })).hexdigest()
        with self.assertRaisesRegex(ValueError, "A0_A4_ADMISSION_INCOMPLETE"):
            verify_experiment_manifest(manifest, verify_admission=lambda *_: True)

    def test_publication_uses_atomic_final_name_and_removes_temp_alias(self):
        manifest = build("A0")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            root.chmod(0o700)
            path = publish_immutable_manifest(root, manifest)
            self.assertTrue(path.is_file())
            self.assertEqual(sorted(entry.name for entry in root.iterdir()), [path.name])
            self.assertEqual(path.stat().st_nlink, 1)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_publication_rejects_shared_directory(self):
        manifest = build("A0")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            root.chmod(0o755)
            with self.assertRaisesRegex(ValueError, "A0_A4_MANIFEST_ROOT_NOT_PRIVATE"):
                publish_immutable_manifest(root, manifest)


if __name__ == "__main__":
    unittest.main()

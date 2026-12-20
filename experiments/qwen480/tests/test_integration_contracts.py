"""Qwen-to-Vincent handoff contracts; message fixtures only, no model weights."""
import unittest

from q480.integration import (
    knowledge_transfer_gate,
    result_acceptance_gate,
    validate_checkpoint_continuity,
    validate_result_envelope,
    validate_task_envelope,
)


class QwenIntegrationContracts(unittest.TestCase):
    def task(self, **updates):
        value = {
            "task_id": "qwen-research-001",
            "request": "Review a public synthetic regression",
            "repository": "ahmednabeelshah/vincent-ai",
            "branch": "research/qwen480-readiness",
            "base_sha": "a" * 40,
            "operation": "run_bounded_offline_ci",
            "target": "offline_review",
        }
        value.update(updates)
        return value

    def result(self, **updates):
        value = {
            "task_id": "qwen-research-001",
            "status": "completed",
            "commit_sha": "b" * 40,
            "evidence": ["run:12345", "artifact:sha256"],
            "tests_passed": True,
            "independent_review": "approved",
        }
        value.update(updates)
        return value

    def identity(self):
        return {
            "model_revision": "9d90cf8fca1bf7b7acca42d3fc9ae694a2194069",
            "config_sha256": "1" * 64,
            "tokenizer_sha256": "2" * 64,
            "prompt_sha256": "3" * 64,
            "attention": "sdpa",
        }

    def test_valid_isolated_task_and_result(self):
        task = validate_task_envelope(self.task())
        result = validate_result_envelope(task, self.result())
        gate = result_acceptance_gate(task, result)
        self.assertTrue(gate["accepted"])
        self.assertFalse(gate["production_or_native_mutation"])

    def test_task_rejects_production_branch_aliases(self):
        for branch in ("main", "production", "refs/heads/main", "refs/heads/production"):
            with self.subTest(branch=branch):
                with self.assertRaises(ValueError):
                    validate_task_envelope(self.task(branch=branch))

    def test_task_rejects_unsafe_branch_syntax(self):
        for branch in ("research//branch", "../main", "research/branch ", "research/@{bad}",
                       "research/branch.lock", "research\\branch"):
            with self.subTest(branch=branch):
                with self.assertRaises(ValueError):
                    validate_task_envelope(self.task(branch=branch))

    def test_task_requires_canonical_repository_and_sha_types(self):
        for repository in ("owner/repo/extra", "../repo", "owner/../repo", "owner repo/name"):
            with self.subTest(repository=repository):
                with self.assertRaises(ValueError):
                    validate_task_envelope(self.task(repository=repository))
        with self.assertRaises(ValueError):
            validate_task_envelope(self.task(base_sha=object()))

    def test_task_operation_and_target_are_allowlisted(self):
        with self.assertRaises(ValueError):
            validate_task_envelope(self.task(operation="deploy"))
        with self.assertRaises(ValueError):
            validate_task_envelope(self.task(target="native_checkpoint"))

    def test_result_is_bound_to_exact_task_and_commit(self):
        task = self.task()
        with self.assertRaises(ValueError):
            validate_result_envelope(task, self.result(task_id="other"))
        with self.assertRaises(ValueError):
            validate_result_envelope(task, self.result(commit_sha=object()))
        with self.assertRaises(ValueError):
            validate_result_envelope(task, self.result(evidence=[""]))

    def test_result_acceptance_requires_tests_and_independent_review(self):
        task = self.task()
        self.assertFalse(result_acceptance_gate(task, self.result(tests_passed=False))["accepted"])
        self.assertFalse(result_acceptance_gate(task, self.result(independent_review="pending"))["accepted"])

    def test_knowledge_transfer_gate_is_fail_closed_for_malformed_input(self):
        for value in (None, [], "not-an-object"):
            with self.subTest(value=value):
                gate = knowledge_transfer_gate(value)
                self.assertFalse(gate["accepted"])
        accepted = knowledge_transfer_gate({
            "data_classification": "public_synthetic",
            "commit_sha": "a" * 40,
            "artifact_sha256": "b" * 64,
            "tests_passed": True,
            "human_review": "approved",
        })
        self.assertTrue(accepted["accepted"])

    def test_checkpoint_continuity_requires_exact_identity_and_valid_cursor(self):
        identity = self.identity()
        observed = dict(identity, next_layer=24, next_token_position=128)
        self.assertTrue(validate_checkpoint_continuity(identity, observed, layer_count=48)["resumable"])
        changed = dict(observed, prompt_sha256="4" * 64)
        self.assertFalse(validate_checkpoint_continuity(identity, changed, layer_count=48)["resumable"])
        self.assertFalse(validate_checkpoint_continuity(identity, dict(observed, next_layer=49), layer_count=48)["resumable"])
        self.assertFalse(validate_checkpoint_continuity(identity, dict(observed, next_token_position=True), layer_count=48)["resumable"])

    def test_checkpoint_continuity_rejects_coerced_hashes_and_bad_layer_count(self):
        class HashLike:
            def __str__(self):
                return "1" * 64
        identity = self.identity()
        observed = dict(identity, next_layer=1, next_token_position=1, config_sha256=HashLike())
        self.assertFalse(validate_checkpoint_continuity(identity, observed, layer_count=48)["resumable"])
        valid = dict(identity, next_layer=1, next_token_position=1)
        for count in (-1, True, 48.0):
            with self.subTest(layer_count=count):
                self.assertFalse(validate_checkpoint_continuity(identity, valid, layer_count=count)["resumable"])

    def test_identity_requires_nonempty_revision_and_attention(self):
        identity = self.identity()
        observed = dict(identity, next_layer=1, next_token_position=1)
        for field in ("model_revision", "attention"):
            expected = dict(identity, **{field: ""})
            actual = dict(observed, **{field: ""})
            with self.subTest(field=field):
                self.assertFalse(validate_checkpoint_continuity(expected, actual, layer_count=48)["resumable"])


if __name__ == "__main__":
    unittest.main()

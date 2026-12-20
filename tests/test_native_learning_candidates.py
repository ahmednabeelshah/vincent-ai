import unittest

import torch

from experiments.vincent_unified.native_learning_candidates import (
    causal_lm_head_metrics,
    ewc_penalty,
    gradient_conflict_matrix,
    knowledge_distillation_loss,
    pcgrad_project,
    representation_alignment_loss,
    retention_summary,
    token_efficiency,
    topk_expert_route,
)


class NativeLearningCandidates(unittest.TestCase):
    def test_gradient_conflict_matrix_detects_negative_transfer(self):
        task_a = [torch.tensor([1.0, 0.0])]
        task_b = [torch.tensor([-1.0, 1.0])]
        matrix = gradient_conflict_matrix([task_a, task_b])
        self.assertAlmostEqual(matrix[0, 0].item(), 1.0)
        self.assertLess(matrix[0, 1].item(), 0.0)
        self.assertAlmostEqual(matrix[0, 1].item(), matrix[1, 0].item())

    def test_pcgrad_projects_conflicts_and_does_not_mutate_inputs(self):
        task_a = [torch.tensor([1.0, 0.0])]
        task_b = [torch.tensor([-1.0, 1.0])]
        before_a, before_b = task_a[0].clone(), task_b[0].clone()
        result = pcgrad_project([task_a, task_b])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].shape, (2,))
        self.assertTrue(torch.isfinite(result[0]).all())
        self.assertGreater(result[0][0].item(), 0.0)
        self.assertTrue(torch.equal(task_a[0], before_a))
        self.assertTrue(torch.equal(task_b[0], before_b))

    def test_pcgrad_accepts_sparse_none_gradients(self):
        result = pcgrad_project([
            [torch.tensor([1.0, 0.0]), None],
            [torch.tensor([0.0, 1.0]), torch.tensor([2.0])],
        ])
        self.assertEqual(len(result), 2)
        self.assertEqual(result[1].shape, (1,))

    def test_pcgrad_rejects_layout_and_nonfinite_values(self):
        with self.assertRaisesRegex(ValueError, "PCGRAD_PARAMETER_LAYOUT_MISMATCH"):
            pcgrad_project([[torch.ones(2)], [torch.ones(3)]])
        with self.assertRaisesRegex(ValueError, "PCGRAD_INPUT_NONFINITE"):
            gradient_conflict_matrix([
                [torch.tensor([float("nan")])],
                [torch.ones(1)],
            ])

    def test_pcgrad_nonfinite_error_is_consistent_for_reference_and_later_gradients(self):
        cases = (
            [[torch.tensor([float("nan")])], [torch.ones(1)]],
            [[torch.ones(1)], [torch.tensor([float("nan")])]],
        )
        for operation in (gradient_conflict_matrix, pcgrad_project):
            for case_index, gradients in enumerate(cases):
                with self.subTest(operation=operation.__name__, case=case_index):
                    with self.assertRaisesRegex(ValueError, "PCGRAD_INPUT_NONFINITE"):
                        operation(gradients)

    def test_representation_alignment_is_zero_for_identical_embeddings(self):
        embedding = torch.randn(3, 8, requires_grad=True)
        teacher = embedding.detach().clone().requires_grad_(True)
        loss = representation_alignment_loss(embedding, teacher)
        self.assertLess(loss.item(), 1e-6)
        loss.backward()
        self.assertIsNotNone(embedding.grad)
        self.assertIsNone(teacher.grad)

    def test_representation_alignment_rejects_mismatched_shapes(self):
        with self.assertRaisesRegex(ValueError, "REPRESENTATION_SHAPE_MISMATCH"):
            representation_alignment_loss(torch.randn(2, 4), torch.randn(2, 5))

    def test_distillation_freezes_teacher_and_supports_supervised_loss(self):
        student = torch.randn(2, 5, 11, requires_grad=True)
        teacher = torch.randn(2, 5, 11, requires_grad=True)
        targets = torch.randint(0, 11, (2, 5))
        loss = knowledge_distillation_loss(
            student, teacher, temperature=2.0, targets=targets, supervised_weight=0.2
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(student.grad)
        self.assertIsNone(teacher.grad)

    def test_distillation_requires_targets_when_supervised_weighted(self):
        with self.assertRaisesRegex(ValueError, "DISTILLATION_TARGETS_REQUIRED"):
            knowledge_distillation_loss(
                torch.randn(2, 4), torch.randn(2, 4), supervised_weight=0.5
            )

    def test_topk_router_selects_experts_and_reports_load(self):
        outputs = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
        logits = torch.tensor([[5.0, 1.0, 0.0, -1.0], [0.0, 4.0, 2.0, 1.0]])
        routed = topk_expert_route(outputs, logits, top_k=2)
        self.assertEqual(routed["output"].shape, (2, 3))
        self.assertEqual(routed["top_indices"].shape, (2, 2))
        self.assertTrue(torch.allclose(routed["top_weights"].sum(dim=-1), torch.ones(2)))
        self.assertAlmostEqual(routed["expert_load"].sum().item(), 1.0)
        self.assertTrue(torch.isfinite(routed["load_balance_loss"]))

    def test_topk_router_rejects_bad_dimensions_and_k(self):
        with self.assertRaisesRegex(ValueError, "ROUTER_TOP_K_INVALID"):
            topk_expert_route(torch.randn(2, 3, 4), torch.randn(2, 3), top_k=4)
        with self.assertRaisesRegex(ValueError, "ROUTER_EXPERT_SHAPE_MISMATCH"):
            topk_expert_route(torch.randn(2, 3, 4), torch.randn(2, 4), top_k=2)

    def test_ewc_penalty_zero_at_reference_and_positive_after_drift(self):
        reference = {"layer.weight": torch.tensor([1.0, 2.0])}
        fisher = {"layer.weight": torch.tensor([2.0, 3.0])}
        self.assertEqual(
            ewc_penalty(reference, reference, fisher).item(), 0.0
        )
        changed = {"layer.weight": torch.tensor([2.0, 2.0])}
        self.assertGreater(ewc_penalty(changed, reference, fisher).item(), 0.0)

    def test_ewc_rejects_missing_parameters_and_negative_fisher(self):
        parameter = {"weight": torch.ones(2)}
        with self.assertRaisesRegex(ValueError, "EWC_PARAMETER_INVENTORY_MISMATCH"):
            ewc_penalty(parameter, {}, {})
        with self.assertRaisesRegex(ValueError, "EWC_FISHER_NEGATIVE"):
            ewc_penalty(
                parameter, {"weight": torch.zeros(2)},
                {"weight": torch.tensor([-1.0, 1.0])}
            )

    def test_lm_head_metrics_count_ignored_targets(self):
        logits = torch.randn(2, 4, 7, requires_grad=True)
        targets = torch.tensor([[1, 2, -100, 4], [3, -100, -100, 1]])
        metrics = causal_lm_head_metrics(logits, targets)
        self.assertEqual(metrics["valid_target_tokens"], 5)
        self.assertEqual(metrics["ignored_positions"], 3)
        self.assertTrue(torch.isfinite(metrics["perplexity"]))
        metrics["loss"].backward()
        self.assertIsNotNone(logits.grad)

    def test_lm_head_rejects_empty_target_set(self):
        with self.assertRaisesRegex(ValueError, "LM_HEAD_NO_VALID_TARGET_TOKENS"):
            causal_lm_head_metrics(torch.randn(1, 2, 3), torch.full((1, 2), -100))

    def test_retention_summary_exposes_worst_task_regression(self):
        result = retention_summary(
            {"coding": 0.8, "reasoning": 0.7},
            {"coding": 0.85, "reasoning": 0.6},
        )
        self.assertEqual(result["regressions"], ["reasoning"])
        self.assertAlmostEqual(result["worst_delta"], -0.1, places=6)

    def test_nonfinite_controls_and_incompatible_tensor_layouts_reject(self):
        with self.assertRaisesRegex(ValueError, "PCGRAD_EPS_INVALID"):
            pcgrad_project(
                [[torch.ones(1)], [torch.ones(1)]],
                eps=float("nan"),
            )
        with self.assertRaisesRegex(ValueError, "ALIGNMENT_WEIGHT_INVALID"):
            representation_alignment_loss(
                torch.randn(2, 3), torch.randn(2, 3), mse_weight=float("nan")
            )
        with self.assertRaisesRegex(ValueError, "DISTILLATION_LOGIT_LAYOUT_MISMATCH"):
            knowledge_distillation_loss(
                torch.randn(2, 3, dtype=torch.float32),
                torch.randn(2, 3, dtype=torch.float64),
            )
        with self.assertRaisesRegex(ValueError, "RETENTION_SCORE_INVALID"):
            retention_summary({"task": 0.5}, {"task": float("nan")})

    def test_lm_head_requires_int64_targets_on_logits_device(self):
        with self.assertRaisesRegex(ValueError, "LM_HEAD_TARGET_TYPE_OR_DEVICE_INVALID"):
            causal_lm_head_metrics(
                torch.randn(1, 2, 3), torch.tensor([[0, 1]], dtype=torch.int32)
            )

    def test_retention_and_efficiency_reject_incomplete_or_invalid_measurements(self):
        with self.assertRaisesRegex(ValueError, "RETENTION_TASK_INVENTORY_MISMATCH"):
            retention_summary({"a": 0.5}, {"b": 0.5})
        result = token_efficiency(valid_tokens=1200, cpu_seconds=6.0, peak_memory_bytes=4096)
        self.assertEqual(result["tokens_per_cpu_second"], 200.0)
        with self.assertRaisesRegex(ValueError, "EFFICIENCY_CPU_SECONDS_INVALID"):
            token_efficiency(valid_tokens=1200, cpu_seconds=0, peak_memory_bytes=4096)


if __name__ == "__main__":
    unittest.main()

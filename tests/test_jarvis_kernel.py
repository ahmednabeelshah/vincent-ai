import unittest
from vincent.jarvis import ActionStep, ExecutionPolicy, JarvisKernel, Plan, Risk, ToolRegistry, ToolSpec


class Accept:
    def verify(self, plan, results):
        return len(results) == len(plan.steps) and all("result" in item for item in results)


class Reject:
    def verify(self, plan, results):
        return False


class Memory:
    def __init__(self):
        self.records = []

    def append_verified(self, record):
        self.records.append(record)


class JarvisKernelTests(unittest.TestCase):
    def test_read_tool_runs_and_only_verified_receipt_is_remembered(self):
        calls, memory = [], Memory()
        registry = ToolRegistry([ToolSpec("read_doc", lambda args: calls.append(args) or {"text": "ok"},
                                          frozenset({"docs:read"}))])
        kernel = JarvisKernel(registry, ExecutionPolicy(frozenset({"docs:read"})), Accept(), memory,
                              clock=lambda: 123.0)
        plan = Plan("p1", "read a document", (ActionStep("s1", "read_doc", {"path": "a.md"}),))
        receipt = kernel.run(plan, run_id="r1")
        assert receipt.status == "COMPLETED" and receipt.verified
        assert calls == [{"path": "a.md"}]
        assert len(memory.records) == 1
        assert memory.records[0]["verified"] is True
        assert receipt.steps[0].result_sha256


    def test_write_is_denied_without_exact_external_approval(self):
        calls = []
        registry = ToolRegistry([ToolSpec("write_doc", lambda args: calls.append(args) or {"ok": True},
                                          frozenset({"docs:write"}), Risk.WRITE)])
        kernel = JarvisKernel(registry, ExecutionPolicy(frozenset({"docs:write"}), allow_writes=True), Accept())
        plan = Plan("p2", "write a document", (ActionStep("s1", "write_doc", {"path": "a"}, idempotency_key="k1"),))
        receipt = kernel.run(plan)
        assert receipt.status == "BLOCKED" and receipt.reason == "exact_plan_step_approval_required"
        assert calls == []


    def test_exact_step_approval_is_required_even_when_write_policy_is_enabled(self):
        calls = []
        registry = ToolRegistry([ToolSpec("write_doc", lambda args: calls.append(args) or {"ok": True},
                                          frozenset({"docs:write"}), Risk.WRITE)])
        policy = ExecutionPolicy(frozenset({"docs:write"}), approved_actions=frozenset({("p3", "s1")}), allow_writes=True)
        kernel = JarvisKernel(registry, policy, Accept())
        plan = Plan("p3", "write a document", (ActionStep("s1", "write_doc", {"path": "a"}, idempotency_key="k1"),))
        assert kernel.run(plan).status == "COMPLETED"
        assert calls == [{"path": "a"}]


    def test_missing_scope_blocks_before_tool_call(self):
        calls = []
        registry = ToolRegistry([ToolSpec("read_doc", lambda args: calls.append(args), frozenset({"docs:read"}))])
        kernel = JarvisKernel(registry, ExecutionPolicy(), Accept())
        receipt = kernel.run(Plan("p4", "read", (ActionStep("s1", "read_doc"),)))
        assert receipt.status == "BLOCKED" and receipt.reason == "missing_scope"
        assert calls == []


    def test_unknown_tool_and_invalid_json_arguments_fail_closed(self):
        registry = ToolRegistry([ToolSpec("noop", lambda args: {"ok": True})])
        kernel = JarvisKernel(registry, ExecutionPolicy(), Accept())
        unknown = kernel.run(Plan("p5", "x", (ActionStep("s1", "shell"),)))
        invalid = kernel.run(Plan("p6", "x", (ActionStep("s1", "noop", {"x": object()}),)))
        assert unknown.reason == "unknown_tool"
        assert invalid.reason == "invalid_arguments"


    def test_duplicate_step_ids_and_idempotency_keys_are_rejected(self):
        registry = ToolRegistry([ToolSpec("read_doc", lambda args: {"ok": True})])
        kernel = JarvisKernel(registry, ExecutionPolicy(), Accept())
        duplicate_ids = kernel.run(Plan("p7", "x", (
            ActionStep("s1", "read_doc"), ActionStep("s1", "read_doc")
        )))
        duplicate_keys = kernel.run(Plan("p8", "x", (
            ActionStep("s1", "read_doc", idempotency_key="same"),
            ActionStep("s2", "read_doc", idempotency_key="same"),
        )))
        assert duplicate_ids.reason == "duplicate_step_id"
        assert duplicate_keys.reason == "duplicate_or_invalid_idempotency_key"
        invalid_id = kernel.run(Plan("p8b", "x", (ActionStep([], "read_doc"),)))
        assert invalid_id.reason == "invalid_step_id"


    def test_non_read_actions_require_idempotency_key_and_exact_scope(self):
        registry = ToolRegistry([ToolSpec("external_post", lambda args: {"ok": True},
                                          frozenset({"network:post"}), Risk.EXTERNAL)])
        policy = ExecutionPolicy(frozenset({"network:post"}), approved_actions=frozenset({("p9", "s1")}), allow_external=True)
        kernel = JarvisKernel(registry, policy, Accept())
        receipt = kernel.run(Plan("p9", "post", (ActionStep("s1", "external_post"),)))
        assert receipt.reason == "idempotency_key_required"


    def test_protected_actions_need_separate_protected_policy(self):
        registry = ToolRegistry([ToolSpec("deploy", lambda args: {"ok": True},
                                          frozenset({"deploy"}), Risk.PROTECTED)])
        policy = ExecutionPolicy(frozenset({"deploy"}), approved_actions=frozenset({("p10", "s1")}), allow_protected=False)
        kernel = JarvisKernel(registry, policy, Accept())
        step = ActionStep("s1", "deploy", idempotency_key="deploy-once")
        assert kernel.run(Plan("p10", "deploy", (step,))).reason == "protected_policy_disabled"


    def test_unverified_results_are_never_written_to_memory(self):
        memory = Memory()
        registry = ToolRegistry([ToolSpec("read_doc", lambda args: {"answer": 42})])
        kernel = JarvisKernel(registry, ExecutionPolicy(), Reject(), memory)
        receipt = kernel.run(Plan("p11", "research", (ActionStep("s1", "read_doc"),)))
        assert receipt.status == "UNVERIFIED" and not receipt.verified
        assert memory.records == []


    def test_tool_failure_is_not_retried_implicitly(self):
        calls = []
        def fail(args):
            calls.append(args)
            raise RuntimeError("sensitive details must not enter receipts")
        registry = ToolRegistry([ToolSpec("read_doc", fail)])
        kernel = JarvisKernel(registry, ExecutionPolicy(), Accept())
        receipt = kernel.run(Plan("p12", "read", (ActionStep("s1", "read_doc"),)))
        assert receipt.status == "FAILED" and receipt.reason == "tool_error"
        assert len(calls) == 1
        assert "sensitive" not in repr(receipt)



    def test_approval_is_bound_to_plan_and_step(self):
        registry = ToolRegistry([ToolSpec("write_doc", lambda args: {"ok": True},
                                          frozenset({"docs:write"}), Risk.WRITE)])
        policy = ExecutionPolicy(frozenset({"docs:write"}),
                                 approved_actions=frozenset({("approved-plan", "s1")}),
                                 allow_writes=True)
        kernel = JarvisKernel(registry, policy, Accept())
        wrong_plan = kernel.run(Plan("other-plan", "write", (
            ActionStep("s1", "write_doc", {}, idempotency_key="k1"),
        )))
        right_plan = kernel.run(Plan("approved-plan", "write", (
            ActionStep("s1", "write_doc", {}, idempotency_key="k2"),
        )))
        assert wrong_plan.reason == "exact_plan_step_approval_required"
        assert right_plan.status == "COMPLETED"

    def test_result_sink_exposes_ephemeral_outputs_without_storing_them_in_receipt(self):
        registry = ToolRegistry([ToolSpec("read_doc", lambda args: {"body": "source text"})])
        kernel = JarvisKernel(registry, ExecutionPolicy(), Accept())
        seen = []
        receipt = kernel.run(
            Plan("p15", "read", (ActionStep("s1", "read_doc"),)),
            result_sink=lambda step, result: seen.append((step.step_id, result)),
        )
        assert receipt.status == "COMPLETED" and receipt.verified
        assert seen == [("s1", {"body": "source text"})]
        assert not hasattr(receipt, "results")

    def test_plan_and_result_budgets_are_enforced(self):
        registry = ToolRegistry([ToolSpec("read_doc", lambda args: "x" * 10, max_result_bytes=5)])
        kernel = JarvisKernel(registry, ExecutionPolicy(), Accept(), max_steps=1)
        too_many = kernel.run(Plan("p13", "x", (ActionStep("s1", "read_doc"), ActionStep("s2", "read_doc"))))
        too_large = kernel.run(Plan("p14", "x", (ActionStep("s1", "read_doc"),)))
        assert too_many.reason == "step_budget_exceeded_or_empty"
        assert too_large.reason == "result_size_limit"

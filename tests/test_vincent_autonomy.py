import json
import unittest
from unittest.mock import Mock
from urllib.error import HTTPError

from scripts import vincent_autonomy as A


def http(n):
    return HTTPError("https://example.invalid", n, "", {}, None)


def issue(*, accepted=0, total=100, state="open", hypothesis=None):
    x = {"scope":"PUBLIC_SYNTHETIC_ONLY","total":total,"accepted":accepted,
         "campaign_finished":False,"last_batch":{"first":51,"end":100,"accepted":accepted},
         "route":{"state":"PUBLIC_RESEARCH","hypothesis":hypothesis,"private_submitted":False}}
    return {"title":"Vincent public neural evolution — cumulative research evidence",
            "state":state,"body":"<!-- vincent-evolution:v3 -->\n```json\n"+json.dumps(x)+"\n```"}


class Recovery(unittest.TestCase):
    def test_transient_recovers(self):
        read = Mock(side_effect=[http(503), TimeoutError(), {"ok":True}])
        value, health = A.recovered_read(read, sleep=lambda _:None)
        self.assertEqual(value, {"ok":True})
        self.assertEqual(health, {"state":"RECOVERED","attempts":3})

    def test_transient_bounded(self):
        read = Mock(side_effect=http(503))
        with self.assertRaisesRegex(A.ReadHold, "TRANSIENT"):
            A.recovered_read(read, sleep=lambda _:None)
        self.assertEqual(read.call_count, 3)

    def test_expired_refresh_once(self):
        refresh = Mock()
        read = Mock(side_effect=[http(401), 123])
        self.assertEqual(A.recovered_read(read, refresh=refresh)[0],123)
        refresh.assert_called_once()
        read = Mock(side_effect=http(401))
        refresh.reset_mock()
        with self.assertRaisesRegex(A.ReadHold, "AUTH_REQUIRED"):
            A.recovered_read(read, refresh=refresh)
        refresh.assert_called_once()
        self.assertEqual(read.call_count,2)

    def test_permissions_not_retried(self):
        for n in (401,403,429,404):
            read = Mock(side_effect=http(n))
            with self.assertRaises(A.ReadHold):
                A.recovered_read(read)
            read.assert_called_once()

    def test_write_never_retried(self):
        api = A.RetryingGitHub("test")
        api.call = Mock(side_effect=A.C.GateError("GitHub HTTP 503"))
        with self.assertRaises(A.C.GateError):
            api.patch("/issues/8", {"body":"test"})
        api.call.assert_called_once()

    def test_fresh_broker_not_private_attestation(self):
        current=10000000
        x={"schema":1,"state":"TERMINAL","observed_at_ms":current,
           "native_parameters":617426443,"paid_compute":False,"attempts_24h":1}
        b=A.broker_state(lambda:x, current)
        self.assertEqual(b["health"],"HEALTHY")
        self.assertFalse(b["private_connection_verified"])
        self.assertEqual(A.broker_state(lambda:x,current+1000000)["health"],"STALE")
        self.assertEqual(A.broker_state(lambda:{},current)["health"],"INVALID_RECEIPT")


class Routing(unittest.TestCase):
    def test_stagnation_and_owner_pause(self):
        self.assertEqual(A.parse_proxy(issue())["state"],"STAGNANT")
        self.assertFalse(A.parse_proxy(issue())["allow_legacy_cycle"])
        self.assertFalse(A.parse_proxy(issue(state="closed"))["allow_legacy_cycle"])
        self.assertTrue(A.parse_proxy(issue(accepted=1))["allow_legacy_cycle"])
        self.assertFalse(A.parse_proxy(issue(hypothesis="new"))["allow_legacy_cycle"])

    def test_clean_run_exit_is_not_campaign_exhaustion(self):
        for accepted, state in ((0, "STAGNANT"), (1, "LEGACY_CONTINUATION")):
            doc = issue(accepted=accepted)
            doc["body"] = doc["body"].replace('"campaign_finished": false', '"campaign_finished": true')
            self.assertIn('"campaign_finished": true', doc["body"])
            self.assertEqual(A.parse_proxy(doc)["state"], state)

    def test_invalid_evidence_holds(self):
        api=Mock()
        api.get.return_value={"title":"unowned","state":"open","body":""}
        self.assertEqual(A.proxy_state(api),{"state":"EVIDENCE_HOLD","allow_legacy_cycle":False})

    def test_plan_precedence(self):
        proxy=A.parse_proxy(issue())
        native={"state":"REJECT_SCALE"}
        for health,state,expected in (
            ("AUTH_REQUIRED","UNKNOWN","OWNER_REAUTHORIZE_EXISTING_CONNECTION"),
            ("STALE","UNKNOWN","RECOVER_READS_AND_WAIT_FOR_FRESH_FEEDBACK"),
            ("HEALTHY","RUNNING_OR_UNKNOWN","RECONCILE_EXISTING_PRIVATE_RUN"),
            ("HEALTHY","QUOTA_HOLD","WAIT_FOR_FREE_PROVIDER_CAPACITY"),
            ("HEALTHY","PROVIDER_ADMISSION_HOLD","RESOLVE_PRIVATE_ADMISSION_WITH_EXISTING_AUTHORITY"),
            ("HEALTHY","TERMINAL","PREPARE_NEW_MATCHED_A10G_NATIVE_CAMPAIGN")):
            d=A.plan(proxy,{"health":health,"state":state},native,{},{"state":"HOLD"})
            self.assertEqual(d["next_action"],expected)
            self.assertFalse(d["native_submission_authorized"])
            self.assertFalse(d["promotion_authorized"])
            self.assertFalse(d["legacy_proxy_cycle"])


class ExactEvidence(unittest.TestCase):
    def test_recover_review_reject_other_source_or_actor(self):
        branch="research/example"
        c=dict(A.LANE_C)
        c["review_run"]=1
        good={"id":2,"head_sha":c["source_sha"],"head_branch":branch,"event":"push",
              "path":A.C.REVIEW,"status":"completed","conclusion":"success",
              "actor":{"login":A.C.REPO.split("/")[0]}}
        wrong_actor=dict(good,id=3,actor={"login":"untrusted"})
        wrong_source=dict(good,id=4,head_sha="0"*40)
        api=Mock()
        def get(path):
            if path.startswith("/actions/runs?"):
                return {"workflow_runs":[wrong_source,wrong_actor,good]}
            return {"/actions/runs/1":{},"/actions/runs/2":good,"/actions/runs/3":wrong_actor}[path]
        api.get.side_effect=get
        result,recovered=A.resolve_review(api,c,branch)
        self.assertTrue(recovered)
        self.assertEqual(result["review_run"],2)
        self.assertEqual(c["review_run"],1)

    def test_duplicate_milestone_not_repaired(self):
        api=Mock()
        row={"status":"HOLD","reason":"duplicate notebook content"}
        A.repair_scan_reviews(api,{"branches":[],"milestones":[row]})
        self.assertEqual(row["status"],"HOLD")
        api.get.assert_not_called()

    def test_bad_native_receipt_never_qualifies(self):
        api=Mock()
        api.file.return_value=b"{}"
        self.assertEqual(A.lane_d_evidence(api),{"state":"EVIDENCE_HOLD","approval":False})


class JarvisKernel(unittest.TestCase):
    def test_read_execution_requires_scope_and_verified_memory(self):
        from vincent.jarvis import ActionStep, ExecutionPolicy, JarvisKernel, Plan, ToolRegistry, ToolSpec

        class Evaluator:
            def verify(self, plan, results):
                return len(results) == len(plan.steps)

        class Memory:
            def __init__(self):
                self.records = []
            def append_verified(self, record):
                self.records.append(record)

        calls, memory = [], Memory()
        registry = ToolRegistry([ToolSpec(
            "read_doc", lambda args: calls.append(args) or {"ok": True},
            frozenset({"docs:read"}),
        )])
        kernel = JarvisKernel(registry, ExecutionPolicy(frozenset({"docs:read"})), Evaluator(), memory)
        receipt = kernel.run(Plan("jarvis-p1", "read", (ActionStep("step1", "read_doc", {"path": "a.md"}),)))
        self.assertEqual(receipt.status, "COMPLETED")
        self.assertTrue(receipt.verified)
        self.assertEqual(calls, [{"path": "a.md"}])
        self.assertEqual(len(memory.records), 1)

    def test_write_and_protected_actions_fail_closed_without_exact_approval(self):
        from vincent.jarvis import ActionStep, ExecutionPolicy, JarvisKernel, Plan, Risk, ToolRegistry, ToolSpec

        calls = []
        registry = ToolRegistry([
            ToolSpec("write_doc", lambda args: calls.append(args), frozenset({"docs:write"}), Risk.WRITE),
            ToolSpec("deploy", lambda args: calls.append(args), frozenset({"deploy"}), Risk.PROTECTED),
        ])
        class Evaluator:
            def verify(self, plan, results):
                return True

        policy = ExecutionPolicy(frozenset({"docs:write", "deploy"}), allow_writes=True)
        kernel = JarvisKernel(registry, policy, Evaluator())
        write = kernel.run(Plan("jarvis-p2", "write", (
            ActionStep("write1", "write_doc", {}, idempotency_key="write-once"),
        )))
        deploy = kernel.run(Plan("jarvis-p3", "deploy", (
            ActionStep("deploy1", "deploy", {}, idempotency_key="deploy-once"),
        )))
        self.assertEqual(write.reason, "exact_plan_step_approval_required")
        self.assertEqual(deploy.reason, "exact_plan_step_approval_required")
        self.assertEqual(calls, [])

    def test_unverified_results_are_not_remembered(self):
        from vincent.jarvis import ActionStep, ExecutionPolicy, JarvisKernel, Plan, ToolRegistry, ToolSpec

        class Reject:
            def verify(self, plan, results):
                return False
        class Memory:
            def __init__(self):
                self.records = []
            def append_verified(self, record):
                self.records.append(record)

        memory = Memory()
        kernel = JarvisKernel(
            ToolRegistry([ToolSpec("read_doc", lambda args: {"ok": True})]),
            ExecutionPolicy(), Reject(), memory,
        )
        receipt = kernel.run(Plan("jarvis-p4", "research", (ActionStep("step1", "read_doc"),)))
        self.assertEqual(receipt.status, "UNVERIFIED")
        self.assertFalse(receipt.verified)
        self.assertEqual(memory.records, [])


if __name__ == "__main__":
    unittest.main()

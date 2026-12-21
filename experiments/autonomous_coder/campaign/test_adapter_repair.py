"""Focused regression tests of reproduced adapter failures. No real model calls."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from experiments.autonomous_coder.campaign import benchmark as b
from vincent.autonomous_coding.context import retrieve_aider_context

class AdapterRepair(unittest.TestCase):
    def test_reproduce_invalid_read_context_and_corrected_value(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            (root/"limits.py").write_text("x=1\n")
            with self.assertRaisesRegex(ValueError,"read-only context budget"):
                retrieve_aider_context(root,"fix",["limits.py"],0)
            self.assertEqual(retrieve_aider_context(root,"fix",["limits.py"],b.READ_CONTEXT_BYTES),[])

    def test_schema_and_failed_test_then_real_protocol_repair_mocked(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            task=b.SMOKE_TASK
            repo=b.make_repo(root,task)
            verifier=root/"verify.py"; verifier.write_text(task["verify"])
            self.assertNotEqual(b.check(repo,verifier).returncode,0)
            def fake_api(endpoint,payload,timeout):
                self.assertEqual(payload["format"]["required"],["files"])
                self.assertFalse(payload["format"]["properties"]["files"]["additionalProperties"])
                self.assertIn("Independent tests failed",payload["messages"][0]["content"])
                return {"message":{"content":json.dumps({"files":{"limits.py":"def clamp_nonnegative(value):\n    return max(0,value)\n"}})},"eval_count":22,"eval_duration":1000000000}
            with patch.object(b,"api",side_effect=fake_api):
                out=b.whole_file(repo,task,verifier,"model",inject_failed_candidate=True)
            self.assertTrue(out["passed"],out)
            self.assertEqual(out["test_runs"],2)
            self.assertEqual(out["failed_independent_tests"],1)
            self.assertEqual(out["generated_tokens"],22)
            self.assertEqual(b.check(repo,verifier).returncode,0)

    def test_missing_files_is_durable_category_and_retried(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); repo=b.make_repo(root,b.SMOKE_TASK)
            verifier=root/"verify.py"; verifier.write_text(b.SMOKE_TASK["verify"])
            with patch.object(b,"api",return_value={"message":{"content":"{}"},"eval_count":1}):
                out=b.whole_file(repo,b.SMOKE_TASK,verifier,"model")
            self.assertFalse(out["passed"])
            self.assertEqual(out["contract_failures"],["missing_files","missing_files"])
            self.assertEqual(out["test_runs"],0)
            self.assertEqual(b.check(repo,verifier).returncode,1)

    def test_tool_fallback_distinct_from_native(self):
        def fake_api(endpoint,payload,timeout):
            if "tools" in payload: raise HTTPError("http://127.0.0.1",400,"unsupported",None,None)
            self.assertEqual(payload["format"]["required"],["name","arguments"])
            return {"message":{"content":'{"name":"lookup_status","arguments":{"task_id":"receipt-17"}}'},"eval_count":12}
        with patch.object(b,"api",side_effect=fake_api):
            out=b.tool_probe("model")
        self.assertTrue(out["passed"])
        self.assertFalse(out["native_passed"])
        self.assertEqual(out["native_http_status"],400)
        self.assertTrue(out["structured_passed"])
        self.assertEqual(out["verified_tool_result"]["status"],"held")

    def test_failed_independent_verification_persists_sanitized_receipt(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            task=b.SMOKE_TASK
            repo=b.make_repo(root,task)
            verifier=root/"verify.py"; verifier.write_text(task["verify"])
            invalid={"message":{"content":json.dumps({"files":{"limits.py":"def clamp_nonnegative(value):\\n    return value + 1\\n"}})}}
            with patch.object(b,"api",return_value=invalid):
                out=b.whole_file(repo,task,verifier,"model")
            self.assertFalse(out["passed"])
            self.assertEqual(out["failure_category"],"independent_test_failure",out)
            self.assertTrue(any(x.get("failure_category")=="independent_test_failure" for x in out["diagnostics"]))
            signatures=[sig for x in out["diagnostics"] for sig in x.get("failure_signatures",[])]
            self.assertIn({"exception":"AssertionError"},signatures)
            self.assertNotIn("value + 1",json.dumps(out["diagnostics"]))

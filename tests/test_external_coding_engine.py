"""Offline contract tests for Vincent's Databricks external coding lane."""
from __future__ import annotations
import json, os, subprocess, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from vincent.external_coding.client import (
    UNITY_GATEWAY_BASE_URL, MODEL_REGISTRY, SUPPLEMENTARY_MODELS, DatabricksClient,
    ModelResponse, ModelUnavailableError, QuotaExceededError, TemporaryProviderUnavailableError,
    ContextWindowError, CodingEngineError, EmptyModelResponse, ProviderError,
)
from vincent.external_coding.pipeline import (
    ExternalCodingPipeline, extract_unified_diff, make_fingerprint, pack_context,
    split_source_file, validate_context_paths, validate_editable_paths, validate_patch,
    PatchValidationError, normalize_unified_diff_hunks,
)
from vincent.external_coding.sandbox import run_isolated_tests, validate_python_source, _benchmark_measurement
from vincent.external_coding.diagnostics import classify_error
from vincent.external_coding.worker import _validate_task_id, _validate_target_branch, _load_repair_feedback, command_claim, command_commit, command_record, command_propose, command_test, command_inspect

def owner_authorization(task_id):
    return {
        "owner_authorized": True,
        "authorized_task_id": task_id,
        "billing_status": "UNVERIFIED",
        "cost_risk_accepted": True,
        "maximum_live_cycles": 1,
    }


def make_diff(old, new, path="src/sample.py"):
    return (f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n"
            "@@ -1 +1 @@\n" + f"-{old}\n+{new}\n")

class FakeResponse:
    def __init__(self, value): self.value=json.dumps(value).encode()
    def __enter__(self): return self
    def __exit__(self,*_): return None
    def read(self): return self.value

class ClientContracts(unittest.TestCase):
    def test_registry_preserves_unity_gateway_model_ids(self):
        self.assertEqual(UNITY_GATEWAY_BASE_URL,"https://dbc-4f65fcb3-c7e8.cloud.databricks.com/ai-gateway/mlflow/v1")
        self.assertEqual(MODEL_REGISTRY["coding"],"system.ai.qwen35-122b-a10b")
        self.assertEqual(MODEL_REGISTRY["reasoning"],"system.ai.gpt-oss-120b")
        self.assertEqual(MODEL_REGISTRY["debugging"],"system.ai.qwen3-next-80b-a3b-instruct")
        self.assertEqual(MODEL_REGISTRY["verification"],"system.ai.llama-4-maverick")
        self.assertIn("system.ai.gpt-oss-20b",SUPPLEMENTARY_MODELS)
        self.assertIn("system.ai.gemma-3-12b",SUPPLEMENTARY_MODELS)
        self.assertIn("system.ai.grok-4-6",SUPPLEMENTARY_MODELS)
        self.assertIn("system.ai.amazon-ergo-1-0",SUPPLEMENTARY_MODELS)
        self.assertNotIn("system.ai.meta-llama-3-3-70b-instruct",SUPPLEMENTARY_MODELS)

    def test_missing_secret_fails_closed(self):
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaises(CodingEngineError):
                DatabricksClient().__enter__()

    def test_length_continuation_has_no_client_token_cap(self):
        replies=[
            {"choices":[{"message":{"content":"part one"},"finish_reason":"length"}],"usage":{"prompt_tokens":10,"completion_tokens":20}},
            {"choices":[{"message":{"content":"part two"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":7}},
        ]
        requests=[]
        def fake(request,timeout):
            requests.append(json.loads(request.data.decode()))
            return FakeResponse(replies.pop(0))
        with patch("urllib.request.urlopen",side_effect=fake):
            with DatabricksClient(token="unit-test-token") as client:
                result=client.complete("system.ai.qwen35-122b-a10b",[
                    {"role":"system","content":"system"},{"role":"user","content":"task"}])
        self.assertEqual(result.text,"part one\npart two")
        self.assertEqual(result.requests,2)
        self.assertEqual(result.total_tokens,42)
        self.assertEqual(len(client.request_diagnostics),2)
        self.assertEqual(client.request_diagnostics[0]["completion_status"],"CONTINUATION_REQUIRED")
        self.assertEqual(client.request_diagnostics[1]["completion_status"],"COMPLETED")
        self.assertEqual(sum(x["input_tokens"] for x in client.request_diagnostics),15)
        self.assertEqual(sum(x["output_tokens"] for x in client.request_diagnostics),27)
        self.assertTrue(all("max_tokens" not in p and "max_completion_tokens" not in p for p in requests))

    def test_reasoning_only_is_not_returned(self):
        replies=[
            {"choices":[{"message":{"content":None,"reasoning_content":"private reasoning"},"finish_reason":"stop"}]},
            {"choices":[{"message":{"content":"FINAL"},"finish_reason":"stop"}]},
        ]
        requests=[]
        def fake(request,timeout):
            requests.append(json.loads(request.data.decode()))
            return FakeResponse(replies.pop(0))
        with patch("urllib.request.urlopen",side_effect=fake):
            with DatabricksClient(token="unit-test-token") as client:
                result=client.complete("system.ai.qwen35-122b-a10b",[
                    {"role":"system","content":"system"},{"role":"user","content":"task"}])
        self.assertEqual(result.text,"FINAL")
        self.assertNotIn("private reasoning",json.dumps(requests))

    def test_multimodal_text_content_shape(self):
        response={"choices":[{"message":{"content":[{"type":"text","text":"A"},{"type":"output_text","text":"B"}]},"finish_reason":"stop"}]}
        with patch("urllib.request.urlopen",return_value=FakeResponse(response)):
            with DatabricksClient(token="unit-test-token") as client:
                result=client.complete("system.ai.llama-4-maverick",[
                    {"role":"system","content":"s"},{"role":"user","content":"u"}])
        self.assertEqual(result.text,"A\nB")

    def test_context_overflow_does_not_call_provider(self):
        with patch("urllib.request.urlopen") as network:
            with DatabricksClient(token="unit-test-token") as client:
                with self.assertRaises(ContextWindowError):
                    client.complete("system.ai.gpt-oss-120b",[
                        {"role":"system","content":"s"},{"role":"user","content":"x"*400000}])
            network.assert_not_called()

    def test_quota_error_never_falls_back(self):
        client=DatabricksClient(token="unit-test-token")
        with patch.object(client,"complete",side_effect=QuotaExceededError("rate limited",429,"QUOTA_OR_RATE_LIMIT")) as call:
            with self.assertRaises(QuotaExceededError):
                client.complete_role("reasoning",[{"role":"system","content":"s"},{"role":"user","content":"u"}])
        self.assertEqual(call.call_count,1)

    def test_404_model_unavailable_uses_only_registered_fallback(self):
        client=DatabricksClient(token="unit-test-token")
        with patch.object(client,"complete",side_effect=[
            ModelUnavailableError("unknown model",404,"MODEL_NOT_FOUND"),
            ModelResponse("system.ai.gpt-oss-20b","analysis"),
        ]) as call:
            result=client.complete_role("reasoning",[{"role":"system","content":"s"},{"role":"user","content":"u"}])
        self.assertEqual(result.model,"system.ai.gpt-oss-20b")
        self.assertEqual(call.call_count,2)

class TargetBranchContracts(unittest.TestCase):
    def test_only_owner_approved_target_branches_are_accepted(self):
        self.assertEqual(_validate_target_branch("main"), "main")
        self.assertEqual(_validate_target_branch("research/cpu-inference-fpoc-20261224"),
                         "research/cpu-inference-fpoc-20261224")
        for value in ("master", "release", "research/other", "../main", "", None):
            with self.subTest(value=value):
                with self.assertRaises(CodingEngineError):
                    _validate_target_branch(value)


class PatchContextContracts(unittest.TestCase):
    def test_task_claim_uses_one_recoverable_lease(self):
        with tempfile.TemporaryDirectory() as tmp:
            state=Path(tmp)
            (state/"queue.json").write_text(json.dumps({"schema_version":1,"tasks":[{
                "task_id":"claim-001","task":"test","status":"QUEUED","owner_authorization":owner_authorization("claim-001")}]}))
            (state/"journal.json").write_text(json.dumps({"schema_version":1,"entries":{},"active":None}))
            args=type("Args",(),{"state_dir":str(state),"run_id":"run-one","lease_seconds":900})()
            command_claim(args)
            journal=json.loads((state/"journal.json").read_text())
            self.assertEqual(journal["active"]["task_id"],"claim-001")
            self.assertEqual(journal["active"]["run_id"],"run-one")
            args.run_id="run-two"
            with self.assertRaises(CodingEngineError): command_claim(args)

    def test_passing_candidate_waits_for_human_review_and_is_not_reclaimed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); state=root/"state"; state.mkdir()
            candidate_dir=root/"candidate"; candidate_dir.mkdir()
            task={"task_id":"review-001","task":"Public test task","status":"QUEUED",
                  "editable_paths":["src/sample.py"],"test_command":["python3","-m","pytest"]}
            (state/"queue.json").write_text(json.dumps({"schema_version":1,"tasks":[task]}))
            (state/"journal.json").write_text(json.dumps({"schema_version":1,"entries":{},
                "active":{"task_id":"review-001","run_id":"run-1","expires_at":9999999999}}))
            candidate={"task_id":"review-001","fingerprint":"f"*64,"patch_sha256":"a"*64,
                       "base_sha":"b"*40,"models":{"coding":"qwen"},"usage":{}}
            (candidate_dir/"candidate.json").write_text(json.dumps(candidate))
            (candidate_dir/"candidate.patch").write_text("diff --git a/src/sample.py b/src/sample.py\n")
            test_path=root/"test-result.json"
            test_path.write_text(json.dumps({"passed":True,"task_id":"review-001",
                "fingerprint":"f"*64,"patch_sha256":"a"*64,"base_sha":"b"*40,
                "test":{"wall_seconds":1.0,"cpu_seconds":0.5,"peak_child_rss_bytes":1024},
                "benchmark":None}))
            published_path=root/"published.json"
            published_path.write_text(json.dumps({"status":"TESTED_CANDIDATE_PUSHED",
                "task_id":"review-001","fingerprint":"f"*64,"patch_sha256":"a"*64,
                "base_sha":"b"*40,"commit_sha":"c"*40,"branch":"research/databricks-candidate-review"}))
            args=type("Args",(),{"state_dir":str(state),"task_id":"review-001","run_id":"run-1",
                "candidate_dir":str(candidate_dir),"test_result":str(test_path),
                "published":str(published_path),"failure":None})()
            from contextlib import redirect_stdout
            from io import StringIO
            with redirect_stdout(StringIO()):
                command_record(args)
            queue=json.loads((state/"queue.json").read_text())
            journal=json.loads((state/"journal.json").read_text())
            self.assertEqual(queue["tasks"][0]["status"],"AWAITING_HUMAN_REVIEW")
            self.assertEqual(journal["entries"]["f"*64]["status"],"AWAITING_HUMAN_REVIEW")
            self.assertIsNone(journal["active"])
            # The owner must explicitly accept/reject; the task is never silently re-claimed.
            claim_args=type("Args",(),{"state_dir":str(state),"run_id":"run-2","lease_seconds":900})()
            with redirect_stdout(StringIO()):
                command_claim(claim_args)
            self.assertIsNone(json.loads((state/"journal.json").read_text())["active"])

    def test_task_ids_are_safe_for_state_filenames(self):
        self.assertEqual(_validate_task_id("repair-001_v2"), "repair-001_v2")
        for value in ("../escape", "a/b", "", ".hidden", "x" * 65):
            with self.subTest(value=value):
                with self.assertRaises(CodingEngineError): _validate_task_id(value)

    def test_extract_diff_from_markdown_fence(self):
        fence=chr(96)*3
        raw="Explanation\n"+fence+"diff\n"+make_diff("a=1","a=2")+fence+"\n"
        self.assertTrue(extract_unified_diff(raw).startswith("diff --git"))

    def test_patch_allowlist_and_protected_paths(self):
        patch=make_diff("a=1","a=2")
        self.assertEqual(validate_patch(patch,["src/sample.py"]),["src/sample.py"])
        with self.assertRaises(CodingEngineError): validate_patch(patch,["src/other.py"])
        for path in ("AGENTS.md","HANDOFF.md",".github/workflows/ci.yml",
                     "vincent/frontier_autonomy/runner.py","vincent/external_coding/client.py",
                     "experiments/v9b_private/run.py","ckpt_frontier/bank.bin",
                     "tests/test_core.py","../escape.py",".env","keys/service.pem"):
            with self.subTest(path=path):
                with self.assertRaises(CodingEngineError): validate_editable_paths([path])

    def test_patch_rejects_truncated_or_overlong_hunk_bodies(self):
        malformed = (
            "diff --git a/src/new.py b/src/new.py\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/src/new.py\n"
            "@@ -0,0 +1,1 @@\n"
            "+first\n"
            "+unaccounted trailing source\n"
        )
        normalized, corrections = normalize_unified_diff_hunks(malformed)
        self.assertEqual(corrections, 1)
        self.assertIn("@@ -0,0 +1,2 @@", normalized)
        self.assertEqual(validate_patch(normalized, ["src/new.py"]), ["src/new.py"])

    def test_protected_native_context_is_never_sent_to_external_inference(self):
        self.assertEqual(validate_context_paths(["src/module.py"]), ["src/module.py"])
        for path in ("ckpt_frontier/bank.bin", "frontier_state/memory.json",
                     ".github/workflows/ci.yml", "vincent/frontier_autonomy/runner.py",
                     "vincent/external_coding/client.py", "experiments/v9b_private/bank.bin"):
            with self.subTest(path=path):
                with self.assertRaises(CodingEngineError): validate_context_paths([path])

    def test_benchmark_parser_requires_measured_work_and_time(self):
        valid={"passed":True,"stdout_tail":'{"operations":100,"elapsed_seconds":2.0}'}
        measurement=_benchmark_measurement(valid)
        self.assertTrue(measurement["valid"])
        self.assertEqual(measurement["throughput_per_second"],50.0)
        invalid={"passed":True,"stdout_tail":"benchmark completed"}
        self.assertFalse(_benchmark_measurement(invalid)["valid"])

    def test_binary_and_symlink_patches_rejected(self):
        with self.assertRaises(CodingEngineError):
            validate_patch("diff --git a/x b/x\nnew file mode 120000\n",["x"])
        with self.assertRaises(CodingEngineError): validate_patch("GIT binary patch\n",["x"])

    def test_long_source_context_chunking_preserves_content(self):
        source="\n".join(f"line-{i}" for i in range(1500))
        chunks=split_source_file("src/sample.py",source,max_tokens=128)
        self.assertGreater(len(chunks),1)
        self.assertEqual([line for item in chunks for line in item.text.splitlines()],source.splitlines())
        batches=pack_context(chunks,max_tokens=140)
        self.assertGreater(len(batches),1)

    def test_fingerprint_deterministic_and_context_sensitive(self):
        args=("task","a"*40,["src/sample.py"],{"src/sample.py":"a"*64},["python","-m","pytest"])
        self.assertEqual(make_fingerprint(*args),make_fingerprint(*args))
        self.assertNotEqual(make_fingerprint(*args),
            make_fingerprint("task","a"*40,["src/sample.py"],{"src/sample.py":"b"*64},["python","-m","pytest"]))

class PipelineContracts(unittest.TestCase):
    class Dummy:
        def __init__(self,reviews): self.reviews=list(reviews); self.code_calls=0
        def complete_role(self,role,messages,deadline=None):
            if role=="reasoning": return ModelResponse("system.ai.gpt-oss-120b","analysis",3,4,1)
            if role=="coding":
                self.code_calls+=1
                return ModelResponse("system.ai.qwen35-122b-a10b",
                    make_diff("x = 1","x = 2" if self.code_calls==1 else "x = 3"),5,6,1)
            if role=="verification":
                return ModelResponse("system.ai.llama-4-maverick",self.reviews.pop(0),2,3,1)
            raise AssertionError(role)
    def test_candidate_is_reviewed_but_not_executed(self):
        dummy=self.Dummy(['{"verdict":"PASS","findings":[],"corrections":[]}'])
        result=ExternalCodingPipeline(dummy).propose(task_id="t",task="Change value",context="x = 1",
            base_sha="a"*40,editable_paths=["src/sample.py"],fingerprint="b"*64)
        self.assertEqual(result.status,"AWAITING_ISOLATED_TEST")
        self.assertEqual(result.changed_paths,["src/sample.py"])
        self.assertEqual(dummy.code_calls,1)
    def test_review_fail_causes_qwen_self_correction(self):
        dummy=self.Dummy(['{"verdict":"FAIL","findings":["wrong"],"corrections":["use 3"]}',
                          '{"verdict":"PASS","findings":[],"corrections":[]}'])
        result=ExternalCodingPipeline(dummy).propose(task_id="t",task="Change value",context="x = 1",
            base_sha="a"*40,editable_paths=["src/sample.py"],fingerprint="c"*64)
        self.assertEqual(dummy.code_calls,2)
        self.assertIn("+x = 3",result.patch)

class SandboxContracts(unittest.TestCase):
    def create_repo(self,root):
        subprocess.run(["git","init","-q"],cwd=root,check=True)
        subprocess.run(["git","config","user.email","test@example.invalid"],cwd=root,check=True)
        subprocess.run(["git","config","user.name","Test"],cwd=root,check=True)
        (root/"src").mkdir(); (root/"tests").mkdir()
        (root/"src"/"__init__.py").write_text("")
        (root/"src"/"calc.py").write_text("def add(a, b):\n    return a - b\n")
        (root/"tests"/"test_calc.py").write_text(
            "import os\nimport unittest\nfrom src.calc import add\n"
            "class T(unittest.TestCase):\n"
            " def test_add(self): self.assertEqual(add(2, 3), 5)\n"
            " def test_secret_absent(self): self.assertNotIn('DATABRICKS_TOKEN', os.environ)\n")
        (root/"benchmarks").mkdir()
        (root/"benchmarks"/"bench.py").write_text(
            "import json, time, unittest\nfrom src.calc import add\n"
            "start=time.perf_counter()\n"
            "operations=1000\n"
            "for i in range(operations): add(i, i)\n"
            "elapsed=time.perf_counter()-start\n"
            "print(json.dumps({'operations': operations, 'elapsed_seconds': elapsed}))\n"
            "class B(unittest.TestCase):\n"
            " def test_benchmark(self): self.assertTrue(True)\n")
        subprocess.run(["git","add","."],cwd=root,check=True)
        subprocess.run(["git","commit","-qm","base"],cwd=root,check=True)
        return subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip()

    def test_baseline_and_candidate_benchmark_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); base=self.create_repo(root)
            patch=("diff --git a/src/calc.py b/src/calc.py\n--- a/src/calc.py\n+++ b/src/calc.py\n"
                   "@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a + b\n")
            result=run_isolated_tests(root,patch,editable_paths=["src/calc.py"],base_sha=base,
                test_command=[sys.executable,"-m","unittest","discover","-s","tests","-p","test_calc.py"],
                benchmark_command=[sys.executable,"-m","unittest","discover","-s","benchmarks","-p","bench.py"],
                timeout_seconds=90,max_ram_mb=2048)
            self.assertTrue(result["passed"],result)
            comparison=result["benchmark"]["comparison"]
            self.assertIsNotNone(comparison["speedup_ratio"])
            self.assertIsNotNone(comparison["throughput_change_percent"])
            self.assertTrue(result["benchmark"]["baseline"]["measurement"]["valid"])
            self.assertTrue(result["benchmark"]["candidate"]["measurement"]["valid"])

    def test_writer_publishes_new_files_only_to_an_isolated_branch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); repo=root/"repo"; repo.mkdir()
            base=self.create_repo(repo)
            subprocess.run(["git","branch","-M","main"],cwd=repo,check=True)
            remote=root/"remote.git"
            subprocess.run(["git","init","--bare","-q",str(remote)],check=True)
            subprocess.run(["git","remote","add","origin",str(remote)],cwd=repo,check=True)
            subprocess.run(["git","push","-q","-u","origin","main"],cwd=repo,check=True)
            patch=("diff --git a/src/new_module.py b/src/new_module.py\n"
                   "new file mode 100644\n--- /dev/null\n+++ b/src/new_module.py\n"
                   "@@ -0,0 +1 @@\n+VALUE = 7\n")
            digest=__import__("hashlib").sha256(patch.encode()).hexdigest()
            candidate_dir=root/"candidate"; candidate_dir.mkdir()
            (candidate_dir/"candidate.patch").write_text(patch)
            (candidate_dir/"candidate.json").write_text(json.dumps({
                "task_id":"new-file-001","base_sha":base,"fingerprint":"f"*64,
                "status":"AWAITING_ISOLATED_TEST","review_verdict":"PASS",
                "patch_sha256":digest,"editable_paths":["src/new_module.py"],
                "changed_paths":["src/new_module.py"]
            }))
            result_file=root/"test-result.json"
            result_file.write_text(json.dumps({"passed":True,"task_id":"new-file-001",
                "base_sha":base,"fingerprint":"f"*64,"patch_sha256":digest,
                "changed_paths":["src/new_module.py"]}))
            output=root/"published.json"
            args=type("Args",(),{"repo":str(repo),"candidate_dir":str(candidate_dir),
                "test_result":str(result_file),"output":str(output)})()
            from contextlib import redirect_stdout
            from io import StringIO
            with redirect_stdout(StringIO()): command_commit(args)
            published=json.loads(output.read_text())
            self.assertEqual(published["status"],"TESTED_CANDIDATE_PUSHED")
            self.assertTrue(published["branch"].startswith("research/databricks-candidate-new-file-001-"))
            files=subprocess.check_output(["git","--git-dir",str(remote),"ls-tree","-r","--name-only",published["branch"]],text=True).splitlines()
            self.assertIn("src/new_module.py",files)
            self.assertNotIn("candidate/candidate.json",files)
            self.assertNotIn("test-result.json",files)
            self.assertNotIn("published.json",files)

    def test_ast_security_validation(self):
        with self.assertRaises(CodingEngineError): validate_python_source("import socket\n","bad.py")
        with self.assertRaises(CodingEngineError): validate_python_source("x=eval('1')\n","bad.py")

    def test_isolated_cpu_tests_receive_no_provider_or_github_token(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); base=self.create_repo(root)
            patch=("diff --git a/src/calc.py b/src/calc.py\n--- a/src/calc.py\n+++ b/src/calc.py\n"
                   "@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a + b\n")
            with patch_env({"DATABRICKS_TOKEN":"must-not-leak","GITHUB_TOKEN":"must-not-leak"}):
                result=run_isolated_tests(root,patch,editable_paths=["src/calc.py"],base_sha=base,
                    test_command=[sys.executable,"-m","unittest","discover","-s","tests","-p","test_calc.py"],
                    timeout_seconds=60,max_ram_mb=2048)
            self.assertTrue(result["passed"],result)
            self.assertFalse(result["runner"]["credentials_present_in_child_env"])
            self.assertEqual(result["changed_paths"],["src/calc.py"])
            self.assertTrue(subprocess.check_output(["git","status","--porcelain"],cwd=root,text=True).strip())

class patch_env:
    """Small context manager for temporarily setting environment keys."""
    def __init__(self,values): self.values=values; self.previous={}
    def __enter__(self):
        for k,v in self.values.items(): self.previous[k]=os.environ.get(k); os.environ[k]=v
    def __exit__(self,*_):
        for k,v in self.previous.items():
            if v is None: os.environ.pop(k,None)
            else: os.environ[k]=v

if __name__=="__main__":
    unittest.main()


class StageDiagnosticContracts(unittest.TestCase):
    def test_malformed_response_category(self):
        import json
        self.assertEqual(classify_error(json.JSONDecodeError("bad", "{", 0), "generation"), "MODEL_RESPONSE")

    def test_empty_output_category(self):
        self.assertEqual(classify_error(EmptyModelResponse("private output omitted"), "generation"), "MODEL_RESPONSE")

    def test_quota_category_is_terminal(self):
        self.assertEqual(classify_error(QuotaExceededError("quota", 429, "QUOTA_OR_RATE_LIMIT"), "generation"), "QUOTA")

    def test_timeout_and_transport_category(self):
        self.assertEqual(classify_error(ProviderError("timeout", code="TRANSPORT_ERROR"), "generation"), "TRANSPORT")

    def test_invalid_diff_category(self):
        self.assertEqual(classify_error(CodingEngineError("invalid patch"), "patch_validation"), "PATCH_VALIDATION")

    def test_review_failure_category(self):
        self.assertEqual(classify_error(CodingEngineError("review inconclusive"), "review_verdict"), "REVIEW")

    def test_safe_record_has_no_prompt_or_reasoning_fields(self):
        from vincent.external_coding.diagnostics import safe_request_record
        value=safe_request_record(stage="review",model="system.ai.llama-4-maverick",
            http_status=200,input_tokens=12,output_tokens=3,completion_status="COMPLETED")
        self.assertEqual(set(value),{"stage","model","http_status","input_tokens","output_tokens",
                                     "completion_status","error_category"})
        self.assertNotIn("prompt",json.dumps(value).lower())
        self.assertNotIn("reasoning",json.dumps(value).lower())

class ProviderFailureReceiptContracts(unittest.TestCase):
    def test_malformed_json_response_records_model_and_http_status(self):
        class RawResponse(FakeResponse):
            def __init__(self): self.value=b"{"
        with patch("urllib.request.urlopen",return_value=RawResponse()):
            with DatabricksClient(token="unit-test-token") as client:
                with self.assertRaises(ValueError):
                    client.complete("system.ai.gpt-oss-120b",[
                        {"role":"system","content":"s"},{"role":"user","content":"u"}])
        self.assertEqual(client.request_diagnostics[0]["model"],"system.ai.gpt-oss-120b")
        self.assertEqual(client.request_diagnostics[0]["http_status"],200)
        self.assertEqual(client.request_diagnostics[0]["error_category"],"MODEL_RESPONSE")

    def test_empty_provider_output_records_failed_completion(self):
        response={"choices":[{"message":{"content":""},"finish_reason":"stop"}],
                  "usage":{"prompt_tokens":4,"completion_tokens":0}}
        with patch("urllib.request.urlopen",return_value=FakeResponse(response)):
            with DatabricksClient(token="unit-test-token") as client:
                with self.assertRaises(EmptyModelResponse):
                    client.complete("system.ai.gpt-oss-120b",[
                        {"role":"system","content":"s"},{"role":"user","content":"u"}])
        self.assertEqual(client.request_diagnostics[0]["completion_status"],"FAILED")
        self.assertEqual(client.request_diagnostics[0]["error_category"],"MODEL_RESPONSE")

    def test_timeout_records_transport_without_model_fallback(self):
        with patch("urllib.request.urlopen",side_effect=TimeoutError("network timeout")):
            with DatabricksClient(token="unit-test-token") as client:
                with self.assertRaises(ProviderError):
                    client.complete_role("reasoning",[
                        {"role":"system","content":"s"},{"role":"user","content":"u"}])
        self.assertEqual(len(client.request_diagnostics),1)
        self.assertEqual(client.request_diagnostics[0]["completion_status"],"FAILED")
        self.assertEqual(client.request_diagnostics[0]["error_category"],"TRANSPORT")

    def test_http_429_records_quota_and_does_not_fallback(self):
        import io, urllib.error
        error=urllib.error.HTTPError("https://unit.invalid",429,"rate limited",{},
                                     io.BytesIO(b'{"error":{"code":"QUOTA_EXCEEDED","message":"quota"}}'))
        with patch("urllib.request.urlopen",side_effect=error):
            with DatabricksClient(token="unit-test-token") as client:
                with self.assertRaises(QuotaExceededError):
                    client.complete_role("reasoning",[
                        {"role":"system","content":"s"},{"role":"user","content":"u"}])
        self.assertEqual(len(client.request_diagnostics),1)
        self.assertEqual(client.request_diagnostics[0]["http_status"],429)
        self.assertEqual(client.request_diagnostics[0]["error_category"],"QUOTA")



class RetryFeedbackContracts(unittest.TestCase):
    def test_queued_initial_retry_does_not_require_or_reuse_repair_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            pending = state / "pending"
            pending.mkdir()
            (pending / "initial-001.json").write_text(json.dumps({"test_feedback": "stale feedback"}))
            (pending / "initial-001.patch").write_text("stale patch")
            self.assertEqual(_load_repair_feedback(state, {
                "task_id": "initial-001", "status": "QUEUED"
            }), ("", ""))

    def test_repair_pending_requires_both_durable_cpu_feedback_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            with self.assertRaisesRegex(CodingEngineError, "durable CPU-test feedback JSON and patch"):
                _load_repair_feedback(state, {"task_id": "repair-001", "status": "REPAIR_PENDING"})
            pending = state / "pending"
            pending.mkdir()
            (pending / "repair-001.json").write_text(json.dumps({"test_feedback": "CPU test failed"}))
            with self.assertRaisesRegex(CodingEngineError, "durable CPU-test feedback JSON and patch"):
                _load_repair_feedback(state, {"task_id": "repair-001", "status": "REPAIR_PENDING"})
            (pending / "repair-001.patch").write_text("diff --git a/x b/x\n")
            self.assertEqual(_load_repair_feedback(state, {
                "task_id": "repair-001", "status": "REPAIR_PENDING"
            }), ("diff --git a/x b/x\n", "CPU test failed"))

    def test_repair_pending_rejects_empty_or_malformed_feedback(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            pending = state / "pending"
            pending.mkdir()
            (pending / "repair-002.json").write_text(json.dumps({"test_feedback": "  "}))
            (pending / "repair-002.patch").write_text("valid-looking patch")
            with self.assertRaisesRegex(CodingEngineError, "non-empty CPU-test feedback and patch"):
                _load_repair_feedback(state, {"task_id": "repair-002", "status": "REPAIR_PENDING"})



class QuotaAwareProviderContracts(unittest.TestCase):
    def test_http_429_preserves_retry_after_without_model_fallback(self):
        import io, urllib.error, time
        retry_seconds = 7200
        error = urllib.error.HTTPError(
            "https://unit.invalid", 429, "quota", {"Retry-After": str(retry_seconds)},
            io.BytesIO(b'{"error":{"code":"RESOURCE_EXHAUSTED","message":"quota"}}')
        )
        before = time.time()
        with patch("urllib.request.urlopen", side_effect=error):
            with DatabricksClient(token="unit-test-token") as client:
                with self.assertRaises(QuotaExceededError) as caught:
                    client.complete_role("reasoning", [
                        {"role": "system", "content": "s"}, {"role": "user", "content": "u"}
                    ])
        self.assertEqual(caught.exception.retry_after_seconds, retry_seconds)
        self.assertTrue(caught.exception.retry_eligible)
        self.assertGreaterEqual(caught.exception.retry_at_epoch, before + retry_seconds - 2)
        self.assertEqual(len(client.request_diagnostics), 1)
        self.assertEqual(client.request_diagnostics[0]["http_status"], 429)

    def test_http_503_preserves_retry_info_and_does_not_fallback(self):
        import io, urllib.error
        error = urllib.error.HTTPError(
            "https://unit.invalid", 503, "temporarily unavailable", {"Retry-After": "75"},
            io.BytesIO(b'{"error":{"code":"TEMPORARILY_UNAVAILABLE","message":"retry later"}}')
        )
        with patch("urllib.request.urlopen", side_effect=error):
            with DatabricksClient(token="unit-test-token") as client:
                with self.assertRaises(TemporaryProviderUnavailableError) as caught:
                    client.complete_role("coding", [
                        {"role": "system", "content": "s"}, {"role": "user", "content": "u"}
                    ])
        self.assertEqual(caught.exception.retry_after_seconds, 75)
        self.assertEqual(client.request_diagnostics[0]["error_category"], "TEMPORARY_UNAVAILABLE")
        self.assertEqual(len(client.request_diagnostics), 1)

    def test_resource_exhausted_without_reset_is_not_automatically_retryable(self):
        import io, urllib.error
        error = urllib.error.HTTPError(
            "https://unit.invalid", 429, "quota exhausted", {},
            io.BytesIO(b'{"error_code":"RESOURCE_EXHAUSTED","message":"quota exhausted"}')
        )
        with patch("urllib.request.urlopen", side_effect=error):
            with DatabricksClient(token="unit-test-token") as client:
                with self.assertRaises(QuotaExceededError) as caught:
                    client.complete_role("reasoning", [
                        {"role": "system", "content": "s"}, {"role": "user", "content": "u"}
                    ])
        self.assertFalse(caught.exception.retry_eligible)
        self.assertIsNone(caught.exception.retry_at_epoch)
        self.assertEqual(len(client.request_diagnostics), 1)

    def test_generic_http_429_too_many_requests_uses_bounded_backoff(self):
        import io, urllib.error
        error = urllib.error.HTTPError(
            "https://unit.invalid", 429, "Too Many Requests", {},
            io.BytesIO(b'{"error":{"code":"TOO_MANY_REQUESTS","message":"Too Many Requests"}}')
        )
        with patch("urllib.request.urlopen", side_effect=error):
            with DatabricksClient(token="unit-test-token") as client:
                with self.assertRaises(QuotaExceededError) as caught:
                    client.complete_role("reasoning", [
                        {"role": "system", "content": "s"}, {"role": "user", "content": "u"}
                    ])
        self.assertTrue(caught.exception.retry_eligible)
        self.assertIsNone(caught.exception.retry_at_epoch)
        self.assertEqual(caught.exception.code, "QUOTA_OR_RATE_LIMIT")

    def test_non_finite_retry_after_is_ignored_for_resource_exhausted(self):
        import io, urllib.error
        error = urllib.error.HTTPError(
            "https://unit.invalid", 429, "quota exhausted", {"Retry-After": "inf"},
            io.BytesIO(b'{"error_code":"RESOURCE_EXHAUSTED","message":"quota exhausted"}')
        )
        with patch("urllib.request.urlopen", side_effect=error):
            with DatabricksClient(token="unit-test-token") as client:
                with self.assertRaises(QuotaExceededError) as caught:
                    client.complete_role("reasoning", [
                        {"role": "system", "content": "s"}, {"role": "user", "content": "u"}
                    ])
        self.assertFalse(caught.exception.retry_eligible)
        self.assertIsNone(caught.exception.retry_after_seconds)
        self.assertIsNone(caught.exception.retry_at_epoch)


    def test_request_limit_exceeded_without_reset_uses_bounded_backoff(self):
        import io, urllib.error, time
        error = urllib.error.HTTPError(
            "https://unit.invalid", 429, "rate limited", {},
            io.BytesIO(b'{"error_code":"REQUEST_LIMIT_EXCEEDED","message":"request limit"}')
        )
        with patch("urllib.request.urlopen", side_effect=error):
            with DatabricksClient(token="unit-test-token") as client:
                with self.assertRaises(QuotaExceededError) as caught:
                    client.complete_role("reasoning", [
                        {"role": "system", "content": "s"}, {"role": "user", "content": "u"}
                    ])
        self.assertTrue(caught.exception.retry_eligible)
        from vincent.external_coding.worker import _provider_retry_deadline
        attempts, retry_at = _provider_retry_deadline({}, {
            "retry_eligible": True
        }, time.time())
        self.assertEqual(attempts, 1)
        self.assertGreaterEqual(retry_at, time.time() + 898)

    def test_provider_reset_metadata_is_extracted_from_retry_info_detail(self):
        from vincent.external_coding.client import _retry_metadata
        delay, deadline = _retry_metadata({}, {
            "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": {"seconds": 90, "nanos": 0}}]
        })
        self.assertEqual(delay, 90)
        self.assertIsNotNone(deadline)


class ProviderCooldownInspectionContracts(unittest.TestCase):
    def test_inspect_surfaces_future_cooldown_without_claiming_or_leaking_provider_text(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from types import SimpleNamespace
        now = 1800000000
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            task = {
                "task_id": "inspect-cooldown-001", "status": "PROVIDER_COOLDOWN",
                "next_attempt_at": now + 600, "provider_retry_attempts": 2,
                "last_error_code": "QUOTA_OR_RATE_LIMIT",
                "last_error_message": "private provider response body must not be exposed",
            }
            (state / "queue.json").write_text(json.dumps({"schema_version": 1, "tasks": [task]}))
            (state / "journal.json").write_text(json.dumps({"schema_version": 1, "entries": {}, "active": None}))
            with patch("vincent.external_coding.worker.time.time", return_value=now):
                with redirect_stdout(StringIO()) as output:
                    command_inspect(SimpleNamespace(state_dir=str(state)))
            result = json.loads(output.getvalue().splitlines()[-1])
            self.assertFalse(result["ready"])
            self.assertEqual(result["status"], "PROVIDER_COOLDOWN")
            self.assertEqual(result["pending_task_id"], "inspect-cooldown-001")
            self.assertEqual(result["next_attempt_at"], now + 600)
            self.assertEqual(result["provider_retry_attempts"], 2)
            self.assertEqual(result["last_error_code"], "QUOTA_OR_RATE_LIMIT")
            self.assertNotIn("private provider response body", output.getvalue())
            self.assertIsNone(json.loads((state / "journal.json").read_text())["active"])

    def test_inspect_marks_due_cooldown_ready_without_claiming(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from types import SimpleNamespace
        now = 1800000000
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            task = {
                "task_id": "inspect-due-001", "status": "PROVIDER_COOLDOWN",
                "next_attempt_at": now - 1, "provider_retry_attempts": 1,
                "last_error_code": "TEMPORARY_UNAVAILABLE",
            }
            (state / "queue.json").write_text(json.dumps({"schema_version": 1, "tasks": [task]}))
            (state / "journal.json").write_text(json.dumps({"schema_version": 1, "entries": {}, "active": None}))
            with patch("vincent.external_coding.worker.time.time", return_value=now):
                with redirect_stdout(StringIO()) as output:
                    command_inspect(SimpleNamespace(state_dir=str(state)))
            result = json.loads(output.getvalue().splitlines()[-1])
            self.assertTrue(result["ready"])
            self.assertEqual(result["task_id"], "inspect-due-001")
            self.assertEqual(result["status"], "PROVIDER_COOLDOWN_READY")
            self.assertIsNone(json.loads((state / "journal.json").read_text())["active"])


class OwnerAuthorizationAndOneShotContracts(unittest.TestCase):
    def test_unverified_billing_requires_exact_task_scoped_risk_acceptance(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            task = {"task_id": "unauthorized-001", "status": "QUEUED", "target_branch": "main",
                    "owner_authorization": {"owner_authorized": True, "authorized_task_id": "unauthorized-001",
                                            "billing_status": "UNVERIFIED", "cost_risk_accepted": False,
                                            "maximum_live_cycles": 1}}
            (state / "queue.json").write_text(json.dumps({"schema_version": 1, "tasks": [task]}))
            (state / "journal.json").write_text(json.dumps({"schema_version": 1, "entries": {}, "active": None}))
            with redirect_stdout(StringIO()) as output:
                command_claim(SimpleNamespace(state_dir=str(state), run_id="unauthorized-run", lease_seconds=900))
            self.assertIn("OWNER_AUTHORIZATION_REQUIRED", output.getvalue())
            saved = json.loads((state / "queue.json").read_text())["tasks"][0]
            self.assertEqual(saved["status"], "PROVIDER_HOLD")
            self.assertIsNone(json.loads((state / "journal.json").read_text())["active"])

    def test_non_finite_cooldown_deadline_fails_closed(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            task = {
                "task_id": "invalid-cooldown-001", "status": "PROVIDER_COOLDOWN",
                "next_attempt_at": "NaN", "provider_resume_status": "QUEUED",
                "owner_authorization": owner_authorization("invalid-cooldown-001"),
                "owner_authorized_live_cycles_started": 1,
            }
            (state / "queue.json").write_text(json.dumps({"schema_version": 1, "tasks": [task]}))
            (state / "journal.json").write_text(json.dumps({"schema_version": 1, "entries": {}, "active": None}))
            with redirect_stdout(StringIO()):
                command_claim(SimpleNamespace(state_dir=str(state), run_id="invalid-run", lease_seconds=900))
            saved = json.loads((state / "queue.json").read_text())["tasks"][0]
            self.assertEqual(saved["status"], "PROVIDER_HOLD")
            self.assertEqual(saved["last_error_code"], "INVALID_PROVIDER_RETRY_DEADLINE")
            self.assertIsNone(json.loads((state / "journal.json").read_text())["active"])


    def test_one_shot_cpu_failure_is_preserved_for_review_not_reclaimed(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            task = {"task_id": "one-shot-001", "status": "QUEUED", "target_branch": "main",
                    "owner_authorization": owner_authorization("one-shot-001")}
            (state / "queue.json").write_text(json.dumps({"schema_version": 1, "tasks": [task]}))
            (state / "journal.json").write_text(json.dumps({"schema_version": 1, "entries": {}, "active": None}))
            with redirect_stdout(StringIO()):
                command_claim(SimpleNamespace(state_dir=str(state), run_id="one-shot-run", lease_seconds=900))
            candidate_dir = state / "candidate"
            candidate_dir.mkdir()
            (candidate_dir / "candidate.json").write_text(json.dumps({
                "task_id": "one-shot-001", "fingerprint": "f" * 64, "patch_sha256": "a" * 64
            }))
            (candidate_dir / "candidate.patch").write_text("reviewable patch")
            test_result = state / "test-result.json"
            test_result.write_text(json.dumps({"passed": False, "test": {"returncode": 1}}))
            record = SimpleNamespace(
                state_dir=str(state), task_id="one-shot-001", run_id="one-shot-run",
                candidate_dir=str(candidate_dir), test_result=str(test_result), published=None, failure=None,
            )
            with redirect_stdout(StringIO()):
                command_record(record)
            saved = json.loads((state / "queue.json").read_text())["tasks"][0]
            self.assertEqual(saved["status"], "REVIEW_HOLD")
            self.assertEqual(saved["last_error_code"], "OWNER_LIVE_CYCLE_COMPLETED")
            self.assertTrue((state / "pending" / "one-shot-001.patch").is_file())
            with redirect_stdout(StringIO()) as output:
                command_claim(SimpleNamespace(state_dir=str(state), run_id="second-run", lease_seconds=900))
            self.assertIn('"claimed": false', output.getvalue().lower())


class UnretryableQuotaHoldContracts(unittest.TestCase):
    def test_resource_exhausted_without_reset_stays_on_provider_hold(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            task = {"task_id": "quota-hold-001", "status": "QUEUED", "target_branch": "main", "owner_authorization": owner_authorization("quota-hold-001")}
            (state / "queue.json").write_text(json.dumps({"schema_version": 1, "tasks": [task]}))
            (state / "journal.json").write_text(json.dumps({"schema_version": 1, "entries": {}, "active": None}))
            with redirect_stdout(StringIO()):
                command_claim(SimpleNamespace(state_dir=str(state), run_id="run-hold", lease_seconds=900))
            failure = state / "failure.json"
            failure.write_text(json.dumps({
                "code": "QUOTA_OR_RATE_LIMIT", "retry_eligible": False, "error_category": "QUOTA"
            }))
            record = SimpleNamespace(
                state_dir=str(state), task_id="quota-hold-001", run_id="run-hold",
                candidate_dir=None, test_result=None, published=None, failure=str(failure),
            )
            with redirect_stdout(StringIO()):
                command_record(record)
            saved = json.loads((state / "queue.json").read_text())["tasks"][0]
            self.assertEqual(saved["status"], "PROVIDER_HOLD")
            self.assertEqual(saved["last_error_code"], "QUOTA_OR_RATE_LIMIT")
            attempt = SimpleNamespace(state_dir=str(state), run_id="next-run", lease_seconds=900)
            with redirect_stdout(StringIO()) as output:
                command_claim(attempt)
            self.assertIn('"claimed": false', output.getvalue().lower())


class QuotaRecoveryLifecycleContracts(unittest.TestCase):
    def _make_public_repo(self, root):
        repo = root / "repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
        (repo / "src").mkdir()
        (repo / "tests").mkdir()
        (repo / "src" / "__init__.py").write_text("", encoding="utf-8")
        (repo / "src" / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
        (repo / "tests" / "test_calc.py").write_text(
            "import unittest\nfrom src.calc import add\n"
            "class T(unittest.TestCase):\n"
            "    def test_add(self): self.assertEqual(add(2, 3), 5)\n",
            encoding="utf-8"
        )
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-qm", "base"], cwd=repo, check=True)
        subprocess.run(["git", "branch", "-M", "main"], cwd=repo, check=True)
        base = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
        remote = root / "remote.git"
        subprocess.run(["git", "init", "--bare", "-q", str(remote)], check=True)
        subprocess.run(["git", "remote", "add", "origin", str(remote)], cwd=repo, check=True)
        subprocess.run(["git", "push", "-q", "-u", "origin", "main"], cwd=repo, check=True)
        subprocess.run(["git", "--git-dir", str(remote), "symbolic-ref", "HEAD", "refs/heads/main"], check=True)
        return repo, remote, base

    def test_429_cooldown_resumes_one_pending_task_through_cpu_test_and_candidate_push(self):
        import time
        from contextlib import redirect_stdout
        from io import StringIO
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo, remote, base = self._make_public_repo(root)
            proposal_repo = root / "proposal_repo"
            test_repo = root / "test_repo"
            publish_repo = root / "publish_repo"
            subprocess.run(["git", "clone", str(repo), str(proposal_repo)], check=True, capture_output=True)
            subprocess.run(["git", "clone", str(remote), str(test_repo)], check=True, capture_output=True)
            subprocess.run(["git", "clone", str(remote), str(publish_repo)], check=True, capture_output=True)
            state = root / "state"
            state.mkdir()
            task = {
                "task_id": "quota-recovery-001",
                "task": "Correct src.calc.add to perform addition.",
                "owner_authorization": owner_authorization("quota-recovery-001"),
                "status": "REPAIR_PENDING",
                "target_branch": "main",
                "editable_paths": ["src/calc.py"],
                "context_paths": ["src/calc.py"],
                "test_command": [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_calc.py"],
                "test_timeout_seconds": 90,
                "test_ram_mb": 2048,
            }
            (state / "queue.json").write_text(json.dumps({"schema_version": 1, "tasks": [task]}))
            pending = state / "pending"
            pending.mkdir()
            (pending / "quota-recovery-001.json").write_text(json.dumps({"test_feedback": "Earlier CPU test failed before provider quota hold."}))
            (pending / "quota-recovery-001.patch").write_text("previous validated patch feedback")
            (state / "journal.json").write_text(json.dumps({"schema_version": 1, "entries": {}, "active": None}))

            # First attempt claims once and records a simulated provider 429 plus reset.
            claim = SimpleNamespace(state_dir=str(state), run_id="run-429", lease_seconds=900)
            with redirect_stdout(StringIO()):
                command_claim(claim)
            retry_at = int(time.time()) + 3600
            failure_path = root / "failure.json"
            failure_path.write_text(json.dumps({
                "status": "FAILED", "code": "QUOTA_OR_RATE_LIMIT", "error_category": "QUOTA",
                "retry_after_seconds": 3600, "retry_at_epoch": retry_at, "retry_eligible": True,
            }))
            record = SimpleNamespace(
                state_dir=str(state), task_id=task["task_id"], run_id="run-429",
                candidate_dir=None, test_result=None, published=None, failure=str(failure_path),
            )
            with redirect_stdout(StringIO()):
                command_record(record)
            held = json.loads((state / "queue.json").read_text())["tasks"][0]
            self.assertEqual(held["status"], "PROVIDER_COOLDOWN")
            self.assertEqual(held["provider_resume_status"], "REPAIR_PENDING")
            self.assertEqual(held["next_attempt_at"], retry_at)
            self.assertTrue((state / "journal.json").read_text().find('"active": null') >= 0)

            # Before the provider reset, the queue is retained and no request can be claimed.
            early = SimpleNamespace(state_dir=str(state), run_id="early", lease_seconds=900)
            with redirect_stdout(StringIO()) as output:
                command_claim(early)
            self.assertIn('"claimed": false', output.getvalue().lower())
            self.assertEqual(json.loads((state / "queue.json").read_text())["tasks"][0]["status"], "PROVIDER_COOLDOWN")

            # At the provider reset, exactly one worker resumes the original task.
            due = SimpleNamespace(state_dir=str(state), run_id="run-recovered", lease_seconds=900)
            with patch("vincent.external_coding.worker.time.time", return_value=retry_at + 1):
                with redirect_stdout(StringIO()) as output:
                    command_claim(due)
            self.assertIn('"claimed": true', output.getvalue().lower())
            self.assertEqual(json.loads((state / "queue.json").read_text())["tasks"][0]["status"], "REPAIR_PENDING")
            self.assertEqual(json.loads((state / "journal.json").read_text())["active"]["run_id"], "run-recovered")
            self.assertTrue((pending / "quota-recovery-001.json").is_file())
            self.assertTrue((pending / "quota-recovery-001.patch").is_file())

            patch_text = (
                "diff --git a/src/calc.py b/src/calc.py\n"
                "--- a/src/calc.py\n+++ b/src/calc.py\n"
                "@@ -1,2 +1,2 @@\n def add(a, b):\n"
                "-    return a - b\n+    return a + b\n"
            )

            class Candidate:
                def __init__(self, **kwargs):
                    self.patch = patch_text
                    self.patch_sha256 = __import__("hashlib").sha256(patch_text.encode()).hexdigest()
                    self.changed_paths = ["src/calc.py"]
                    self.status = "AWAITING_ISOLATED_TEST"
                    self.models = {"reasoning": "mock-reasoning", "coding": "mock-coding", "verification": "mock-review"}
                    self.usage = {"requests": 3, "input_tokens": 10, "output_tokens": 20}
                    self.kwargs = kwargs
                def metadata(self):
                    return {
                        "status": self.status, "review_verdict": "PASS",
                        "task_id": self.kwargs["task_id"], "fingerprint": self.kwargs["fingerprint"],
                        "base_sha": self.kwargs["base_sha"], "patch_sha256": self.patch_sha256,
                        "changed_paths": self.changed_paths, "models": self.models, "usage": self.usage,
                    }

            class FakeClient:
                request_diagnostics = []
                current_stage = "test"
                def __enter__(self): return self
                def __exit__(self, *_): return None

            received_proposal = {}

            class FakePipeline:
                def __init__(self, client):
                    self.stage_status = {"generation": True, "review": True, "correction": False}
                    self.failure_stage = None
                    self.failure_category = None
                def propose(self, **kwargs):
                    received_proposal.update(kwargs)
                    return Candidate(**kwargs)

            candidate_dir = root / "candidate"
            args = SimpleNamespace(
                repo=str(proposal_repo), state_dir=str(state), task_id=task["task_id"],
                output_dir=str(candidate_dir), cycle_seconds=120, failure_output=str(root / "failure-live.json"),
            )
            with patch_env({"GITHUB_RUN_ID": "run-recovered"}), \
                 patch("vincent.external_coding.worker.DatabricksClient", return_value=FakeClient()), \
                 patch("vincent.external_coding.worker.ExternalCodingPipeline", FakePipeline), \
                 redirect_stdout(StringIO()):
                command_propose(args)
            self.assertEqual(received_proposal["prior_patch"], "previous validated patch feedback")
            self.assertEqual(received_proposal["test_feedback"], "Earlier CPU test failed before provider quota hold.")

            test_args = SimpleNamespace(
                repo=str(test_repo), state_dir=str(state), candidate_dir=str(candidate_dir),
                output_dir=str(root / "test-results"),
            )
            with redirect_stdout(StringIO()):
                command_test(test_args)
            test_result = json.loads((root / "test-results" / "test-result.json").read_text())
            self.assertTrue(test_result["passed"], test_result)

            publish_path = root / "published.json"
            commit_args = SimpleNamespace(
                repo=str(publish_repo), candidate_dir=str(candidate_dir),
                test_result=str(root / "test-results" / "test-result.json"), output=str(publish_path),
            )
            with redirect_stdout(StringIO()):
                command_commit(commit_args)
            published = json.loads(publish_path.read_text())
            self.assertEqual(published["status"], "TESTED_CANDIDATE_PUSHED")
            self.assertEqual(published["base_sha"], base)

            final_record = SimpleNamespace(
                state_dir=str(state), task_id=task["task_id"], run_id="run-recovered",
                candidate_dir=str(candidate_dir), test_result=str(root / "test-results" / "test-result.json"),
                published=str(publish_path), failure=None,
            )
            with redirect_stdout(StringIO()):
                command_record(final_record)
            final_task = json.loads((state / "queue.json").read_text())["tasks"][0]
            self.assertEqual(final_task["status"], "AWAITING_HUMAN_REVIEW")
            self.assertEqual(final_task["provider_retry_attempts"], 0)
            self.assertIsNone(json.loads((state / "journal.json").read_text())["active"])
            self.assertTrue(published["branch"].startswith("research/databricks-candidate-quota-recovery-001-"))
            remote_files = subprocess.check_output(
                ["git", "--git-dir", str(remote), "ls-tree", "-r", "--name-only", published["branch"]],
                text=True,
            ).splitlines()
            self.assertIn("src/calc.py", remote_files)

class PatchValidationDiagnosticsContracts(unittest.TestCase):
    def _patch(self, hunk, path="src/sample.py"):
        return (
            f"diff --git a/{path} b/{path}\n"
            f"--- a/{path}\n+++ b/{path}\n{hunk}"
        )

    def test_understated_hunk_count_is_repaired_without_content_changes(self):
        patch = self._patch("@@ -1 +1 @@\n-a = 1\n+a = 2\n+b = 3\n")
        normalized, corrections = normalize_unified_diff_hunks(patch)
        self.assertEqual(corrections, 1)
        with self.assertRaises(PatchValidationError) as unnormalized:
            validate_patch(patch, ["src/sample.py"])
        self.assertEqual(unnormalized.exception.code, "PATCH_HUNK_COUNTS_UNNORMALIZED")
        self.assertIn("@@ -1,1 +1,2 @@", normalized)
        self.assertIn("+b = 3", normalized)
        self.assertEqual(validate_patch(normalized, ["src/sample.py"]), ["src/sample.py"])

    def test_declared_hunk_larger_than_received_is_truncated_and_rejected(self):
        patch = self._patch("@@ -1,1 +1,3 @@\n-a = 1\n+a = 2\n")
        with self.assertRaises(PatchValidationError) as caught:
            normalize_unified_diff_hunks(patch)
        self.assertEqual(caught.exception.code, "PATCH_TRUNCATED_RESPONSE")
        self.assertEqual(caught.exception.rule_id, "PATCH_TRUNCATED_RESPONSE")

    def test_malformed_hunk_header_has_stable_rule(self):
        patch = self._patch("@@ malformed @@\n-a = 1\n+a = 2\n")
        with self.assertRaises(PatchValidationError) as caught:
            normalize_unified_diff_hunks(patch)
        self.assertEqual(caught.exception.code, "PATCH_HUNK_HEADER_INVALID")

    def test_invalid_hunk_body_has_stable_rule(self):
        patch = self._patch("@@ -1 +1 @@\n-a = 1\nunexpected\n")
        with self.assertRaises(PatchValidationError) as caught:
            normalize_unified_diff_hunks(patch)
        self.assertEqual(caught.exception.code, "PATCH_HUNK_BODY_INVALID")

    def test_protected_path_is_rejected_with_rule_identifier(self):
        patch = self._patch("@@ -1 +1 @@\n-a = 1\n+a = 2\n",
                            "vincent/external_coding/client.py")
        with self.assertRaises(PatchValidationError) as caught:
            validate_patch(patch, ["src/sample.py"])
        self.assertEqual(caught.exception.code, "PATCH_PROTECTED_PATH_FORBIDDEN")

    def test_path_outside_allowlist_is_rejected(self):
        patch = self._patch("@@ -1 +1 @@\n-a = 1\n+a = 2\n", "src/other.py")
        with self.assertRaises(PatchValidationError) as caught:
            validate_patch(patch, ["src/sample.py"])
        self.assertEqual(caught.exception.code, "PATCH_PATH_OUTSIDE_ALLOWLIST")

    def test_binary_and_symlink_rejections_have_precise_rules(self):
        cases = (
            ("diff --git a/src/sample.py b/src/sample.py\nGIT binary patch\n",
             "PATCH_BINARY_UNSUPPORTED"),
            ("diff --git a/src/sample.py b/src/sample.py\nnew file mode 120000\n",
             "PATCH_SYMLINK_UNSUPPORTED"),
        )
        for patch, expected in cases:
            with self.subTest(expected=expected):
                with self.assertRaises(PatchValidationError) as caught:
                    validate_patch(patch, ["src/sample.py"])
                self.assertEqual(caught.exception.code, expected)

    def test_empty_and_missing_diff_rejections_are_distinct(self):
        for value, expected in (("", "PATCH_EMPTY"), ("plain response", "PATCH_DIFF_MISSING")):
            with self.subTest(expected=expected):
                with self.assertRaises(PatchValidationError) as caught:
                    extract_unified_diff(value)
                self.assertEqual(caught.exception.code, expected)
 
    def test_diff_without_hunks_is_rejected(self):
        patch = "diff --git a/src/sample.py b/src/sample.py\\n--- a/src/sample.py\\n+++ b/src/sample.py\\n"
        with self.assertRaises(PatchValidationError) as caught:
            validate_patch(patch, ["src/sample.py"])
        self.assertEqual(caught.exception.code, "PATCH_HUNK_MISSING")

    def test_unclosed_patch_fence_is_reported_as_truncated(self):
        value = chr(96) * 3 + "diff\n" + self._patch("@@ -1 +1 @@\n-a = 1\n+a = 2\n")
        with self.assertRaises(PatchValidationError) as caught:
            extract_unified_diff(value)
        self.assertEqual(caught.exception.code, "PATCH_TRUNCATED_RESPONSE")

    def test_valid_patch_is_byte_stable_and_has_no_correction(self):
        patch = self._patch("@@ -1 +1 @@\n-a = 1\n+a = 2\n")
        normalized, corrections = normalize_unified_diff_hunks(patch)
        self.assertEqual(normalized, patch)
        self.assertEqual(corrections, 0)
        self.assertEqual(validate_patch(normalized, ["src/sample.py"]), ["src/sample.py"])

    def test_pipeline_retains_validation_rule_hash_and_partial_model_usage(self):
        patch = self._patch("@@ -1,1 +1,3 @@\n-a = 1\n+a = 2\n")

        class Dummy:
            def complete_role(self, role, messages, deadline=None):
                if role == "reasoning":
                    return ModelResponse("system.ai.gpt-oss-120b", "analysis", 11, 7, 1)
                if role == "coding":
                    return ModelResponse("system.ai.qwen35-122b-a10b", patch, 13, 5, 1)
                raise AssertionError(role)

        pipeline = ExternalCodingPipeline(Dummy())
        with self.assertRaises(PatchValidationError):
            pipeline.propose(task_id="t", task="Change value", context="a = 1",
                             base_sha="a" * 40, editable_paths=["src/sample.py"],
                             fingerprint="b" * 64)
        self.assertEqual(pipeline.failure_stage, "patch_validation")
        self.assertEqual(pipeline.failure_category, "PATCH_VALIDATION")
        self.assertEqual(pipeline.validation_rule, "PATCH_TRUNCATED_RESPONSE")
        self.assertRegex(pipeline.patch_sha256, r"^[0-9a-f]{64}$")
        self.assertEqual(pipeline.usage["reasoning"]["prompt_tokens"], 11)
        self.assertEqual(pipeline.usage["coding"]["completion_tokens"], 5)

    def test_failure_receipt_persists_rule_stage_hash_and_aggregated_model_usage(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            task = {
                "task_id": "patch-diagnostic-001",
                "status": "QUEUED",
                "owner_authorized_live_cycles_started": 1,
                "owner_authorization": owner_authorization("patch-diagnostic-001"),
            }
            (state / "queue.json").write_text(json.dumps({"schema_version": 1, "tasks": [task]}))
            (state / "journal.json").write_text(json.dumps({
                "schema_version": 1, "entries": {},
                "active": {"task_id": task["task_id"], "run_id": "diag-run"},
            }))
            failure_path = state / "failure.json"
            failure_path.write_text(json.dumps({
                "status": "FAILED",
                "code": "PATCH_TRUNCATED_RESPONSE",
                "stage": "patch_validation",
                "error_category": "PATCH_VALIDATION",
                "validation_rule": "PATCH_TRUNCATED_RESPONSE",
                "patch_sha256": "a" * 64,
                "patch_format_corrections": 0,
                "requests": [
                    {"stage": "analysis", "model": "system.ai.gpt-oss-120b",
                     "input_tokens": 10, "output_tokens": 2},
                    {"stage": "generation", "model": "system.ai.qwen35-122b-a10b",
                     "input_tokens": 20, "output_tokens": 4},
                ],
            }))
            args = SimpleNamespace(
                state_dir=str(state), task_id=task["task_id"], run_id="diag-run",
                candidate_dir=None, test_result=None, published=None,
                failure=str(failure_path),
            )
            with redirect_stdout(StringIO()):
                command_record(args)
            saved_task = json.loads((state / "queue.json").read_text())["tasks"][0]
            journal = json.loads((state / "journal.json").read_text())
            receipt = json.loads((state / "receipts" / "diag-run.json").read_text())
            self.assertEqual(saved_task["status"], "REVIEW_HOLD")
            self.assertEqual(saved_task["last_failure_diagnostics"]["validation_rule"],
                             "PATCH_TRUNCATED_RESPONSE")
            entry = journal["entries"]["patch-diagnostic-001"]["failure_diagnostics"]
            self.assertEqual(entry["stage"], "patch_validation")
            self.assertEqual(entry["patch_sha256"], "a" * 64)
            self.assertEqual(receipt["validation_rule"], "PATCH_TRUNCATED_RESPONSE")
            self.assertEqual(receipt["failure_stage"], "patch_validation")
            self.assertEqual(receipt["patch_sha256"], "a" * 64)
            self.assertEqual(receipt["execution_diagnostics"]["model_usage"]["request_count"], 2)
            self.assertEqual(receipt["execution_diagnostics"]["model_usage"]["input_tokens"], 30)
            self.assertEqual(receipt["execution_diagnostics"]["model_usage"]["output_tokens"], 6)
            serialized = json.dumps(receipt)
            self.assertNotIn("prompt", serialized.lower())
            self.assertNotIn("response_text", serialized.lower())



class ComprehensiveRepairRegression(unittest.TestCase):
    def test_missing_symbols_and_constants_rejected(self):
        for source in ("def f():\n    return signature\n",
                       "def f(cols):\n    return max(BLOCK, cols)\n"):
            with self.assertRaisesRegex(CodingEngineError, "Undefined global"):
                validate_python_source(source, "src/generated.py")
        validate_python_source("BLOCK = 8\ndef f(cols):\n    return max(BLOCK, cols)\n", "src/generated.py")

    def test_static_failure_precedes_model_pass(self):
        class Client:
            def __init__(self): self.roles = []
            def complete_role(self, role, messages, deadline=None):
                self.roles.append(role)
                if role == "reasoning": value = "analysis"
                elif role == "verification": value = '{"verdict":"PASS"}'
                else: value = make_diff("x = 1", "x = missing" if self.roles.count("coding") == 1 else "x = 2")
                return ModelResponse("mock", value, 2, 2, 1)
        client = Client()
        def static(patch_text, _):
            validate_python_source(patch_text.splitlines()[-1][1:], "src/sample.py")
        candidate = ExternalCodingPipeline(client).propose(
            task_id="mock", task="Correct x", context="x = 1", base_sha="a"*40,
            fingerprint="b"*64, editable_paths=["src/sample.py"], static_validate=static)
        self.assertEqual(client.roles, ["reasoning", "coding", "coding", "verification"])
        self.assertIn("+x = 2", candidate.patch)

    def test_interrupted_lease_is_held_without_reusing_authorization(self):
        import time
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            task = {"task_id":"interrupted", "status":"QUEUED",
                    "owner_authorization":owner_authorization("interrupted")}
            (state/"queue.json").write_text(json.dumps({"tasks":[task]}))
            (state/"journal.json").write_text(json.dumps({"active":None,"entries":{}}))
            command_claim(SimpleNamespace(state_dir=tmp, run_id="old", lease_seconds=60))
            with patch("vincent.external_coding.worker.time.time", return_value=time.time()+120):
                command_claim(SimpleNamespace(state_dir=tmp, run_id="new", lease_seconds=60))
            saved = json.loads((state/"queue.json").read_text())["tasks"][0]
            self.assertEqual(saved["status"], "HOLD_INCOMPLETE_RECEIPT")
            self.assertEqual(saved["owner_authorized_live_cycles_started"], 1)
            self.assertEqual(json.loads((state/"receipts/old.json").read_text())["failure_code"], "INTERRUPTED_LEASE")

    def test_cpu_failure_then_successful_correction_same_authorization(self):
        from types import SimpleNamespace
        from hashlib import sha256
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root/"repo"; repo.mkdir()
            base = SandboxContracts().create_repo(repo)
            state = root/"state"; state.mkdir()
            auth = owner_authorization("repair")
            auth["allow_cpu_self_correction"] = True
            task = {"task_id":"repair", "task":"Correct add", "status":"QUEUED",
                    "owner_authorization":auth, "context_paths":["src/calc.py"],
                    "editable_paths":["src/calc.py"], "test_command":[sys.executable,"-m","unittest","discover","-s","tests","-p","test_calc.py"]}
            (state/"queue.json").write_text(json.dumps({"tasks":[task]}))
            (state/"journal.json").write_text(json.dumps({"active":None,"entries":{}}))
            subprocess.run(["git","branch","-M","main"],cwd=repo,check=True)
            remote=root/"remote.git"
            subprocess.run(["git","init","--bare","-q",str(remote)],check=True)
            subprocess.run(["git","remote","add","origin",str(remote)],cwd=repo,check=True)
            subprocess.run(["git","push","-q","-u","origin","main"],cwd=repo,check=True)
            def diff(expression):
                return ("diff --git a/src/calc.py b/src/calc.py\n--- a/src/calc.py\n+++ b/src/calc.py\n"
                        "@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return "+expression+"\n")
            class Client:
                request_diagnostics = []
                def __init__(self, expr): self.expr=expr
                def __enter__(self): return self
                def __exit__(self,*_): pass
                def complete_role(self,role,messages,deadline=None):
                    value = diff(self.expr) if role=="coding" else ('{"verdict":"PASS"}' if role=="verification" else "analysis")
                    return ModelResponse("mock",value,2,2,1)
            for run,expr in (("first","a * b"),("second","a + b")):
                command_claim(SimpleNamespace(state_dir=str(state),run_id=run,lease_seconds=900))
                candidate = root/run
                with patch.dict(os.environ,{"GITHUB_RUN_ID":run}), patch("vincent.external_coding.worker.DatabricksClient",return_value=Client(expr)):
                    command_propose(SimpleNamespace(repo=str(repo),state_dir=str(state),task_id="repair",
                                                    output_dir=str(candidate),cycle_seconds=120))
                tested=root/(run+"-tested")
                subprocess.run(["git","clone",str(repo),str(tested)],check=True,capture_output=True)
                results=root/(run+"-results")
                command_test(SimpleNamespace(repo=str(tested),state_dir=str(state),candidate_dir=str(candidate),output_dir=str(results)))
                receipt=results/"test-result.json"
                self.assertEqual(json.loads(receipt.read_text())["passed"],run=="second")
                if run=="first":
                    command_record(SimpleNamespace(state_dir=str(state),task_id="repair",run_id=run,
                        candidate_dir=str(candidate),test_result=str(receipt),published=None,failure=None))
                    saved=json.loads((state/"queue.json").read_text())["tasks"][0]
                    self.assertEqual(saved["status"],"REPAIR_PENDING")
                else:
                    self.assertEqual(json.loads((state/"queue.json").read_text())["tasks"][0]["owner_authorized_live_cycles_started"],1)
                    meta=json.loads((candidate/"candidate.json").read_text())
                    self.assertEqual(meta["patch_sha256"],sha256(diff(expr).encode()).hexdigest())
                    published=root/"published.json"
                    command_commit(SimpleNamespace(repo=str(repo),candidate_dir=str(candidate),test_result=str(receipt),output=str(published)))
                    command_record(SimpleNamespace(state_dir=str(state),task_id="repair",run_id=run,
                        candidate_dir=str(candidate),test_result=str(receipt),published=str(published),failure=None))
                    final=json.loads((state/"queue.json").read_text())["tasks"][0]
                    self.assertEqual(final["status"],"AWAITING_HUMAN_REVIEW")
                    self.assertEqual(final["owner_authorized_live_cycles_started"],1)
                    self.assertEqual(json.loads((state/"journal.json").read_text())["active"],None)
                    self.assertEqual(subprocess.check_output(["git","--git-dir",str(remote),"rev-parse","refs/heads/main"],text=True).strip(),base)
                    self.assertTrue(json.loads(published.read_text())["branch"].startswith("research/databricks-candidate-"))

    def test_provider_cooldown_blocks_other_queued_task(self):
        import time
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            state=Path(tmp)
            tasks=[{"task_id":"new", "status":"QUEUED", "owner_authorization":owner_authorization("new")},
                   {"task_id":"held", "status":"PROVIDER_COOLDOWN", "next_attempt_at":time.time()+3600,
                    "owner_authorized_live_cycles_started":1, "owner_authorization":owner_authorization("held")}]
            (state/"queue.json").write_text(json.dumps({"tasks":tasks}))
            (state/"journal.json").write_text(json.dumps({"active":None,"entries":{}}))
            command_claim(SimpleNamespace(state_dir=tmp,run_id="run",lease_seconds=900))
            self.assertIsNone(json.loads((state/"journal.json").read_text())["active"])
            self.assertNotIn("owner_authorized_live_cycles_started",json.loads((state/"queue.json").read_text())["tasks"][0])

    def test_static_interface_and_unresolved_local_import(self):
        from vincent.external_coding.sandbox import validate_python_interfaces
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/"src").mkdir()
            with self.assertRaisesRegex(CodingEngineError,"Public declaration removed"):
                validate_python_interfaces("def f(): return 1", "BLOCK=8\ndef f(): return 1", "src/a.py", root)
            with self.assertRaisesRegex(CodingEngineError,"Public interface changed"):
                validate_python_interfaces("def f(y): return y", "def f(x): return x", "src/a.py", root)
            with self.assertRaisesRegex(CodingEngineError,"Unresolved relative import"):
                validate_python_interfaces("from .missing import name", None, "src/a.py", root)

    def test_corrupt_receipt_is_terminal_without_reauthorization(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            state=Path(tmp)
            (state/"queue.json").write_text(json.dumps({"tasks":[{"task_id":"bad", "status":"QUEUED",
                "owner_authorization":owner_authorization("bad")}]}))
            (state/"journal.json").write_text(json.dumps({"active":None,"entries":{}}))
            command_claim(SimpleNamespace(state_dir=tmp,run_id="bad-run",lease_seconds=900))
            candidate=state/"candidate";candidate.mkdir();(candidate/"candidate.json").write_text("{")
            command_record(SimpleNamespace(state_dir=tmp,task_id="bad",run_id="bad-run",candidate_dir=str(candidate),
                                              test_result=None,published=None,failure=None))
            receipt=json.loads((state/"receipts/bad-run.json").read_text())
            self.assertEqual(receipt["failure_code"],"CORRUPTED_ARTIFACT")
            self.assertEqual(receipt["status"],"REVIEW_HOLD")

    def test_repeated_identical_static_failure_stops_without_model_approval(self):
        roles=[]
        class Client:
            def complete_role(self,role,messages,deadline=None):
                roles.append(role)
                value="analysis" if role=="reasoning" else make_diff("x = 1","x = missing")
                return ModelResponse("mock",value,1,1,1)
        def reject(patch_text,_):
            validate_python_source(patch_text.splitlines()[-1][1:],"src/sample.py")
        with self.assertRaisesRegex(CodingEngineError,"duplicate patch held"):
            ExternalCodingPipeline(Client()).propose(task_id="t",task="Fix x",context="x = 1",
                base_sha="a"*40,fingerprint="b"*64,editable_paths=["src/sample.py"],static_validate=reject)
        self.assertEqual(roles,["reasoning","coding","coding"])

    def test_cross_job_digest_detects_coordinated_artifact_corruption(self):
        from vincent.external_coding.worker import _candidate_digest, _verify_candidate_exchange, _verify_test_exchange
        from hashlib import sha256
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"candidate.json").write_text('{"status":"AWAITING_ISOLATED_TEST"}')
            (root/"candidate.patch").write_text("patch")
            result=root/"test-result.json";result.write_text('{"passed":false}')
            candidate_digest=_candidate_digest(root)
            result_digest=sha256(result.read_bytes()).hexdigest()
            with patch.dict(os.environ,{"EXPECTED_CANDIDATE_DIGEST":candidate_digest,"EXPECTED_TEST_DIGEST":result_digest}):
                _verify_candidate_exchange(root);_verify_test_exchange(result)
                (root/"candidate.json").write_text('{"status":"AWAITING_ISOLATED_TEST","patch_sha256":"forged"}')
                (root/"candidate.patch").write_text("altered patch")
                result.write_text('{"passed":true}')
                with self.assertRaises(CodingEngineError): _verify_candidate_exchange(root)
                with self.assertRaises(CodingEngineError): _verify_test_exchange(result)

    def test_truncation_regenerates_whole_patch_then_independent_review(self):
        roles=[]
        malformed=("diff --git a/src/sample.py b/src/sample.py\n"
                   "--- a/src/sample.py\n+++ b/src/sample.py\n@@ -1,1 +1,3 @@\n-x = 1\n+x = 2\n")
        class Client:
            def complete_role(self,role,messages,deadline=None):
                roles.append(role)
                if role=="reasoning": value="analysis"
                elif role=="verification": value='{"verdict":"PASS"}'
                elif roles.count("coding")==1: value=malformed
                else:
                    assert "PATCH_TRUNCATED_RESPONSE" in messages[-1]["content"]
                    assert malformed not in messages[-1]["content"]
                    value=make_diff("x = 1","x = 2")
                return ModelResponse("mock",value,1,1,1)
        pipe=ExternalCodingPipeline(Client())
        result=pipe.propose(task_id="t",task="Fix x",context="x = 1",base_sha="a"*40,
                            fingerprint="b"*64,editable_paths=["src/sample.py"],regenerate_malformed=True)
        self.assertEqual(roles,["reasoning","coding","coding","verification"])
        self.assertEqual(pipe.patch_regeneration_rules,["PATCH_TRUNCATED_RESPONSE"])
        self.assertEqual(result.usage["coding"]["requests"],2)

    def test_repeated_truncated_patch_stops_before_review(self):
        roles=[]
        class Client:
            def complete_role(self,role,messages,deadline=None):
                roles.append(role)
                value="analysis" if role=="reasoning" else "diff --git a/src/sample.py b/src/sample.py\n--- a/src/sample.py\n+++ b/src/sample.py\n@@ -1,1 +1,3 @@\n-x = 1\n+x = 2\n"
                return ModelResponse("mock",value,1,1,1)
        pipe=ExternalCodingPipeline(Client())
        with self.assertRaises(PatchValidationError) as exc:
            pipe.propose(task_id="t",task="Fix x",context="x = 1",base_sha="a"*40,
                         fingerprint="b"*64,editable_paths=["src/sample.py"],regenerate_malformed=True)
        self.assertEqual(exc.exception.rule_id,"PATCH_TRUNCATED_RESPONSE")
        self.assertEqual(pipe.patch_regeneration_attempts,1)
        self.assertEqual(roles,["reasoning","coding","coding"])



def _parallel_claim_worker(state_dir, run_id, barrier, results):
    import io
    from contextlib import redirect_stdout
    from types import SimpleNamespace
    from vincent.external_coding.worker import command_claim
    barrier.wait(timeout=10)
    output = io.StringIO()
    try:
        with redirect_stdout(output):
            command_claim(SimpleNamespace(state_dir=state_dir, run_id=run_id, lease_seconds=900))
        results.put(json.loads(output.getvalue()))
    except Exception as exc:
        results.put({"claimed": False, "error": type(exc).__name__})


class ConcurrentAdmissionExactlyOnceTests(unittest.TestCase):
    def test_two_simultaneous_processes_admit_exactly_one_task_cycle(self):
        import multiprocessing
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            task_id = "concurrent-once"
            task = {"task_id": task_id, "status": "QUEUED",
                    "owner_authorization": owner_authorization(task_id)}
            (state / "queue.json").write_text(json.dumps({"schema_version": 1, "tasks": [task]}))
            (state / "journal.json").write_text(json.dumps({"schema_version": 1, "entries": {}, "active": None}))
            ctx = multiprocessing.get_context("fork")
            barrier, results = ctx.Barrier(2), ctx.Queue()
            workers = [ctx.Process(target=_parallel_claim_worker,
                                   args=(str(state), f"parallel-{i}", barrier, results))
                       for i in range(2)]
            for process in workers:
                process.start()
            for process in workers:
                process.join(15)
            self.assertTrue(all(not process.is_alive() for process in workers))
            self.assertEqual([process.exitcode for process in workers], [0, 0])
            outcomes = [results.get(timeout=2) for _ in workers]
            self.assertEqual(sum(item.get("claimed") is True for item in outcomes), 1, outcomes)
            saved_queue = json.loads((state / "queue.json").read_text())
            saved_journal = json.loads((state / "journal.json").read_text())
            self.assertEqual(len(saved_queue["tasks"]), 1)
            self.assertEqual(saved_queue["tasks"][0]["owner_authorized_live_cycles_started"], 1)
            self.assertIn(saved_journal["active"]["run_id"], {"parallel-0", "parallel-1"})
            self.assertEqual(sum(1 for item in outcomes if item.get("claimed") is True), 1)

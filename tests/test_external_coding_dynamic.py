"""Dynamic inventory, independent experimental gate and multi-file structured edit tests."""
import hashlib
import json
import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from vincent.external_coding import discovery, structured, standing
from vincent.external_coding.client import CodingEngineError, ModelResponse
from vincent.external_coding.pipeline import ExternalCodingPipeline, PatchValidationError, validate_patch
from vincent.external_coding.sandbox import research_outcome, run_isolated_tests
from vincent.external_coding.worker import _static_candidate


class DynamicResearchTests(unittest.TestCase):
    def fixture(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name); root.chmod(0o755)
        paths = {
            "vincent/alpha.py": "from vincent.beta import double\ndef calc(x):\n    return double(x) - 1\n",
            "vincent/beta.py": "class Box:\n    def val(self,x):\n        return x - 1\n\ndef double(x):\n    return x * 2\n",
            "vincent/external_coding/secret.py": "def hidden(): return 42\n",
            "tests/test_new_research.py": "from vincent.alpha import calc\nfrom vincent.beta import Box, double\ndef test_regression():\n    assert calc(3)==6\n    assert Box().val(3)==3\n    assert double(2)==4\n",
        }
        for p,t in paths.items():
            target = root/p; target.parent.mkdir(parents=True, exist_ok=True); target.write_text(t)
        for args in (["init","-q"],["add","."],["-c","user.name=CI","-c","user.email=ci@example.invalid","commit","-qm","fixture"]):
            subprocess.run(["git",*args],cwd=root,check=True)
        return root

    def test_dynamic_new_modules_and_changed_evidence_no_catalog(self):
        root = self.fixture()
        rows, stats = discovery.opportunities(root, {"tasks":[]})
        self.assertEqual(stats["public_modules_inspected"], 2)
        self.assertGreater(len(rows),2)
        self.assertTrue(any(len(spec["files"])==2 for _,_,spec,_ in rows))
        self.assertTrue(any(s["kind"]=="module" for _,_,spec,_ in rows for s in spec["scopes"]))
        self.assertTrue(any(s["kind"]=="class" for _,_,spec,_ in rows for s in spec["scopes"]))
        attempted = {"tasks":[{"opportunity_evidence": x[1]} for x in rows]}
        self.assertFalse(discovery.opportunities(root,attempted)[0])
        # New evidence creates opportunities automatically without catalog edits.
        (root/"vincent/alpha.py").write_text((root/"vincent/alpha.py").read_text()+"\n# new evidence\n")
        self.assertTrue(discovery.opportunities(root,attempted)[0])

    def test_method_level_discovery_and_deterministic_replacement(self):
        root = self.fixture()
        source_path = root / "vincent/engine.py"
        test_path = root / "tests/test_engine.py"
        source = (
            "class Counter:\n"
            "    def __init__(self):\n"
            "        self.value = 0\n"
            "    def add(self, value):\n"
            "        self.value += value\n"
            "    def total(self):\n"
            "        return self.value\n"
        )
        test_source = (
            "from vincent.engine import Counter\n"
            "def test_counter_methods():\n"
            "    counter = Counter()\n"
            "    counter.add(2)\n"
            "    assert counter.total() == 2\n"
        )
        source_path.write_text(source)
        test_path.write_text(test_source)
        subprocess.run(["git", "add", "vincent/engine.py", "tests/test_engine.py"], cwd=root, check=True)
        subprocess.run(["git", "-c", "user.name=CI", "-c", "user.email=ci@example.invalid",
                        "commit", "-qm", "add method-level evidence"], cwd=root, check=True)

        ranked, _ = discovery.opportunities(root, {"tasks": []})
        method_specs = [
            spec for _, _, spec, _ in ranked
            if any(scope["kind"] == "method" and scope["class_name"] == "Counter"
                   for scope in spec["scopes"])
        ]
        self.assertTrue(method_specs)
        scope = next(scope for scope in method_specs[0]["scopes"] if scope["kind"] == "method")
        self.assertEqual(scope["name"], "add")
        self.assertEqual(scope["class_name"], "Counter")
        self.assertIn("class_name", scope)
        self.assertEqual(discovery.validate_spec(method_specs[0]), ["vincent/engine.py"])

        replacement = "def add(self, value):\n    self.value += int(value)\n"
        patch = structured.construct(
            replacement, {"vincent/engine.py": source}, [scope], finish_reason="stop"
        )
        self.assertEqual(validate_patch(patch, ["vincent/engine.py"]), ["vincent/engine.py"])
        self.assertIn("+        self.value += int(value)", patch)
        with self.assertRaises(PatchValidationError):
            structured.construct(
                replacement,
                {"vincent/engine.py": source},
                [dict(scope, class_name="OtherClass")],
                finish_reason="stop",
            )

        prior = {
            "task_id": "prior-empty-patch",
            "status": "REVIEW_HOLD",
            "editable_paths": ["vincent/engine.py"],
            "last_error_code": "PATCH_EMPTY",
            "last_failure_diagnostics": {
                "run_id": "51575236162",
                "validation_rule": "PATCH_EMPTY",
                "stage": "correction_validation",
                "patch_regeneration_attempts": 2,
                "patch_regeneration_rules": ["PATCH_TRUNCATED_RESPONSE", "PATCH_EMPTY"],
                "request_count": 4,
                "output_tokens": 7581,
                "retry_eligible": False,
                "response_diagnostics": [{
                    "stage": "generation",
                    "model": "mock-coder",
                    "finish_reason": "length",
                    "response_sha256": "c" * 64,
                    "response_chars": 12000,
                    "response_lines": 200,
                    "is_empty": False,
                    "has_code_fence": True,
                    "has_unified_diff_header": False,
                    "has_structured_header": False,
                    "has_structured_end": False,
                    "has_function_end": False,
                    "has_python_declaration": True,
                    "validation_rule": "PATCH_TRUNCATED_RESPONSE",
                }],
            },
            "experiment_spec": {"scopes": [{
                "path": "vincent/engine.py", "kind": "class", "name": "Counter",
                "nodes": 20, "loops": 0, "branches": 0,
            }]},
        }
        queue = {"tasks": [prior]}
        context = standing.failure_context(queue, method_specs[0])
        self.assertEqual(context[0]["error_code"], "PATCH_EMPTY")
        self.assertEqual(context[0]["run_id"], "51575236162")
        self.assertEqual(context[0]["scope_name"], "Counter")
        self.assertEqual(context[0]["patch_regeneration_rules"], [
            "PATCH_TRUNCATED_RESPONSE", "PATCH_EMPTY"
        ])
        self.assertEqual(context[0]["request_count"], 4)
        self.assertFalse(context[0]["retry_eligible"])
        self.assertEqual(
            context[0]["response_diagnostics"][0]["validation_rule"],
            "PATCH_TRUNCATED_RESPONSE",
        )
        base = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        evidence = discovery.digest(method_specs[0])
        revised = standing.task_template(method_specs[0], base, evidence, {}, context)
        self.assertIn("Prior same-file failure evidence", revised["task"])
        standing.validate_standing_task(revised, {}, queue)
        tampered = dict(revised, failure_context=[])
        with self.assertRaises(CodingEngineError):
            standing.validate_standing_task(tampered, {}, queue)

    def test_source_only_hypotheses_wait_for_independent_acceptance_contracts(self):
        root = self.fixture()
        gamma = root / "vincent/gamma.py"
        gamma.write_text(
            "def sum_values(values):\n"
            "    total = 0\n"
            "    for value in values:\n"
            "        total += value\n"
            "    return total\n"
        )
        subprocess.run(["git", "add", "vincent/gamma.py"], cwd=root, check=True)
        subprocess.run(["git", "-c", "user.name=CI", "-c", "user.email=ci@example.invalid",
                        "commit", "-qm", "add uncovered source"], cwd=root, check=True)

        proposals = discovery.original_hypotheses(root, {"tasks": []})
        proposal = next(p for p in proposals if p["target_path"] == "vincent/gamma.py")
        self.assertEqual(proposal["status"], "REQUIRES_INDEPENDENT_ACCEPTANCE_CONTRACT")
        self.assertEqual(proposal["contract_requirements"]["test_reviewer_role"], "verification")
        self.assertTrue(proposal["contract_requirements"]["mutation_suite_must_fail"])
        accepted_queue = {"tasks": [], "generated_contracts": [
            {"hypothesis_id": proposal["hypothesis_id"], "status": "VALIDATED"}
        ]}
        self.assertFalse(any(p["hypothesis_id"] == proposal["hypothesis_id"]
                             for p in discovery.original_hypotheses(root, accepted_queue)))

        # Source-only proposals are persisted for contract authoring, never queued as runnable work.
        rows, _ = discovery.opportunities(root, {"tasks": []})
        queue = {"tasks": [{"opportunity_evidence": row[1]} for row in rows]}
        before = len(queue["tasks"])
        self.assertEqual(standing.discover(root, queue, {}), [])
        self.assertEqual(len(queue["tasks"]), before)
        self.assertTrue(any(p["hypothesis_id"] == proposal["hypothesis_id"]
                            for p in queue["original_hypothesis_proposals"]))
        self.assertEqual(queue["acceptance_contract_requests"][0]["status"],
                         "AWAITING_INDEPENDENT_TEST_AUTHORING")

        test_source = (
            "from vincent.gamma import sum_values\n"
            "def test_sum_values():\n"
            "    assert sum_values([1, 2, 3]) == 6\n"
        )
        test_sha = hashlib.sha256(test_source.encode("utf-8")).hexdigest()
        review = {"model": "system.ai.llama-4-maverick", "verdict": "PASS",
                  "hypothesis_id": proposal["hypothesis_id"], "test_sha256": test_sha}
        baseline = {"status": "PASS", "run_id": "102", "test_sha256": test_sha,
                    "hypothesis_id": proposal["hypothesis_id"],
                    "os_isolation": "docker-network-none-read-only"}
        mutation = {"status": "FAIL", "run_id": "103", "mutation_id": "return-zero",
                    "test_sha256": test_sha, "hypothesis_id": proposal["hypothesis_id"],
                    "os_isolation": "docker-network-none-read-only"}
        receipts = (review, baseline, mutation)
        for index, receipt in enumerate(receipts):
            receipt["provenance"] = {
                "run_id": str(101 + index), "run_attempt": 1, "head_sha": "a" * 40,
                "workflow_path": ".github/workflows/vincent-acceptance-contract.yml",
                "artifact_id": 501 + index, "artifact_name": f"acceptance-{index}",
                "artifact_digest": "sha256:" + str(index + 1) * 64,
            }
        contract = {
            "hypothesis_id": proposal["hypothesis_id"],
            "test_path": "tests/generated_contracts/test_gamma_sum_values.py",
            "test_source": test_source,
            "test_sha256": test_sha,
            "author_model": "system.ai.gpt-oss-120b",
            "review_receipt": review,
            "review_receipt_sha256": discovery.digest(review),
            "baseline_expected": "PASS",
            "baseline_receipt": baseline,
            "baseline_receipt_sha256": discovery.digest(baseline),
            "mutation_receipt": mutation,
            "mutation_receipt_sha256": discovery.digest(mutation),
            "immutable_before_candidate_generation": True,
        }

        class FakeResponse:
            def __init__(self, value): self.value = json.dumps(value).encode()
            def __enter__(self): return self
            def __exit__(self, *_): return None
            def read(self): return self.value

        def fake_github(request, timeout=15):
            import re
            url = request.full_url
            run_id = re.search(r"/actions/runs/(\\d+)", url).group(1)
            if url.endswith("/artifacts"):
                index = int(run_id) - 101
                p = receipts[index]["provenance"]
                return FakeResponse({"artifacts": [{"id": p["artifact_id"], "name": p["artifact_name"],
                    "digest": p["artifact_digest"], "expired": False, "workflow_run": {"id": int(run_id)}}]})
            return FakeResponse({"id": int(run_id), "run_attempt": 1, "head_sha": "a" * 40,
                "conclusion": "success", "repository": {"full_name": "owner/repo"},
                "path": ".github/workflows/vincent-acceptance-contract.yml@refs/heads/main"})

        from unittest.mock import patch
        with patch.dict(os.environ, {"GITHUB_TOKEN": "test-token", "GITHUB_REPOSITORY": "owner/repo"}), \\
             patch("urllib.request.urlopen", side_effect=fake_github):
            admitted = discovery.validate_generated_contract(
                proposal, contract, candidate_model="system.ai.gpt-oss-120b"
            )
            self.assertEqual(admitted["status"], "VALIDATED")
            bad = dict(contract)
            bad["review_receipt"] = dict(review, model="system.ai.gpt-oss-120b")
            bad["review_receipt_sha256"] = discovery.digest(bad["review_receipt"])
            with self.assertRaises(CodingEngineError):
                discovery.validate_generated_contract(proposal, bad, "system.ai.gpt-oss-120b")
            bad = dict(contract)
            bad["mutation_receipt"] = dict(mutation, status="PASS")
            bad["mutation_receipt_sha256"] = discovery.digest(bad["mutation_receipt"])
            with self.assertRaises(CodingEngineError):
                discovery.validate_generated_contract(proposal, bad, "system.ai.gpt-oss-120b")

    def test_multi_file_class_function_module_and_independent_cpu_gate(self):
        root = self.fixture()
        a,b="vincent/alpha.py","vincent/beta.py"
        scopes=[{"path":a,"kind":"function","name":"calc"},{"path":b,"kind":"class","name":"Box"}]
        sources={p:(root/p).read_text() for p in (a,b)}
        response=f"# VINCENT_EDIT {a} function calc\ndef calc(x):\n    return double(x)\n# VINCENT_EDIT_END\n# VINCENT_EDIT {b} class Box\nclass Box:\n    def val(self,x):\n        return x\n# VINCENT_EDIT_END\n# VINCENT_REPLACEMENTS_END"
        patch=structured.construct(response,sources,scopes)
        self.assertEqual(validate_patch(patch,[a,b]),[a,b])
        for bad in (response.replace("# VINCENT_REPLACEMENTS_END",""),response.replace(a,"tests/test_new_research.py"),response.replace("def calc(x):","def calc(x,y):")):
            with self.assertRaises(PatchValidationError): structured.construct(bad,sources,scopes)
        mp=structured.construct(f"# VINCENT_EDIT {a} module -\nfrom vincent.beta import double\ndef calc(x):\n    return double(x)\n# VINCENT_EDIT_END\n# VINCENT_REPLACEMENTS_END",{a:sources[a]},[{"path":a,"kind":"module","name":None}])
        self.assertEqual(validate_patch(mp,[a]),[a])
        class Client:
            def complete_role(self,role,messages,deadline=None):
                if role=="reasoning": text="Fix arithmetic and class regression."
                elif role=="verification": text='{"verdict":"PASS"}'
                else: text=response
                return ModelResponse("mock",text,1,1,1)
        base=subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip()
        candidate=ExternalCodingPipeline(Client()).propose(task_id="dynamic-fixture",task="prove arithmetic",
            context="fixture source",base_sha=base,editable_paths=[a,b],fingerprint="a"*64,
            structured_replacement={"sources":sources,"scopes":scopes},
            static_validate=lambda p,paths:_static_candidate(root,p,paths,scopes=scopes))
        self.assertEqual(candidate.patch,patch)
        if importlib.util.find_spec("pytest") is None and not os.environ.get("VINCENT_EXTERNAL_CPU_CONTAINER"):
            self.skipTest("pytest or actual GitHub CPU Docker required; structured checks above passed")
        result=run_isolated_tests(root,patch,editable_paths=[a,b],base_sha=base,
            test_command=["python3","-m","pytest","-q","tests/test_new_research.py"],
            timeout_seconds=120,max_ram_mb=1024,research_experiment=True)
        self.assertTrue(result["passed"],result)
        self.assertEqual(result["research_experiment"]["verdict"],"REPRODUCIBLE_REGRESSION_FIXED")
        if os.environ.get("VINCENT_REQUIRE_OS_SANDBOX")=="true":
            self.assertEqual(result["test"]["os_isolation"],"docker-network-none-read-only")

    def test_pipeline_logs_structural_response_shape_without_raw_content(self):
        path = "vincent/alpha.py"
        sources = {
            path: "def calc(x):\n    return x\n\ndef helper(x):\n    return x\n"
        }
        scopes = [
            {"path": path, "kind": "function", "name": "calc"},
            {"path": path, "kind": "function", "name": "helper"},
        ]
        correction = (
            "# VINCENT_EDIT vincent/alpha.py function calc\n"
            "def calc(x):\n    return x + 1\n"
            "# VINCENT_EDIT_END\n"
            "# VINCENT_EDIT vincent/alpha.py function helper\n"
            "def helper(x):\n    return x * 2\n"
            "# VINCENT_EDIT_END\n"
            "# VINCENT_REPLACEMENTS_END"
        )

        class Client:
            def __init__(self):
                self.coding = iter([
                    ModelResponse("mock-coder", "# VINCENT_REPLACEMENTS_END", 1, 1, 1),
                    ModelResponse("mock-coder", correction, 1, 24, 1),
                ])

            def complete_role(self, role, messages, deadline=None):
                if role == "reasoning":
                    return ModelResponse("mock-reasoner", "Preserve both signatures.", 1, 4, 1)
                if role == "verification":
                    return ModelResponse("mock-verifier", '{"verdict":"PASS","issues":[]}', 1, 2, 1)
                return next(self.coding)

        pipeline = ExternalCodingPipeline(Client())
        candidate = pipeline.propose(
            task_id="shape-diagnostics",
            task="Improve calc and helper",
            context=sources[path],
            base_sha="a" * 40,
            editable_paths=[path],
            fingerprint="b" * 64,
            structured_replacement={"sources": sources, "scopes": scopes},
            regenerate_malformed=True,
        )
        self.assertTrue(candidate.patch)
        self.assertEqual(len(pipeline.response_diagnostics), 2)
        first, second = pipeline.response_diagnostics
        self.assertEqual(first["validation_rule"], "PATCH_EMPTY")
        self.assertTrue(first["has_structured_end"])
        self.assertFalse(first["has_structured_header"])
        self.assertFalse(first["has_python_declaration"])
        self.assertIsNone(second["validation_rule"])
        self.assertTrue(second["has_structured_header"])
        self.assertTrue(second["has_python_declaration"])
        self.assertNotIn("text", first)
        self.assertNotIn("raw_text", first)
        self.assertTrue(all("response_sha256" in row for row in pipeline.response_diagnostics))

    def test_single_provider_final_declaration_needs_no_model_path_header(self):
        path="vincent/alpha.py"
        scopes=[{"path":path,"kind":"function","name":"calc"}]
        sources={path:"def calc(x):\n    return x-1\n"}
        for output in ("def calc(x):\n    return x", "```python\ndef calc(x):\n    return x\n```",
                       "```\ndef calc(x):\n    return x\n```"):
            patch=structured.construct(output,sources,scopes,finish_reason="stop")
            self.assertEqual(validate_patch(patch,[path]),[path])
        for output,reason in (("def calc(x):\n    return", "length"),
                              ("def calc(x,y):\n    return x", "stop"),
                              ("def calc(x):\n    return (", "stop"),
                              ("def other(x):\n    return x", "stop")):
            with self.assertRaises(PatchValidationError):
                structured.construct(output,sources,scopes,finish_reason=reason)

    def test_historical_format_failures_select_existing_same_provider_route(self):
        from vincent.external_coding.client import DatabricksClient, MODEL_REGISTRY
        from unittest.mock import patch
        queue={"tasks":[{"last_failure_diagnostics":{"validation_rule":"PATCH_STRUCTURED_SCOPE_INVALID",
                "model_usage":{"by_model":{MODEL_REGISTRY["coding"]:{"requests":3},
                                            MODEL_REGISTRY["reasoning"]:{"requests":1}}}}}]}
        route=standing.evidence_coding_route(queue)
        self.assertEqual(route,MODEL_REGISTRY["reasoning"])
        client=DatabricksClient(token="offline")
        client.research_coding_model=route
        with patch.object(client,"complete",return_value=ModelResponse(route,"code")) as complete:
            client.complete_role("coding",[])
            self.assertEqual(complete.call_args.args[0],route)
            client.complete_role("verification",[])
            self.assertEqual(complete.call_args.args[0],MODEL_REGISTRY["verification"])

    def test_no_verified_gain_or_missing_test_count_rejected(self):
        def r(t,summary="2 passed",code=0):
            return {"wall_seconds":t,"stdout_tail":summary,"stderr_tail":"","passed":code==0,"returncode":code}
        self.assertFalse(research_outcome([r(1),r(1)],[r(1),r(1)])["passed"])
        self.assertFalse(research_outcome([r(1),r(1)],[r(.1,"1 passed"),r(.1,"1 passed")])["passed"])
        self.assertTrue(research_outcome([r(1),r(1.1)],[r(.7),r(.8)])["passed"])

    def test_source_and_test_tamper_rejected(self):
        root=self.fixture()
        _,_,spec,_=discovery.opportunities(root,{"tasks":[]})[0][0]
        discovery.verify_sources(root,spec)
        (root/spec["test"]).write_text("def test_trivial(): pass\n")
        with self.assertRaises(CodingEngineError): discovery.verify_sources(root,spec)

if __name__ == "__main__":
    unittest.main()

"""Dynamic inventory, independent experimental gate and multi-file structured edit tests."""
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

    def test_failed_scope_is_not_requeued_under_an_alternate_linked_test(self):
        root = self.fixture()
        alternate = root / "tests/test_alternate_link.py"
        alternate.write_text("from vincent.alpha import calc\\ndef test_same_hypothesis():\\n    assert calc(4) == 7\\n")
        subprocess.run(["git", "add", "tests/test_alternate_link.py"], cwd=root, check=True)
        subprocess.run(["git", "-c", "user.name=CI", "-c", "user.email=ci@example.invalid",
                        "commit", "-qm", "add alternate linked test"], cwd=root, check=True)
        rows, _ = discovery.opportunities(root, {"tasks": []})
        target = next(
            spec for _, _, spec, _ in rows
            if any(scope["path"] == "vincent/alpha.py" and scope["kind"] == "function"
                   and scope["name"] == "calc" for scope in spec["scopes"])
        )
        # Reproduce the live-queue duplicate pattern: two separately consumed
        # task IDs point at the same declaration and identical source digest.
        failed = {"tasks": [
            {
                "task_id": "spent-noop-authorization-a",
                "last_error_code": "PATCH_EMPTY",
                "experiment_spec": target,
            },
            {
                "task_id": "spent-noop-authorization-b",
                "last_error_code": "PATCH_EMPTY",
                "experiment_spec": target,
            },
        ]}
        remaining, _ = discovery.opportunities(root, failed)
        self.assertFalse(any(
            any(scope["path"] == "vincent/alpha.py" and scope["kind"] == "function"
                and scope["name"] == "calc" for scope in spec["scopes"])
            for _, _, spec, _ in remaining
        ))
        # A source change creates new evidence and may be reconsidered.
        with (root / "vincent/alpha.py").open("a") as stream:
            stream.write("\n# changed source evidence\n")
        refreshed, _ = discovery.opportunities(root, failed)
        self.assertTrue(refreshed)

    def test_empty_structured_replacement_has_precise_noop_diagnostics_and_no_retry(self):
        source = "class C:\n    def value(self):\n        return 1\n"
        scope = [{"path": "vincent/c.py", "kind": "class", "name": "C",
                  "nodes": 6, "loops": 0, "branches": 0}]
        with self.assertRaises(PatchValidationError) as caught:
            structured.construct(source.rstrip(), {"vincent/c.py": source}, scope)
        self.assertEqual(caught.exception.code, "PATCH_EMPTY")
        self.assertEqual(caught.exception.diagnostics["reason"], "UNCHANGED_REPLACEMENT")
        self.assertEqual(caught.exception.diagnostics["unchanged_paths"], ["vincent/c.py"])
        self.assertEqual(
            caught.exception.diagnostics["source_sha256"]["vincent/c.py"],
            caught.exception.diagnostics["replacement_sha256"]["vincent/c.py"],
        )
        self.assertNotIn("response_text", caught.exception.diagnostics)

        roles = []
        class Client:
            def complete_role(self, role, messages, deadline=None):
                roles.append(role)
                text = "One bounded hypothesis." if role == "reasoning" else source.rstrip()
                return ModelResponse("system.ai.qwen3-next-80b-a3b-instruct", text, 1, 1, 1)

        pipe = ExternalCodingPipeline(Client())
        with self.assertRaises(PatchValidationError) as failed:
            pipe.propose(
                task_id="no-op-fixture", task="Make one evidence-backed improvement",
                context=source, base_sha="c" * 40, editable_paths=["vincent/c.py"],
                fingerprint="d" * 64, regenerate_malformed=True,
                structured_replacement={"sources": {"vincent/c.py": source}, "scopes": scope},
            )
        self.assertEqual(failed.exception.code, "PATCH_EMPTY")
        self.assertEqual(roles, ["reasoning", "coding"])
        self.assertEqual(pipe.patch_regeneration_attempts, 0)
        self.assertEqual(pipe.response_diagnostics[0]["parser_outcome"], "PATCH_EMPTY")
        self.assertEqual(pipe.response_diagnostics[0]["parser_details"]["reason"], "UNCHANGED_REPLACEMENT")
        self.assertNotIn("response_text", pipe.response_diagnostics[0])

    def test_model_no_go_is_terminal_without_correction(self):
        roles = []
        self.assertIn("VINCENT_NO_GO:", structured.instruction(
            [{"path": "vincent/c.py", "kind": "class", "name": "C"}]
        ))
        class Client:
            def complete_role(self, role, messages, deadline=None):
                roles.append(role)
                text = "Hypothesis: one specific measurable behavior." if role == "reasoning" else "VINCENT_NO_GO: no safe behavior change is supported by the linked contract."
                return ModelResponse("system.ai.qwen3-next-80b-a3b-instruct", text, 1, 1, 1)
        pipe = ExternalCodingPipeline(Client())
        with self.assertRaises(CodingEngineError) as caught:
            pipe.propose(
                task_id="no-go-fixture", task="Research bounded improvement",
                context="public source", base_sha="c" * 40,
                editable_paths=["vincent/c.py"], fingerprint="e" * 64,
                structured_replacement={"sources": {"vincent/c.py": "class C:\n    pass\n"},
                                         "scopes": [{"path":"vincent/c.py","kind":"class","name":"C",
                                                     "nodes":4,"loops":0,"branches":0}]},
                regenerate_malformed=True,
            )
        self.assertEqual(caught.exception.code, "NO_VERIFIED_IMPROVEMENT")
        self.assertEqual(roles, ["reasoning", "coding"])
        self.assertEqual(pipe.patch_regeneration_attempts, 0)
        self.assertEqual(pipe.response_diagnostics[0]["parser_outcome"], "MODEL_NO_GO")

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

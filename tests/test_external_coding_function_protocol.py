"""Independent offline proof that scoped model output needs no generated diff headers."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from vincent.external_coding.client import ModelResponse
from vincent.external_coding.pipeline import (ExternalCodingPipeline, PatchValidationError,
    scoped_function_diff, validate_patch)
from vincent.external_coding.worker import _static_candidate
from vincent.external_coding.sandbox import run_isolated_tests

SOURCE = "def add(a, b):\n    return a - b\n\ndef unchanged():\n    return 42\n"
GOOD = "def add(a, b):\n    return a + b\n# VINCENT_FUNCTION_END"
ARGS = {"source": SOURCE, "path": "src/calc.py", "function": "add"}


class FunctionProtocol(unittest.TestCase):
    def test_complete_function_compiles_to_exact_diff(self):
        patch = scoped_function_diff(GOOD, **ARGS)
        self.assertEqual(validate_patch(patch, ["src/calc.py"]), ["src/calc.py"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Docker runs as nobody; the trusted synthetic fixture must be readable.
            root.chmod(0o755)
            (root / "src").mkdir()
            (root / "src/calc.py").write_text(SOURCE)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(["git", "apply", "--check", "-"], cwd=root, input=patch, text=True, check=True)
            subprocess.run(["git", "apply", "-"], cwd=root, input=patch, text=True, check=True)
            self.assertEqual((root / "src/calc.py").read_text(), SOURCE.replace("a - b", "a + b"))

    def test_missing_marker_wrong_function_multiple_functions_signature_and_partial_are_rejected(self):
        for output in ("def add(a, b):\n    return a + b",
                       "def add(a, b):\n# VINCENT_FUNCTION_END",
                       GOOD.replace("def add", "def steal"),
                       GOOD.replace("a, b", "a, b, c"),
                       GOOD.replace("# VINCENT_FUNCTION_END", "def other(): pass\n# VINCENT_FUNCTION_END"),
                       "import os\n" + GOOD):
            with self.subTest(output=output), self.assertRaises(PatchValidationError):
                scoped_function_diff(output, **ARGS)

    def test_scoped_regeneration_static_review_and_cpu_test(self):
        roles = []
        class Client:
            def complete_role(self, role, messages, deadline=None):
                roles.append(role)
                if role == "reasoning":
                    text = "Add must add."
                elif role == "verification":
                    text = '{"verdict":"PASS"}'
                elif roles.count("coding") == 1:
                    text = "def add(a, b):\n    return a + b"
                else:
                    assert "PATCH_TRUNCATED_RESPONSE" in messages[-1]["content"]
                    assert "VINCENT_FUNCTION_END" in messages[-1]["content"]
                    text = GOOD
                return ModelResponse("mock", text, 1, 1, 1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Docker runs as nobody; the trusted synthetic fixture must be readable.
            root.chmod(0o755)
            (root / "src").mkdir()
            (root / "tests").mkdir()
            (root / "src/calc.py").write_text(SOURCE)
            (root / "tests/test_calc.py").write_text("import unittest\nfrom src.calc import add\nclass T(unittest.TestCase):\n    def test_add(self): self.assertEqual(add(2, 3), 5)\n")
            for args in (["init", "-q"], ["add", "."], ["-c", "user.name=Offline", "-c", "user.email=offline@example.invalid", "commit", "-qm", "fixture"]):
                subprocess.run(["git", *args], cwd=root, check=True)
            base = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
            pipe = ExternalCodingPipeline(Client())
            candidate = pipe.propose(task_id="scope", task="Fix addition", context=SOURCE, base_sha=base,
                                     editable_paths=["src/calc.py"], fingerprint="b"*64,
                                     function_replacement=ARGS, regenerate_malformed=True,
                                     static_validate=lambda p, paths: _static_candidate(root, p, paths, "add"))
            self.assertEqual(roles, ["reasoning", "coding", "coding", "verification"])
            self.assertEqual(pipe.patch_regeneration_attempts, 1)
            result = run_isolated_tests(root, candidate.patch, editable_paths=["src/calc.py"], base_sha=base,
                                        test_command=["python3", "-m", "unittest", "discover", "-s", "tests"],
                                        timeout_seconds=60, max_ram_mb=1024)
            self.assertTrue(result["passed"], result)
            if os.environ.get("VINCENT_REQUIRE_OS_SANDBOX") == "true":
                self.assertEqual(result["test"]["os_isolation"], "docker-network-none-read-only")


if __name__ == "__main__":
    unittest.main()

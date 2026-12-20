"""Static source-integrity checks for the guarded Databricks notebook.

This test does not import or execute the notebook, access private model files,
install Databricks dependencies, or run training.
"""
import ast
import hashlib
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = (
    ROOT / "notebooks" / "research" / "cpu_unified_actual_baseline.py",
    ROOT / "notebooks" / "research" / "cpu_unified_actual_scoped.py",
)


class ActualScopedNotebookPins(unittest.TestCase):
    def test_all_declared_source_pins_match_git_blob_hashes(self):
        for notebook in NOTEBOOKS:
            with self.subTest(notebook=notebook.name):
                source = notebook.read_text(encoding="utf-8")
                pin_line = next(
                    (line for line in source.splitlines()
                     if re.match(r"^\\s*PINS\\s*=", line)),
                    None,
                )
                self.assertIsNotNone(pin_line, "PINS assignment is missing")
                pins = ast.literal_eval(pin_line.split("=", 1)[1].strip())
                self.assertIsInstance(pins, dict)
                self.assertEqual(len(pins), 57)
                for relative, expected in pins.items():
                    with self.subTest(notebook=notebook.name, path=relative):
                        self.assertRegex(relative, r"^[A-Za-z0-9_./-]+$")
                        self.assertRegex(expected, r"^[0-9a-f]{40}$")
                        path = (ROOT / relative).resolve()
                        self.assertTrue(path.is_relative_to(ROOT.resolve()), relative)
                        self.assertTrue(path.is_file(), relative)
                        data = path.read_bytes()
                        actual = hashlib.sha1(
                            b"blob " + str(len(data)).encode("ascii") + bytes((0,)) + data,
                            usedforsecurity=False,
                        ).hexdigest()
                        self.assertEqual(actual, expected, relative)



if __name__ == "__main__":
    unittest.main()

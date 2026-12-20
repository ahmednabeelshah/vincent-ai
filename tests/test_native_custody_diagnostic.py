import ast
import fcntl
import hashlib
import json
import os
import re
import stat
import tempfile
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "notebooks/research/cpu_native_adapter_custody_diagnostic.py"
NS = dict(globals())
for node in ast.parse(SOURCE.read_text()).body:
    if isinstance(node, ast.FunctionDef):
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), NS)

class TestCustodyDiagnostic(unittest.TestCase):
    def test_empty_store(self):
        with tempfile.TemporaryDirectory() as d:
            result = {}
            NS["inspect_campaigns"](Path(d), result)
            self.assertEqual(result["snapshot_count"], 0)

    def test_snapshot_readback_and_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            name = "a" * 32 + ".snapshot"
            raw = b"original candidate fixture"
            (root / name).write_bytes(raw)
            c = dict(step=1, checkpoint=dict(file=name, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(), cursor=1, steps=1))
            self.assertEqual(NS["verify_snapshot"](root, c), len(raw))
            (root / name).write_bytes(b"X" * len(raw))
            with self.assertRaisesRegex(ValueError, "SNAPSHOT_DIGEST"):
                NS["verify_snapshot"](root, c)

    def test_missing_committed_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "MISSING_COMMITTED"):
            NS["verify_snapshot"](Path("."), {"step":1})

    def test_storage_probe_no_residue(self):
        with tempfile.TemporaryDirectory() as d:
            result = {}
            NS["probe_storage"](Path(d), result)
            self.assertTrue(all(result[k] for k in ("private_mode","flock","file_fsync","hardlink","atomic_replace","directory_fsync")))
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_compiles(self):
        compile(SOURCE.read_text(), str(SOURCE), "exec")

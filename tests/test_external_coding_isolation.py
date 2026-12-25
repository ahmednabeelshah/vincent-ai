"""Real boundary check on GitHub runner; local environments may lack Docker."""
import os
import sys
from pathlib import Path
import tempfile
import unittest
from vincent.external_coding.sandbox import _run_command

class SandboxBoundary(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("VINCENT_EXTERNAL_CPU_CONTAINER"), "Docker image only built in GitHub CPU CI")
    def test_network_credentials_host_files_and_source_write_are_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            root.chmod(0o755)
            (root/"test_boundary.py").write_text("""
import os
from pathlib import Path
import socket
import unittest
class Boundary(unittest.TestCase):
    def test_isolation(self):
        self.assertNotIn('DATABRICKS_TOKEN', os.environ)
        self.assertNotIn('GITHUB_TOKEN', os.environ)
        self.assertEqual(os.getuid(), 65534)
        self.assertFalse(Path('/var/run/docker.sock').exists())
        self.assertFalse(Path('/home/runner').exists())
        with self.assertRaises(OSError):
            Path('/candidate/should-not-write').write_text('invalid')
        with self.assertRaises(OSError):
            socket.create_connection(('1.1.1.1', 443), timeout=1)
        import torch
        self.assertFalse(torch.cuda.is_available())
""")
            result = _run_command([sys.executable,"-m","unittest","discover","-s",".","-p","test_boundary.py"],
                                  root,timeout_seconds=120,max_ram_mb=4096)
            self.assertTrue(result["passed"], result)
            self.assertEqual(result["os_isolation"],"docker-network-none-read-only")
            self.assertFalse((root/"should-not-write").exists())

    @unittest.skipUnless(os.environ.get("VINCENT_EXTERNAL_CPU_CONTAINER"), "Docker image only built in GitHub CPU CI")
    def test_research_suite_dependencies_run_in_isolated_cpu_image(self):
        repo_root = Path(__file__).resolve().parents[1]
        result = _run_command(
            [sys.executable, "-m", "pytest", "-q", "tests/test_ws_knowledge.py"],
            repo_root, timeout_seconds=120, max_ram_mb=4096,
        )
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["os_isolation"], "docker-network-none-read-only")

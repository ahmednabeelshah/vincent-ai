"""Public-only security regression tests; no model or private file access."""
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

from .scope import require_fixture_scope


class PublicBoundary(unittest.TestCase):
    def test_default_profile_cannot_bypass_actions(self):
        with patch.dict(os.environ, {"GITHUB_ACTIONS":"true","VINCENT_CPU_PROFILE":"bounded"}):
            with self.assertRaisesRegex(ValueError,"private volume denied"):
                require_fixture_scope(False)
            require_fixture_scope(True)

    def test_public_profile_cannot_bypass_actions_flag(self):
        with patch.dict(os.environ, {"GITHUB_ACTIONS":"false","VINCENT_CPU_PROFILE":"github-public"}):
            with self.assertRaisesRegex(ValueError,"private volume denied"):
                require_fixture_scope(False)

    def test_public_fixture_cannot_reference_private_fingerprints(self):
        with patch.dict(os.environ, {"GITHUB_ACTIONS":"true"}):
            with self.assertRaisesRegex(ValueError,"external blocked fingerprints"):
                require_fixture_scope(True, plan={"blocked_hashes":"/not-read"})
            with self.assertRaisesRegex(ValueError,"workstation override"):
                require_fixture_scope(True, workstation_gib=8)

    def test_cli_denies_volume_before_plan_or_output_io(self):
        env = dict(os.environ, GITHUB_ACTIONS="true", VINCENT_CPU_PROFILE="bounded")
        for module in ("run","sweep"):
            with self.subTest(module=module):
                result = subprocess.run(
                    [sys.executable,"-m","experiments.v9b_round5."+module,
                     "--volume","/nonexistent-private-volume",
                     "--plan","/nonexistent-plan","--run","/nonexistent-output"],
                    env=env, capture_output=True, text=True, timeout=20)
                self.assertNotEqual(result.returncode,0)
                self.assertIn("private volume denied on GitHub Actions",result.stderr)
                self.assertNotIn("FileNotFoundError",result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)

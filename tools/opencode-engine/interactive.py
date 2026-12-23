#!/usr/bin/env python3
"""Write an opt-in V2 config overlay and launch the installed interactive OpenCode."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from models import discover
from vincent_profile import ROOT, profile


def research_branch():
    try:
        branch = subprocess.check_output(["git", "branch", "--show-current"],
                                         text=True, stderr=subprocess.DEVNULL, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return False
    return branch.strip().startswith("research/")


def main():
    if any(arg.split("=", 1)[0] in {"--auto", "--yolo", "--dangerously-skip-permissions"}
           for arg in sys.argv[1:]):
        raise SystemExit("Vincent interactive tools require explicit shell and edit approvals")
    allowed = discover()
    if not allowed:
        raise SystemExit("No verified zero-price model available")
    candidate = ROOT / "opencode"
    binary = str(candidate) if candidate.is_file() else shutil.which("opencode")
    if not binary or subprocess.check_output([binary, "--version"], text=True, timeout=15).strip() != "opencode v2.6.7":
        raise SystemExit("OpenCode v2.6.7 is required")
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix="vincent-profile-") as directory:
        config = Path(directory) / "opencode.json"
        config.write_text(json.dumps(profile(allowed=allowed, allow_edits=research_branch()), indent=2))
        env = os.environ | {"OPENCODE_CONFIG": str(config), "OPENCODE_CONFIG_PROJECT_DISABLE": "1"}
        env.pop("OPENCODE_CONFIG_CONTENT", None)
        args = sys.argv[1:]
        # serve already starts its own server and v2.6.7 rejects --standalone for it.
        command = [binary, *args] if args[:1] == ["serve"] else [binary, "--standalone", *args]
        raise SystemExit(subprocess.call(command, env=env))


if __name__ == "__main__":
    main()

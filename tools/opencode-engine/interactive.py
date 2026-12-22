#!/usr/bin/env python3
"""Write an opt-in V2 config overlay and launch the installed interactive OpenCode."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from models import PRIMARY, discover
from vincent_profile import ROOT, profile


def main():
    allowed = discover()
    if PRIMARY not in allowed:
        raise SystemExit("Primary model unavailable at verified zero price")
    candidate = ROOT / "opencode"
    binary = str(candidate) if candidate.is_file() else shutil.which("opencode")
    if not binary or subprocess.check_output([binary, "--version"], text=True, timeout=15).strip() != "opencode v2.6.7":
        raise SystemExit("OpenCode v2.6.7 is required")
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix="vincent-profile-") as directory:
        config = Path(directory) / "opencode.json"
        config.write_text(json.dumps(profile(allowed=allowed), indent=2))
        env = os.environ | {"OPENCODE_CONFIG": str(config)}
        raise SystemExit(subprocess.call([binary, "--standalone", *sys.argv[1:]], env=env))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Launch the managed v2.6.7 profile with a canonical, user-selected workspace."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from models import CANDIDATES, discover
from vincent_profile import ROOT, profile, rule


def git_value(*args, cwd=None):
    try:
        return subprocess.check_output(["git", *args], cwd=cwd, text=True,
                                       stderr=subprocess.DEVNULL, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def select_workspace(explicit=None):
    root = git_value("rev-parse", "--show-toplevel") if explicit is None else explicit
    if not root:
        raise SystemExit("Open a Git checkout or pass --workspace DIRECTORY")
    path = Path(root).expanduser().resolve(strict=True)
    protected = {Path.home().resolve(), Path("/"), *(Path(p) for p in ("/etc", "/proc", "/sys", "/dev"))}
    if (not path.is_dir() or path in protected or any(path.is_relative_to(p) for p in protected
                                                      if p not in (Path("/"), Path.home().resolve()))
            or any(part in {".git", ".ssh", ".config", ".local", "checkpoints"} for part in path.parts)
            or any(c in str(path) for c in "*?\\\r\n")):
        raise SystemExit("Choose a specific project directory")
    return path


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--workspace")
    parser.add_argument("--diagnose", action="store_true")
    options, args = parser.parse_known_args()
    if any(arg.split("=", 1)[0] in {"--auto", "--yolo", "--dangerously-skip-permissions", "--server"}
           for arg in args):
        raise SystemExit("Vincent uses its own runtime with explicit shell and edit approvals")
    try:
        workspace = select_workspace(options.workspace)
    except OSError:
        raise SystemExit("Workspace is unavailable") from None
    candidate = ROOT / "opencode"
    binary = str(candidate) if candidate.is_file() else shutil.which("opencode")
    if not binary or subprocess.check_output([binary, "--version"], text=True, timeout=15).strip() != "opencode v2.6.7":
        raise SystemExit("OpenCode v2.6.7 is required")
    allowed = CANDIDATES if options.diagnose else discover()
    if not allowed:
        raise SystemExit("No verified zero-price model available")
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix="vincent-profile-") as directory:
        config = Path(directory) / "opencode.json"
        branch = git_value("branch", "--show-current", cwd=workspace)
        settings = profile(allowed=allowed, allow_edits=branch.startswith("research/"), workspace=str(workspace))
        if options.diagnose:
            settings["policies"].extend((rule("mcp.use", "deny"), rule("plugin.use", "deny"),
                                        rule("plugin.use", "allow", str(ROOT / "plugin"))))
        config.write_text(json.dumps(settings, indent=2))
        env = os.environ | {"OPENCODE_CONFIG": str(config), "OPENCODE_CONFIG_PROJECT_DISABLE": "1"}
        env.pop("OPENCODE_CONFIG_CONTENT", None)
        env["PATH"] = str(ROOT) + os.pathsep + env.get("PATH", os.defpath)
        env["GH_REPO"] = "ahmednabeelshah/vincent-ai"
        env["GH_PROMPT_DISABLED"] = "1"
        if options.diagnose:
            from diagnostic import diagnose
            raise SystemExit(diagnose(binary, workspace, env, branch, Path(directory)))
        # serve already starts a private server and v2.6.7 rejects --standalone for it.
        command = [binary, *args] if args[:1] == ["serve"] else [binary, "--standalone", *args]
        raise SystemExit(subprocess.call(command, env=env, cwd=workspace))


if __name__ == "__main__":
    main()

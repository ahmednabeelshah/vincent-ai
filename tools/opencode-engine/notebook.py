"""Render exact, reviewable Databricks CPU notebook source. No remote client."""
import argparse
import json
from pathlib import Path
import re

from runner import git
from state import digest, safe_path

HEX = re.compile(r"[a-f0-9]{64}\Z")
VOLUME = re.compile(r"/Volumes/(?:[A-Za-z0-9_-]+/){3}[A-Za-z0-9_-]+\Z")
SPEC_KEYS = {"driver", "protocol", "parent_path", "parent_manifest", "output_checkpoint",
             "start_step", "end_step", "deadline_seconds"}
TEMPLATE = '''# Databricks notebook source
"""Generated from an exact Vincent CPU session plan. Requires protected admission."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

SPEC = json.loads({spec!r})
DRIVER_SHA256 = {source!r}

def run():
    if os.environ.get("GITHUB_ACTIONS") == "true" or not os.environ.get("DATABRICKS_RUNTIME_VERSION"):
        raise RuntimeError("private Databricks runner required")
    root = next(p for p in (Path.cwd(), *Path.cwd().parents)
                if (p / "bridge/checkpoint_custody.py").is_file())
    driver = root / SPEC["driver"]
    if driver.resolve() != driver or hashlib.sha256(driver.read_bytes()).hexdigest() != DRIVER_SHA256:
        raise RuntimeError("driver identity mismatch")
    if Path(SPEC["output_checkpoint"]).exists():
        raise RuntimeError("output namespace is occupied")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    with tempfile.TemporaryDirectory(prefix="vincent-session-") as scratch:
        request = Path(scratch) / "request.json"
        result = Path(scratch) / "result.json"
        request.write_text(json.dumps(SPEC, sort_keys=True))
        child = subprocess.Popen(
            [sys.executable, str(driver), "--vincent-session", str(request), "--result", str(result)],
            cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, start_new_session=True,
        )
        try:
            if child.wait(timeout=SPEC["deadline_seconds"]) != 0:
                raise RuntimeError("session driver failed")
        except BaseException:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
            raise
        if not result.is_file() or result.is_symlink() or result.stat().st_size > 8192:
            raise RuntimeError("missing or oversized application receipt")
        report = json.loads(result.read_text())
    if (report.get("schema") != "vincent-opencode-cpu-session-v1"
            or report.get("validation") != "PASS"
            or any(report.get(key) != SPEC[key] for key in
                   ("parent_manifest", "output_checkpoint", "protocol", "start_step", "end_step"))):
        raise RuntimeError("application receipt mismatch")
    return report

dbutils.notebook.exit(json.dumps(run(), sort_keys=True))
'''


def render(repo, commit, spec):
    if (not isinstance(spec, dict) or set(spec) != SPEC_KEYS
            or not safe_path(spec["driver"]) or not spec["driver"].endswith(".py")
            or not all(isinstance(spec[k], str) and HEX.fullmatch(spec[k]) for k in ("protocol", "parent_manifest"))
            or not all(isinstance(spec[k], str) and VOLUME.fullmatch(spec[k]) for k in ("parent_path", "output_checkpoint"))
            or spec["parent_path"].rsplit("/", 1)[0] == spec["output_checkpoint"].rsplit("/", 1)[0]
            or not all(type(spec[k]) is int for k in ("start_step", "end_step", "deadline_seconds"))
            or not 0 <= spec["start_step"] < spec["end_step"] <= spec["start_step"] + 10000
            or not 1 <= spec["deadline_seconds"] <= 1800):
        raise ValueError("Invalid CPU session protocol")
    if not re.fullmatch(r"[a-f0-9]{40}", commit):
        raise ValueError("An exact driver source commit is required")
    driver_record = git(repo, "ls-tree", commit, "--", spec["driver"]).split()
    if len(driver_record) != 4 or driver_record[:2] not in ([b"100644", b"blob"], [b"100755", b"blob"]):
        raise ValueError("Driver must be a tracked regular file")
    source = digest(git(repo, "cat-file", "blob", driver_record[2].decode("ascii")))
    return TEMPLATE.format(spec=json.dumps(spec, sort_keys=True), source=source)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("commit")
    parser.add_argument("protocol", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    expected = re.fullmatch(r"notebooks/research/cpu_[A-Za-z0-9_-]+\.py", args.output.as_posix())
    if not expected or not git(Path.cwd(), "branch", "--show-current").decode().startswith("research/"):
        parser.error("Render a new CPU notebook on a research/ branch")
    if args.output.parent.resolve() != Path.cwd() / "notebooks/research":
        parser.error("Notebook directory must resolve inside the checkout")
    raw = render(Path.cwd(), args.commit, json.loads(args.protocol.read_text()))
    with args.output.open("x") as f:
        f.write(raw)
    print(digest(raw.encode()))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Vincent's OpenCode queue, handoff and preregistration entry point."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from experiment import adjudicate, register
from models import discover
from runner import git, work
from state import State, digest


def load(path):
    with open(path, encoding="utf-8") as source:
        raw = source.read(128 * 1024 + 1)
    if len(raw) > 128 * 1024:
        raise ValueError("Input exceeds document budget")
    return json.loads(raw)


def show(value):
    print(json.dumps(value, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--state", type=Path)
    parser.add_argument("--opencode")
    sub = parser.add_subparsers(dest="action", required=True)
    add = sub.add_parser("add")
    add.add_argument("plan")
    add.add_argument("--public-source", action="store_true", required=True)
    run = sub.add_parser("work")
    run.add_argument("--watch", action="store_true")
    sub.add_parser("handoff")
    sub.add_parser("models")
    remember = sub.add_parser("remember")
    remember.add_argument("topic")
    remember.add_argument("receipt")
    preregister = sub.add_parser("register")
    preregister.add_argument("protocol")
    assess = sub.add_parser("assess")
    assess.add_argument("experiment")
    assess.add_argument("observations")
    args = parser.parse_args()

    os.umask(0o077)
    if args.action == "models":
        show(discover())
        return
    repo = Path(git(args.repo, "rev-parse", "--show-toplevel").decode().strip())
    branch = git(repo, "branch", "--show-current").decode().strip()
    commit = git(repo, "rev-parse", "HEAD").decode().strip()
    if args.action in {"add", "work"} and not branch.startswith("research/"):
        parser.error("Use an isolated research/ branch")
    app_state = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / "vincent-opencode"
    state_dir = (args.state or app_state / digest(str(repo).encode())[:24]).resolve()
    state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if state_dir.stat().st_mode & 0o077:
        parser.error("The engine state directory must be private (0700)")
    state = State(state_dir / "journal.sqlite")
    if args.action == "add":
        print(state.add(commit, load(args.plan)))
    elif args.action == "handoff":
        show(state.handoff())
    elif args.action == "remember":
        state.remember(commit, args.topic, load(args.receipt))
    elif args.action == "register":
        spec = load(args.protocol)
        if not re.fullmatch("[a-f0-9]{40}", spec["commit"]):
            parser.error("Preregistration requires an immutable source SHA")
        git(repo, "cat-file", "-e", spec["commit"] + "^{commit}")
        print(register(state, spec))
    elif args.action == "assess":
        row = state.db.execute("SELECT spec FROM experiments WHERE id=?", (args.experiment,)).fetchone()
        if not row:
            parser.error("Experiment preregistration unavailable")
        show(adjudicate(state, args.experiment, json.loads(row[0]), load(args.observations)))
    else:
        installed = Path(__file__).resolve().parent / "opencode"
        path = args.opencode or (str(installed) if installed.exists() else shutil.which("opencode"))
        if not path:
            parser.error("OpenCode v2.6.7 is required")
        binary = Path(path).resolve(strict=True)
        version = subprocess.check_output([binary, "--version"], text=True, timeout=15).strip()
        if version != "opencode v2.6.7":
            parser.error("OpenCode must report v2.6.7")
        while True:
            if not work(state, repo, binary, state_dir / "runs"):
                if not args.watch:
                    break
                time.sleep(30)


if __name__ == "__main__":
    main()

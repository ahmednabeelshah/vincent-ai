"""Command-line entry point for Vincent's local Aider-backed coding engine."""
from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path

from .engine import CodingConfig, CodingEngine
from .patch_engine import StructuredPatchEngine


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run an isolated Vincent autonomous coding cycle.")
    ap.add_argument("--repo", default=".", help="Git repository root")
    ap.add_argument("--task", required=True, help="Coding task")
    ap.add_argument("--model", required=True, help="Aider: ollama_chat/<tag>; patch route: Ollama tag or PocketPal model ID")
    ap.add_argument("--provider", choices=("ollama", "pocketpal"), default="ollama", help="Inference API for direct patch route")
    ap.add_argument("--editor", choices=("aider", "patch"), default="aider", help="Editing route: Aider or direct structured patch")
    ap.add_argument("--ollama-base-url", "--api-base-url", dest="ollama_base_url", default="http://127.0.0.1:11434")
    ap.add_argument("--test-cmd", default="python -m pytest -q")
    ap.add_argument("--file", action="append", default=[], help="Allowed implementation file; repeat for multi-file tasks")
    ap.add_argument("--repair-cycles", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--publish", action="store_true", help="Push feature branch and open a draft PR")
    ap.add_argument("--allow-test-edits", action="store_true",
                    help="Permit edits to existing tests; off by default")
    ap.add_argument("--remove-worktree", action="store_true")
    args = ap.parse_args(argv)
    if args.repair_cycles < 0 or args.repair_cycles > 4:
        ap.error("--repair-cycles must be between 0 and 4")
    if args.timeout < 30 or args.timeout > 1800:
        ap.error("--timeout must be between 30 and 1800 seconds")
    if args.editor == "aider" and args.provider != "ollama":
        ap.error("PocketPal is supported by --editor patch only.")
    config = CodingConfig(
        model=args.model,
        provider=args.provider,
        ollama_base_url=args.ollama_base_url,
        test_command=tuple(shlex.split(args.test_cmd)),
        max_repair_cycles=args.repair_cycles,
        total_timeout_seconds=args.timeout,
        publish=args.publish,
        allow_test_edits=args.allow_test_edits,
        editable_files=tuple(args.file),
        keep_worktree=not args.remove_worktree,
    )
    engine = CodingEngine(config) if args.editor == "aider" else StructuredPatchEngine(config)
    result = engine.run(Path(args.repo), args.task)
    print(json.dumps(result.to_dict(), indent=2))
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

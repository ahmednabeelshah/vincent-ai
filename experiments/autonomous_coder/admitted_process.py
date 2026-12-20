"""Apply Vincent's reviewed GitHub CPU admission before exec'ing a child process."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from experiments.v9b_engine.resources import enter

def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: admitted_process.py COMMAND [ARG ...]")
    receipt = enter(4)
    receipt_path = os.environ.get("VINCENT_CPU_ADMISSION_RECEIPT")
    if receipt_path:
        Path(receipt_path).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    command = sys.argv[1:]
    os.execvp(command[0], command)

if __name__ == "__main__":
    main()

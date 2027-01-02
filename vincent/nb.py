"""Notebook helpers: widgets work on Databricks (dbutils) and fall back to env vars / defaults locally."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def widget(name: str, default: str = "") -> str:
    try:
        dbutils = __builtins__["dbutils"] if isinstance(__builtins__, dict) else __builtins__.dbutils  # type: ignore[attr-defined]
        try:
            dbutils.widgets.text(name, default)
        except Exception:  # noqa: BLE001 - already defined
            pass
        return dbutils.widgets.get(name)
    except Exception:  # noqa: BLE001 - not on Databricks
        return os.environ.get(name, default)


def flag(name: str, default: str = "true") -> bool:
    return widget(name, default).strip().lower() in ("1", "true", "yes")


def setup(repo: str = "") -> Path:
    root = Path(repo or widget("REPO", str(Path.cwd()))).resolve()
    for cand in (root, root.parent):
        if (cand / "vincent").is_dir():
            sys.path.insert(0, str(cand))
            return cand
    raise FileNotFoundError(f"vincent package not found under {root}; set the REPO widget to the repo checkout")

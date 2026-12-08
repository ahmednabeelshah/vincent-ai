#!/usr/bin/env python3
"""Diagnose Vincent's Databricks model-serving authorization (HTTP 401/403) without exposing secrets.

Typical owner use against the PRODUCTION Vercel variables (values stay on your machine):

    vercel env pull .env.vercel.production --environment=production
    python scripts/provider_diagnostics.py --env-file .env.vercel.production --probe
    rm .env.vercel.production

--probe   free management GETs only (identity, endpoint list/state/permissions)
--invoke  1-token chat call per endpoint; BILLED for pay-per-token endpoints, so it also
          requires --allow-paid-inference (owner authorization).
Prints JSON. Never prints credential values, principal names or raw response bodies.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vincent.providers.diagnostics import diagnose  # noqa: E402


def read_env_file(path: Path) -> dict:
    env = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] == '"':
            # `vercel env pull` double-quotes every value and escapes control characters, so a
            # trailing newline pasted into the Vercel UI arrives here as the two characters \n.
            v = re.sub(r'\\(.)', lambda m: {"n": "\n", "r": "\r", "t": "\t"}.get(m.group(1), m.group(1)), v[1:-1])
        elif len(v) >= 2 and v[0] == v[-1] == "'":
            v = v[1:-1]
        env[k] = v
    return env


def registry_endpoints() -> list:
    import orchestrator
    return sorted({s["id"] for s in orchestrator.REGISTRY.values() if s["provider"] == "databricks"})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env-file", type=Path, help="dotenv file (e.g. from `vercel env pull`); default: process env")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--invoke", action="store_true")
    ap.add_argument("--allow-paid-inference", action="store_true")
    ap.add_argument("--endpoint", action="append", help="endpoint name (repeatable); default: Vincent registry")
    a = ap.parse_args(argv)
    env = read_env_file(a.env_file) if a.env_file else dict(os.environ)
    endpoints = a.endpoint or registry_endpoints()
    rep = diagnose(env, endpoints, probe=a.probe or a.invoke, invoke=a.invoke, allow_paid=a.allow_paid_inference)
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0 if rep["verdict"]["status"] in ("ok", "static_only") else 1


if __name__ == "__main__":
    sys.exit(main())

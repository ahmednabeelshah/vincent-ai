"""Importable CI test runner entrypoint for Phase 3 Autonomous Scientist.

Replaces `python - <<'PY'` heredocs so `multiprocessing` `spawn` always resolves
a real importable module entrypoint instead of `<stdin>`.
"""
from __future__ import annotations

import json
import sys
import unittest

from experiments.v9b_engine.resources import enter


def main() -> int:
    print("SCIENTIST_RESOURCE", json.dumps(enter(threads=2)), flush=True)
    suite = unittest.defaultTestLoader.loadTestsFromName("tests.test_autonomous_scientist")
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())

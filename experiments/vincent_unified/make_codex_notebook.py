"""Generate the private Databricks notebook that calls Codex's native bank dispatch diagnostic, and check it.

    python -m experiments.vincent_unified.make_codex_notebook            # write the notebook
    python -m experiments.vincent_unified.make_codex_notebook --check    # fail if the committed notebook is stale

Same envelope as the Claude notebooks (make_unified_notebooks.py, whose template is reused unchanged apart from the child
module name): every repository source file the private child can import is pinned by git blob SHA-1, the job refuses to run on
GitHub Actions, and the child runs in a subprocess with a hard deadline. The vendored Codex file is loaded by path, so it is added
to the pins explicitly together with its provenance lock.
"""
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.vincent_unified import make_unified_notebooks as base  # noqa: E402
from experiments.vincent_unified.codex_native_logic import DEFAULTS  # noqa: E402

GENERATOR = "experiments/vincent_unified/make_codex_notebook.py"
EXTRA = ["experiments/vincent_unified/codex_native_diagnostic.py", "experiments/vincent_unified/codex_native_diagnostic.lock.json"]
IMPORTS = ["experiments.vincent_unified.codex_native_child", "experiments.vincent_unified.codex_native_logic",
           "experiments.vincent_b.convert", *[m for m in base.IMPORTS if m != base.ENTRY]]
SPEC = dict(path="notebooks/research/cpu_codex_native_dispatch_diagnostic.py", token="CODEX_NATIVE_DISPATCH_DIAGNOSTIC",
            doc="Private actual-parent read-only bank dispatch diagnostic (Codex), restored then promoted in memory. Zero optimizer steps.",
            config=dict(DEFAULTS))


def import_closure() -> dict:
    sys.path.insert(0, str(ROOT))
    for name in IMPORTS:
        importlib.import_module(name)
    real = os.path.realpath(ROOT)
    files = set(EXTRA)
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if f and os.path.isabs(f) and os.path.realpath(f).startswith(real + os.sep):
            files.add(os.path.relpath(os.path.realpath(f), real).replace(os.sep, "/"))
    files = {p for p in files if p.startswith(("bridge/", "experiments/", "vincent/"))
             and p not in (GENERATOR, base.GENERATOR)}
    return {p: base.blob_sha1((ROOT / p).read_bytes()) for p in sorted(files)}


def render(pins: dict) -> str:
    text = base.TEMPLATE.replace("unified_native_child", "codex_native_child")
    return (text.replace("@DOC@", SPEC["doc"]).replace("@PINS@", json.dumps(pins, sort_keys=True, separators=(",", ":")))
            .replace("@CONFIG@", json.dumps(SPEC["config"], sort_keys=True)).replace("@MODE@", "dispatch")
            .replace("@TOKEN@", SPEC["token"]))


def main(argv=None) -> int:
    check = "--check" in (argv if argv is not None else sys.argv[1:])
    pins = import_closure()
    text = render(pins)
    path = ROOT / SPEC["path"]
    if check:
        if not path.is_file() or path.read_text() != text:
            print(json.dumps({"stale": [SPEC["path"]]}))
            return 1
    else:
        path.write_text(text)
    print(json.dumps({"pinned_files": len(pins), "notebook": SPEC["path"], "checked": check,
                      "notebook_sha256": hashlib.sha256(text.encode()).hexdigest()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Generate the two notebook entrypoints from one reviewed adapter contract."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = ROOT / "notebooks" / "v11_round2"
SETUP = '''import json
from pathlib import Path
import sys

dbutils.widgets.text("vincent_git_root", "")
dbutils.widgets.text("reviewed_plan_path", "")
dbutils.widgets.text("reviewed_plan_sha256", "")
dbutils.widgets.dropdown("stage", "preflight", ["preflight", "train", "evaluate", "capability"])
specified = dbutils.widgets.get("vincent_git_root").strip()
cwd = Path.cwd()
roots = (Path(specified),) if specified else (cwd, *cwd.parents)
root = next((p for p in roots if (p / "vincent/v11_round2/databricks.py").is_file()), None)
if root is None:
    raise RuntimeError("Pinned Vincent Git source is required")
sys.path.insert(0, str(root.resolve()))
from vincent.v11_round2.databricks import run_reviewed_round2
'''


def notebook(device):
    report = f'''report = run_reviewed_round2(
    dbutils.widgets.get("reviewed_plan_path"),
    dbutils.widgets.get("reviewed_plan_sha256"),
    dbutils.widgets.get("stage"),
    expected_device={device!r},
)
'''
    sources = ("%pip install numba\n", "dbutils.library.restartPython()\n", SETUP, report,
               "dbutils.notebook.exit(json.dumps(report, sort_keys=True, allow_nan=False))\n")
    return {"cells": [{"cell_type": "code", "execution_count": None, "id": f"round2-{i}",
                       "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}
                      for i, src in enumerate(sources)],
            "metadata": {"language_info": {"name": "python"},
                         "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    for filename, device in (("01_round2_cpu.ipynb", "cpu"), ("02_round2_cuda.ipynb", "cuda")):
        (DIRECTORY / filename).write_text(json.dumps(notebook(device), indent=2) + "\n", encoding="utf-8")

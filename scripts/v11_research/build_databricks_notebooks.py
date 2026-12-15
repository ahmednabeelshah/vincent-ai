#!/usr/bin/env python3
"""Generate and verify the two Databricks research notebooks."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
NB_DIR = ROOT / "notebooks" / "v11_research"


def _code_cell(source: str, cell_id: str) -> Dict[str, Any]:
    lines = [line + "\n" for line in source.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "id": cell_id,
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def _md_cell(source: str, cell_id: str) -> Dict[str, Any]:
    lines = [line + "\n" for line in source.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": lines,
    }


def _wrap_notebook(cells: List[Dict[str, Any]], title: str) -> Dict[str, Any]:
    raw_sources = "\n---\n".join("".join(c["source"]) for c in cells)
    source_sha = hashlib.sha256(raw_sources.encode("utf-8")).hexdigest()
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
            "vincent_v11_research": {
                "title": title,
                "source_sha256": source_sha,
            },
        },
        "cells": cells,
    }


_SETUP = """import json
import sys
from pathlib import Path

dbutils.widgets.text("vincent_git_root", "")
root_value = dbutils.widgets.get("vincent_git_root")
cwd = Path.cwd()
candidates = (Path(root_value),) if root_value else (cwd, *cwd.parents)
root = next((p for p in candidates if p.is_absolute()
             and (p / "vincent/v11_research/experiments.py").is_file()), None)
if root is None:
    raise RuntimeError("Set vincent_git_root to the absolute path of the pinned Vincent Git checkout")
sys.path.insert(0, str(root))
"""


def build_cpu_screening_notebook() -> Dict[str, Any]:
    cells = [
        _md_cell("# V11 synthetic CPU screening\n\nRuns the governance audit and fixed synthetic controls on the driver.", "cpu-overview"),
        _code_cell(_SETUP, "cpu-setup"),
        _code_cell(
            "from vincent.v11_research.experiments import run_compute_matched_cpu_screening\n"
            "from vincent.v11_research.ledger_audit import build_complete_governance_ledger\n"
            "dbutils.widgets.text('screening_state_dir', '')\n"
            "state_value = dbutils.widgets.get('screening_state_dir')\n"
            "state_dir = Path(state_value) if state_value else None\n"
            "if state_dir is not None and (not state_dir.is_relative_to('/Volumes') or len(state_dir.parts) < 6\n"
            "                              or '..' in state_dir.parts or any(p.is_symlink() for p in (state_dir, *state_dir.parents))):\n"
            "    raise ValueError('Use a dedicated private Volume directory for screening state')\n"
            "config = json.loads((root / 'configs/v11_research/v11_cpu_screening_config.json').read_text())\n"
            "ledger = build_complete_governance_ledger()\n"
            "results = run_compute_matched_cpu_screening(seeds=config['seeds'],\n"
            "    max_steps=config['max_steps_per_arm'], state_dir=state_dir)\n",
            "cpu-screen",
        ),
        _code_cell(
            "CONSOLIDATED_RESULTS = {'ledger_sha256': ledger['ledger_sha256'], 'screening': results}\n"
            "print(json.dumps(CONSOLIDATED_RESULTS, indent=2, sort_keys=True, allow_nan=False))\n",
            "cpu-results",
        ),
    ]
    return _wrap_notebook(cells, "Vincent V11 synthetic CPU screening")


def build_a10g_training_notebook() -> Dict[str, Any]:
    cells = [
        _md_cell(
            "# V11 A10G research preflight\n\n"
            "Use Databricks ML Runtime with PyTorch and the pinned Vincent Git checkout. "
            "The reviewed Jobs entrypoint at notebooks/54_vincent_v11_execution.py owns training and evaluation. "
            "Its plan and single-writer volume journal bind both stages to the same parent and checkpoint.",
            "gpu-overview",
        ),
        _code_cell(_SETUP, "gpu-setup"),
        _code_cell(
            "from vincent.v11_research.torch_v11_adapter import inspect_torch_preflight, run_reviewed_a10g_stage\n"
            "dbutils.widgets.text('reviewed_plan_path', '')\n"
            "dbutils.widgets.text('reviewed_plan_sha256', '')\n"
            "plan_path = dbutils.widgets.get('reviewed_plan_path')\n"
            "plan_sha = dbutils.widgets.get('reviewed_plan_sha256')\n"
            "if bool(plan_path) != bool(plan_sha):\n"
            "    raise ValueError('Both reviewed plan pins are required')\n"
            "receipt = (run_reviewed_a10g_stage(Path(plan_path), plan_sha, 'preflight')\n"
            "           if plan_path else inspect_torch_preflight())\n",
            "gpu-preflight",
        ),
        _code_cell(
            "CONSOLIDATED_RESULTS = receipt\n"
            "print(json.dumps(CONSOLIDATED_RESULTS, indent=2, sort_keys=True, allow_nan=False))\n",
            "gpu-results",
        ),
    ]
    return _wrap_notebook(cells, "Vincent V11 reviewed A10G preflight")


def validate_notebook_contract(nb: Dict[str, Any], name: str) -> Dict[str, Any]:
    cells = nb["cells"]
    if (nb.get("nbformat"), nb.get("nbformat_minor")) != (4, 5) or len(cells) != 4:
        raise ValueError(f"{name}: unexpected notebook format")
    joined = "\n---\n".join("".join(cell["source"]) for cell in cells)
    digest = hashlib.sha256(joined.encode("utf-8")).hexdigest()
    if digest != nb["metadata"]["vincent_v11_research"]["source_sha256"]:
        raise ValueError(f"{name}: source checksum mismatch")
    for cell in cells:
        if cell["cell_type"] == "code":
            if cell["outputs"] or cell["execution_count"] is not None:
                raise ValueError(f"{name}: checked-in execution state")
            ast.parse("".join(cell["source"]), filename=f"{name}:{cell['id']}")
    if "CONSOLIDATED_RESULTS" not in "".join(cells[-1]["source"]):
        raise ValueError(f"{name}: final cell must emit the results")
    return {"notebook": name, "source_sha256": digest}


def build_all_notebooks() -> List[Dict[str, Any]]:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        ("01_v11_cpu_first_screening_and_audit.ipynb", build_cpu_screening_notebook()),
        ("02_v11_a10g_resumable_distillation_and_eval.ipynb", build_a10g_training_notebook()),
    ]
    receipts = []
    for fname, nb in specs:
        rec = validate_notebook_contract(nb, fname)
        out_path = NB_DIR / fname
        out_path.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
        rec["path"] = str(out_path.relative_to(ROOT))
        rec["bytes"] = out_path.stat().st_size
        receipts.append(rec)
    return receipts


if __name__ == "__main__":
    print(json.dumps(build_all_notebooks(), indent=2))

"""License / provider-terms gate. Every teacher or student used for distillation or fine-tuning must be registered in
`licenses.yaml` with explicit `training_use` and `output_distillation` fields. Unknown or restricted entries are BLOCKED
by default (fail-closed). The yaml records the *claim and the source to verify*; a human must set `verified_on` before the
gate passes in `strict=True` mode (used by the Databricks notebooks). This file is not legal advice."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import yaml

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "licenses.yaml"


class LicenseError(PermissionError):
    pass


@dataclass
class Decision:
    model: str
    allowed: bool
    reason: str


def load(path: Path = DEFAULT_PATH) -> Dict[str, dict]:
    return yaml.safe_load(Path(path).read_text())["models"]


def check_teacher(name: str, registry: Optional[Dict[str, dict]] = None, strict: bool = False) -> Decision:
    reg = registry if registry is not None else load()
    e = reg.get(name)
    if e is None:
        return Decision(name, False, "not registered (unknown terms are blocked)")
    if e.get("output_distillation") != "allowed":
        return Decision(name, False, f"output_distillation={e.get('output_distillation')}: {e.get('notes', '')}".strip())
    if strict and not e.get("verified_on"):
        return Decision(name, False, "terms not yet human-verified (set verified_on in licenses.yaml)")
    return Decision(name, True, f"license={e.get('license')}")


def check_student(name: str, registry: Optional[Dict[str, dict]] = None, strict: bool = False) -> Decision:
    reg = registry if registry is not None else load()
    e = reg.get(name)
    if e is None:
        return Decision(name, False, "not registered")
    if e.get("training_use") != "allowed":
        return Decision(name, False, f"training_use={e.get('training_use')}")
    if strict and not e.get("verified_on"):
        return Decision(name, False, "terms not yet human-verified")
    return Decision(name, True, f"license={e.get('license')}")


def load_datasets(path: Path = DEFAULT_PATH) -> Dict[str, dict]:
    return yaml.safe_load(Path(path).read_text()).get("datasets") or {}


def check_dataset(name: str, registry: Optional[Dict[str, dict]] = None, strict: bool = False) -> Decision:
    """Row-source provenance gate for training data (fail-closed like the model gates)."""
    reg = registry if registry is not None else load_datasets()
    e = reg.get(name)
    if e is None:
        return Decision(name, False, "data source not registered (unknown terms are blocked; nothing verified)")
    if e.get("training_use") != "allowed":
        return Decision(name, False, f"training_use={e.get('training_use')}")
    if strict and not e.get("verified_on"):
        return Decision(name, False, "data source terms not yet human-verified")
    return Decision(name, True, f"license={e.get('license')}")


def require_teachers(names: List[str], strict: bool = False, registry=None) -> List[Decision]:
    ds = [check_teacher(n, registry, strict) for n in names]
    bad = [d for d in ds if not d.allowed]
    if bad:
        raise LicenseError("; ".join(f"{d.model}: {d.reason}" for d in bad))
    return ds

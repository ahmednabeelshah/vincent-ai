"""Vincent datafactory package (lazy exports so stdlib submodules need no numpy)."""
from __future__ import annotations

__all__ = ["Deduper", "Decontaminator", "process"]


def __getattr__(name: str):
    if name == "Deduper":
        from .dedupe import Deduper
        return Deduper
    if name == "Decontaminator":
        from .decontam import Decontaminator
        return Decontaminator
    if name == "process":
        from .pipeline import process
        return process
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

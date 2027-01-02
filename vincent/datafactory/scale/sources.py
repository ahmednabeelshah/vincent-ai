"""Source-license gate for data (fail-closed), mirroring :mod:`vincent.licensing` for models.

A *source* is where records come from (a generator family, a crawled corpus, a teacher model's outputs). Each source
must be registered with an SPDX-style license and that license must be on the training allow-list. Records whose
provenance names a teacher model are additionally passed through :func:`vincent.licensing.check_teacher`, so
distilled data inherits the model-terms gate. Unknown source => blocked. Not legal advice.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import yaml

from ...licensing import Decision, check_teacher

# Licenses whose terms permit use as ML training data (attribution recorded in provenance).
ALLOWED_LICENSES = frozenset({"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "CC0-1.0", "CC-BY-4.0", "Unlicense",
                              "ISC", "PSF-2.0"})
# Known but needing human review (share-alike / non-commercial / copyleft / no-derivatives): blocked by default.
REVIEW_LICENSES = frozenset({"CC-BY-SA-4.0", "CC-BY-NC-4.0", "CC-BY-NC-SA-4.0", "CC-BY-ND-4.0", "GPL-3.0", "AGPL-3.0",
                             "LGPL-3.0", "ODbL-1.0"})

DEFAULT_SOURCES: Dict[str, dict] = {
    "synthetic:vincent-generators": {"license": "MIT", "notes": "programmatic generators in this repo"},
}


class SourceRegistry:
    def __init__(self, sources: Optional[Dict[str, dict]] = None, allowed=ALLOWED_LICENSES):
        self.sources = dict(DEFAULT_SOURCES if sources is None else sources)
        self.allowed = frozenset(allowed)

    @classmethod
    def from_yaml(cls, path: Path) -> "SourceRegistry":
        return cls(yaml.safe_load(Path(path).read_text())["sources"])

    def register(self, name: str, license: str, **meta) -> None:
        self.sources[name] = {"license": license, **meta}

    def license_of(self, source: str) -> Optional[str]:
        e = self.sources.get(source)
        return e.get("license") if e else None

    def check(self, source: str, declared_license: Optional[str] = None, teacher: Optional[str] = None,
              model_registry: Optional[Dict[str, dict]] = None) -> Decision:
        e = self.sources.get(source)
        if e is None:
            return Decision(source, False, "source not registered (unknown sources are blocked)")
        lic = e.get("license")
        if declared_license is not None and declared_license != lic:
            return Decision(source, False, f"declared license {declared_license} != registered {lic}")
        if lic in REVIEW_LICENSES:
            return Decision(source, False, f"license {lic} requires human review")
        if lic not in self.allowed:
            return Decision(source, False, f"license {lic} not on allow-list")
        if teacher:
            d = check_teacher(teacher, model_registry)
            if not d.allowed:
                return Decision(source, False, f"teacher {teacher}: {d.reason}")
        return Decision(source, True, f"license={lic}")

"""Pre-registered hypothesis and experiment specification from the ranked candidates. Deterministic: the same ledger and catalog give the same spec.
A spec is a proposal for the owner's controller to admit; it contains no submission and no credentials."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence

from . import rank


def propose(chain: Sequence[Dict[str, Any]], catalog: Dict[str, Dict[str, Any]], *, top: int = 3, window: int = 3) -> Dict[str, Any]:
    stag = rank.stagnation(chain, window)
    cands = rank.priorities(chain, catalog)
    if stag["explore_new_family"]:
        tried = {r["mechanism"] for r in chain if r["scope"] == "native"}
        fresh = [c for c in cands if c["mechanism"] not in tried]
        cands = fresh + [c for c in cands if c["mechanism"] in tried]
    specs: List[Dict[str, Any]] = []
    for c in cands[:top]:
        meta = catalog[c["mechanism"]]
        spec = {"hypothesis": "%s raises %s above its matched null on held out generated tasks" % (c["mechanism"], "/".join(meta["targets"])),
                "mechanism": c["mechanism"], "family": c["family"], "targets": list(meta["targets"]),
                "arms": ["control", c["mechanism"], c["mechanism"] + "_null"], "scope": "native" if c["needs_native_confirmation"] or c["native_records"] else "standin_first",
                "success": {"min_gain_over_control": 0.03, "min_gain_over_null": 0.015, "guards": ["template_acc within 0.03", "retention_ce within 0.10", "generated accuracy not below control by more than 0.02"]},
                "futility": "stop only when below control on the target at the two preset milestones",
                "est_cost_s": c["cost_s"], "expected_gain": c["expected_gain"], "evidence": {"native": c["native_records"], "standin": c["standin_records"]},
                "never_repeat_checked": True, "submits_compute": False}
        spec["spec_id"] = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
        specs.append(spec)
    return {"ledger_head_stagnation": stag, "banned": rank.never_repeat(chain), "bottlenecks": rank.bottlenecks(chain), "specs": specs}

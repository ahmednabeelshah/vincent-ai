"""JSON Schema (draft 2020-12) of the ``vincent.rupaiyya.advisory/v1`` response body, plus a minimal validator.

* :func:`response_schema` is the single source of truth for the shape the Android app receives. The checked-in
  file ``docs/contracts/vincent.rupaiyya.advisory.v1.schema.json`` is generated from it (``python
  scripts/build_advisory_contract.py``; the package itself writes nothing) and a test keeps the two identical.
* :data:`REPORT_SCHEMA` describes the subset of a supervision report that :func:`.contract.build_payload` reads;
  the endpoint validates a report against it before building a payload, so a truncated or hand-edited report
  becomes a stable ``report_invalid`` error instead of a ``KeyError``.
* :func:`validate` implements only the keywords these schemas use (type, enum, const, properties, required,
  additionalProperties, items, minItems/maxItems, minLength/maxLength, pattern, minimum/maximum, $ref into
  ``$defs``, not). The server must not depend on the ``jsonschema`` package (it is not a runtime dependency);
  tests cross-check this validator against ``jsonschema`` when that package is installed.

The response schema is strict (``additionalProperties: false``) because it describes what *this server* emits:
a field that is not in the schema is a server bug and is refused before serving. Clients must still ignore
unknown fields, since v1 may gain additive fields (the schema is regenerated in the same change).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from .contract import CONTRACT, MAX_ITEMS

SCHEMA_ID = "urn:vincent:contract:vincent.rupaiyya.advisory:v1"
SCHEMA_PATH = Path(__file__).resolve().parents[3] / "docs" / "contracts" / "vincent.rupaiyya.advisory.v1.schema.json"
SEVERITIES = ["critical", "high", "medium", "low", "info"]
CAPABILITY_KEYS = ["place_orders", "cancel_or_amend_orders", "approve_or_reject_plans",
                   "modify_strategy_or_parameters", "write_rupaiyya_storage", "network_access"]
DEFECT_KEYS = ["entry_beyond_stop", "entry_beyond_tp1", "exit_label_sign_mismatch", "recorded_return_mismatch"]
JS_SAFE_INT = 9007199254740991


def _obj(props: Dict[str, Any], required: Optional[List[str]] = None, **extra: Any) -> Dict[str, Any]:
    return {"type": "object", "additionalProperties": False, "required": list(props) if required is None else required,
            "properties": props, **extra}


def _ref(name: str) -> Dict[str, str]:
    return {"$ref": f"#/$defs/{name}"}


def response_schema() -> Dict[str, Any]:
    defs = {
        "count": {"type": "integer", "minimum": 0, "maximum": JS_SAFE_INT},
        "epoch_ms": {"type": "integer", "minimum": 0, "maximum": JS_SAFE_INT,
                     "description": "Unix epoch milliseconds (UTC); fits a Kotlin Long and a JS number."},
        "display": {"type": ["string", "null"], "maxLength": 64,
                    "description": "Verified figure rounded for display. Render verbatim; null means undefined "
                                   "(e.g. no open positions) and must be shown as an em dash, never as 0."},
        "label": {"type": "string", "maxLength": 200},
        "text": {"type": "string", "maxLength": 2000},
        "severity": {"enum": SEVERITIES},
        "figure": _obj({"name": _ref("label"), "value": _ref("display"), "unit": {"type": "string", "maxLength": 32},
                        "verified": {"type": "boolean"}, "note": {"type": ["string", "null"], "maxLength": 500}},
                       description="One dual-computed figure: 'verified' is true only when two independent "
                                   "implementations agree."),
        "figures": {"type": "array", "maxItems": MAX_ITEMS, "items": _ref("figure")},
        "evidence": _obj({"name": _ref("label"), "value": _ref("display"), "unit": {"type": "string", "maxLength": 32},
                          "verified": {"type": "boolean"}}),
        "risk_warning": _obj({
            "id": {"type": "string", "pattern": "^[A-Za-z0-9][A-Za-z0-9_.:=+/-]{0,127}$"},
            "severity": _ref("severity"),
            "category": {"type": "string", "pattern": "^[a-z][a-z_]{0,31}$"},
            "title": _ref("label"), "explanation": _ref("text"), "what_to_review": _ref("text"),
            "evidence": {"type": "array", "maxItems": 10, "items": _ref("evidence")},
            "affected": _ref("count"), "verified": {"type": "boolean"}},
            description="An explainable, human-review warning. Never an instruction to trade."),
        "segment": _obj({"dimension": {"enum": ["symbol", "side", "close_reason"]}, "key": _ref("label"),
                         "trades": _ref("display"), "expectancy_r": _ref("display"), "win_rate_pct": _ref("display"),
                         "profit_factor": _ref("display"), "verified": {"type": "boolean"},
                         "sample_ok": {"type": "boolean"}}),
        "institutional_issue": _obj({"code": {"type": "string", "pattern": "^[a-z][a-z0-9_]{0,63}$"},
                                     "severity": {"enum": ["error", "warning"]}, "explanation": _ref("text")}),
    }
    meta = _obj({
        "contract": {"const": CONTRACT},
        "generated_at_ms": _ref("epoch_ms"), "as_of_ms": _ref("epoch_ms"), "stale_after_ms": _ref("epoch_ms"),
        "max_age_s": {"type": "integer", "minimum": 0, "maximum": 86400},
        "snapshot_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
        "source_rows": {"type": "object", "additionalProperties": _ref("count")},
        "boundary": {"const": "advisory_only"},
        "capabilities": _obj({k: {"const": False} for k in CAPABILITY_KEYS}),
        "verification": _obj({k: _ref("count") for k in ("figures", "agree", "defined", "disagree")}),
        "etag": {"type": "string", "pattern": "^[0-9a-f]{32}$"},
        "stale": {"type": "boolean"}, "served_at_ms": _ref("epoch_ms"), "age_ms": _ref("count"),
    })
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": SCHEMA_ID,
        "title": CONTRACT,
        "description": "Advisory-only supervision summary served by Vincent at GET /v1/rupaiyya/advisory. "
                       "Every number is a display string of a dual-verified figure; the payload contains no "
                       "account identifiers and no order, sizing or parameter fields. Generated by "
                       "vincent.quant.supervision.contract_schema; do not edit by hand.",
        "type": "object",
        "additionalProperties": False,
        "required": ["meta", "portfolio", "signal_quality", "execution_quality", "risk_warnings", "strategy_audit"],
        "properties": {
            "meta": meta,
            "portfolio": _obj({"figures": _ref("figures"), "blind_positions": _ref("count"),
                               "overdue_positions": _ref("count")}),
            "signal_quality": _obj({"segments": {"type": "array", "maxItems": MAX_ITEMS, "items": _ref("segment")},
                                    "segments_omitted": _ref("count"), "sample_ok": {"type": "boolean"}}),
            "execution_quality": _obj({"figures": _ref("figures"),
                                       "counts": {"type": "object", "additionalProperties": _ref("count")},
                                       "defects": _obj({k: _ref("count") for k in DEFECT_KEYS})}),
            "risk_warnings": {"type": "array", "maxItems": MAX_ITEMS, "items": _ref("risk_warning")},
            "strategy_audit": _obj({"figures": _ref("figures"), "excluded_trades": _ref("count")}),
            "institutional_book": _obj({
                "revision": _ref("count"), "as_of_ms": {"type": ["integer", "null"], "minimum": 0},
                "age_ms": {"type": "integer"}, "positions": _ref("count"),
                "equity": {"type": "string", "maxLength": 64},
                "issues": {"type": "array", "maxItems": MAX_ITEMS, "items": _ref("institutional_issue")},
                "verified": {"type": "boolean"}}, description="Optional additive v1 section."),
        },
        "$defs": defs,
    }


_FIG_IN = {"type": "object", "required": ["name", "display", "unit", "agree"],
           "properties": {"name": {"type": "string"}, "display": {"type": ["string", "null"]},
                          "unit": {"type": "string"}, "agree": {"type": "boolean"},
                          "note": {"type": ["string", "null"]}}}
_FIGS_IN = {"type": "array", "items": _FIG_IN}

REPORT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["boundary", "capabilities", "snapshot", "verification", "portfolio_risk", "execution_quality",
                 "attribution", "recommendations"],
    "properties": {
        "boundary": {"const": "advisory_only"},
        "capabilities": {"type": "object", "required": CAPABILITY_KEYS, "additionalProperties": {"const": False}},
        "snapshot": {"type": "object", "required": ["sha256", "as_of_ms", "counts"],
                     "properties": {"sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                                    "as_of_ms": {"type": "integer", "minimum": 0, "maximum": JS_SAFE_INT},
                                    "counts": {"type": "object", "additionalProperties": {"type": "integer", "minimum": 0}}}},
        "verification": {"type": "object", "required": ["figures", "agree", "defined", "disagree"],
                         "properties": {"figures": {"type": "integer"}, "agree": {"type": "integer"},
                                        "defined": {"type": "integer"}, "disagree": {"type": "array"}}},
        "portfolio_risk": {"type": "object", "required": ["figures", "blind", "overdue"],
                           "properties": {"figures": _FIGS_IN, "blind": {"type": "array"}, "overdue": {"type": "array"}}},
        "execution_quality": {"type": "object", "required": ["figures", "counts"],
                              "properties": {"figures": _FIGS_IN,
                                             "counts": {"type": "object", "additionalProperties": {"type": "integer", "minimum": 0}}}},
        "attribution": {"type": "object", "required": ["figures"],
                        "properties": {"figures": _FIGS_IN, "excluded": {"type": "array"}, "sample_ok": {"type": "boolean"},
                                       "groups": {"type": "object", "additionalProperties": {
                                           "type": "object", "additionalProperties": _FIGS_IN}}}},
        "issues": {"type": "array", "items": {"type": "object", "required": ["code"],
                                              "properties": {"code": {"type": "string"}}}},
        "recommendations": {"type": "array", "items": {
            "type": "object",
            "required": ["id", "severity", "category", "finding", "suggested_review", "evidence", "refs", "status"],
            "properties": {"id": {"type": "string"}, "severity": {"enum": SEVERITIES}, "category": {"type": "string"},
                           "finding": {"type": "string"}, "suggested_review": {"type": "string"},
                           "refs": {"type": "array"}, "status": {"enum": ["verified", "withheld_unverified"]},
                           "evidence": {"type": "array", "items": {
                               "type": "object", "required": ["name", "value", "unit", "agree"],
                               "properties": {"name": {"type": "string"}, "value": {"type": ["string", "null"]},
                                              "unit": {"type": "string"}, "agree": {"type": "boolean"}}}}}}},
    },
}

_TYPES = {"object": lambda v: isinstance(v, dict), "array": lambda v: isinstance(v, list),
          "string": lambda v: isinstance(v, str), "boolean": lambda v: isinstance(v, bool),
          "null": lambda v: v is None,
          "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
          "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)}


def validate(instance: Any, schema: Dict[str, Any], root: Optional[Dict[str, Any]] = None, path: str = "",
             limit: int = 20) -> List[str]:
    """Return up to ``limit`` error strings (empty list = valid) for the keyword subset documented above."""
    root = schema if root is None else root
    errs: List[str] = []

    def err(msg: str) -> None:
        if len(errs) < limit:
            errs.append(f"{path or '/'}: {msg}")

    if "$ref" in schema:
        ref = schema["$ref"]
        if not ref.startswith("#/$defs/"):
            return [f"{path or '/'}: unsupported $ref {ref}"]
        return validate(instance, root["$defs"][ref[len("#/$defs/"):]], root, path, limit)
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_TYPES[t](instance) for t in types):
            err(f"expected {'/'.join(types)}")
            return errs
    if "const" in schema and not (instance == schema["const"] and type(instance) is type(schema["const"])):
        err(f"must equal {schema['const']!r}")
    if "enum" in schema and instance not in schema["enum"]:
        err(f"must be one of {schema['enum']}")
    if "not" in schema and not validate(instance, schema["not"], root, path, 1):
        err("matches a forbidden schema")
    if isinstance(instance, str):
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            err(f"longer than {schema['maxLength']}")
        if "minLength" in schema and len(instance) < schema["minLength"]:
            err(f"shorter than {schema['minLength']}")
        if "pattern" in schema and not re.search(schema["pattern"], instance):
            err(f"does not match {schema['pattern']}")
    if _TYPES["number"](instance):
        if "minimum" in schema and instance < schema["minimum"]:
            err(f"below {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            err(f"above {schema['maximum']}")
    if isinstance(instance, list):
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            err(f"more than {schema['maxItems']} items")
        if "minItems" in schema and len(instance) < schema["minItems"]:
            err(f"fewer than {schema['minItems']} items")
        if "items" in schema:
            for i, v in enumerate(instance):
                errs += validate(v, schema["items"], root, f"{path}[{i}]", limit - len(errs))
                if len(errs) >= limit:
                    break
    if isinstance(instance, dict):
        for k in schema.get("required", []):
            if k not in instance:
                err(f"missing required {k!r}")
        props = schema.get("properties", {})
        extra = schema.get("additionalProperties", True)
        for k, v in instance.items():
            if len(errs) >= limit:
                break
            if k in props:
                errs += validate(v, props[k], root, f"{path}/{k}", limit - len(errs))
            elif extra is False:
                err(f"unexpected property {k!r}")
            elif isinstance(extra, dict):
                errs += validate(v, extra, root, f"{path}/{k}", limit - len(errs))
    return errs[:limit]


def render() -> str:
    """Canonical text of the checked-in schema file."""
    return json.dumps(response_schema(), indent=2, ensure_ascii=False) + "\n"


_REPO = Path(__file__).resolve().parents[3]
GOLDEN_PATH = _REPO / "docs" / "contracts" / "examples" / "advisory_v1_real_20261209.json"
GOLDEN_EXPORT = _REPO / "data" / "rupaiyya_real" / "paper_export_20261209.txt"
GOLDEN_MANIFEST = _REPO / "data" / "rupaiyya_real" / "paper_export_20261209.manifest.json"
GOLDEN_AS_OF_MS = 1796792459000              # snapshot as_of of the 2026-12-09 export (05:00:59Z)
GOLDEN_GENERATED_AT_MS = GOLDEN_AS_OF_MS     # fixed so the example is deterministic
GOLDEN_SERVED_AT_MS = GOLDEN_AS_OF_MS + 60_000   # one minute after as_of: a fresh (stale=false) response


def golden_body() -> Dict[str, Any]:
    """The 200 body the endpoint serves for the real 2026-12-09 export at the fixed clock above."""
    from . import supervise
    from .contract import build_payload, respond
    from .ingest import load_export_file
    report = supervise(load_export_file(str(GOLDEN_EXPORT), str(GOLDEN_MANIFEST)), check_pins=False)
    payload = build_payload(report, generated_at_ms=GOLDEN_GENERATED_AT_MS)
    return respond(payload, GOLDEN_SERVED_AT_MS)["body"]


def render_golden() -> str:
    return json.dumps(golden_body(), indent=1, ensure_ascii=False) + "\n"


if __name__ == "__main__":     # the package never writes files; scripts/build_advisory_contract.py writes the docs
    print(render(), end="")

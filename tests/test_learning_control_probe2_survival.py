"""Probe 2 evidence (job 224493967457362, run 907600433300112): 100 percent of the required report metrics arrived through the real notebook exit and
run_status pipeline, the bounded report model predicted the whole output, and the published schema equals the code."""
import json
from pathlib import Path

from experiments.learning_control.report_probe_payload import build_payload
from vincent.learning_control import report as R

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures"


def _sent_and_seen():
    seen = json.loads((FIX / "learning_control_probe2_observed.json").read_text())
    return json.loads(json.dumps(build_payload())), seen


def test_probe2_actual_pipeline_kept_every_required_metric_with_exact_values():
    sent, seen = _sent_and_seen()
    paths = R.required_paths()
    assert len(paths) == 83
    for p in paths:
        a, b = p.split(".")
        assert seen[a][b] == sent[a][b], p
    assert R.missing_after_bounded(seen) == []


def test_bounded_view_model_predicted_probe2_exactly_and_names_rule_holds():
    sent, seen = _sent_and_seen()
    assert R.bounded_view(sent) == seen
    assert sorted(set(sent["probe_names2"]) - set(seen["probe_names2"])) == ["token_count", "tokens", "trace", "traces"]


def test_published_schema_equals_the_code():
    schema = json.loads((ROOT / "docs/research_intelligence/LEARNING_CONTROL_REPORT_SCHEMA_V2.json").read_text())
    assert schema["required_paths"] == R.required_paths() and schema["version"] == 2 and schema["states"] == list(R.STATES)
    assert schema["verified"]["survival_percent"] == 100 and schema["verified"]["probe_run"] == 907600433300112
    assert not any(part in p for p in schema["required_paths"] for part in R.FORBIDDEN_NAME_PARTS)

"""Result shapes and the attention rule of scripts/controller_ingest.py."""
import json
import pytest
from scripts import controller_ingest as I

RES = {"units_run": 0, "halted": 0, "blocked_chain": 0, "blocked_noise": 0, "work_remaining": 1, "noise_verdict": 1, "fold_verdict": 6}


def test_every_result_shape_is_read_and_unknown_shape_fails():
    for payload in ({"quality_gate": {"result": RES}}, {"report": {"quality_gate": {"metrics": RES}}}, {"quality_gate": {"metrics": RES}}, RES):
        assert I.result_of(payload) == RES
    with pytest.raises(ValueError):
        I.result_of({"report": {"report_status": "X"}})


def test_failed_hypothesis_continues_and_blockers_need_attention(tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "1_5.json").write_text(json.dumps({"quality_gate": {"metrics": RES}}))
    I.ingest(tmp_path)
    assert json.loads((tmp_path / "STATE.json").read_text())["attention"] == 0
    assert "rejected" in (tmp_path / "REPORT.md").read_text()
    assert I.attention(dict(RES, halted=1)) == 1 and I.attention(dict(RES, blocked_chain=1, work_remaining=0)) == 1
    assert I.attention(dict(RES, blocked_noise=1)) == 0

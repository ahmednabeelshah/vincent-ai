import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

from vincent.improve import stats  # noqa: E402
from vincent.improve.resultsdb import ResultsDB, flatten  # noqa: E402

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------ results DB
def test_flatten_arbitrary_shapes():
    f = flatten({"a": 1, "b": {"c": [1.5, {"d": True}], "s": "x", "n": None}, "inf": float("inf")})
    assert f == {"a": 1.0, "b.c[0]": 1.5, "b.c[1].d": 1.0}
    assert flatten([1, 2]) == {"[0]": 1.0, "[1]": 2.0}
    assert flatten(3) == {"value": 3.0}


def test_resultsdb_insert_query_compare(tmp_path):
    with ResultsDB(tmp_path / "r.db") as db:
        for s in range(4):
            db.insert("ws_x", {"acc": 0.5 + 0.01 * s}, name="ctrl", hypothesis="h1", config={"lr": 1e-3}, seed=s, commit="abc")
            db.insert("ws_x", {"acc": 0.8 + 0.01 * s}, name="treat", hypothesis="h1", config={"lr": 3e-3}, seed=s, commit="abc")
        rows = db.query(workstream="ws_x", name="treat")
        assert len(rows) == 4 and rows[0]["config"] == {"lr": 3e-3} and rows[0]["git_commit"] == "abc"
        c = db.compare("acc", {"name": "ctrl"}, {"name": "treat"})
        assert c["welch"]["p"] < 0.01 and c["bootstrap"]["lo"] > 0.25
        assert db.leaderboard("acc", top=1)[0]["name"] == "treat"
        assert "acc" in db.metric_keys("ws_x")
        assert db.compare("acc", {"name": "nope"}, {"name": "treat"})["error"]


def test_importer_robust_and_idempotent(tmp_path):
    d = tmp_path / "results"
    d.mkdir()
    (d / "ws_a.json").write_text(json.dumps({"seed": 3, "git_commit": "deadbeef", "E1": {"acc": 0.9, "rows": [{"x": 1}, {"x": 2}]}}))
    (d / "ws_b.json").write_text(json.dumps([1, 2, {"y": 4}]))
    (d / "ws_c.json").write_text("{not json")
    (d / "ws_d.json").write_text("42")
    with ResultsDB(tmp_path / "r.db") as db:
        db.import_dir(d)
        db.import_dir(d)                                       # re-import replaces, does not duplicate
        rows = {r["workstream"]: r for r in db.query()}
        assert len(db.query()) == 4
        assert rows["ws_a"]["seed"] == 3 and rows["ws_a"]["git_commit"] == "deadbeef"
        assert rows["ws_a"]["metrics"]["E1.rows[1].x"] == 2.0
        assert rows["ws_b"]["metrics"]["[2].y"] == 4.0
        assert rows["ws_c"]["status"] == "parse_error"
        assert rows["ws_d"]["metrics"] == {"value": 42.0}
        assert db.raw(rows["ws_a"]["id"])["E1"]["acc"] == 0.9
        assert db.metric_values("E1.acc", workstream="ws_a") == [0.9]


def test_importer_on_repo_results(tmp_path):
    with ResultsDB(tmp_path / "r.db") as db:
        res = db.import_dir(ROOT / "docs" / "results")
        assert len(res) >= 1 and all(r["status"] in ("imported", "parse_error") for r in db.query())


# ------------------------------------------------------------------ stats
def test_holm_and_bh():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.benjamini_hochberg([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.04, 0.04])


def test_welch_and_bootstrap():
    a, b = [0.1, 0.12, 0.11, 0.13], [0.3, 0.32, 0.29, 0.31]
    assert stats.welch(a, b, "greater")["p"] < 1e-4 and stats.welch(a, b, "less")["p"] > 0.99
    assert stats.welch([1, 1], [1, 1])["p"] == 1.0 and stats.welch([0, 0], [1, 1])["p"] == 0.0
    pb = stats.paired_bootstrap([1] * 50 + [0] * 50, [0] * 50 + [0] * 50)
    assert pb["delta"] == 0.5 and pb["lo"] > 0.35
    assert stats.hedges_g(a, b) > 5


def test_paired_bootstrap_matches_evalab():
    from vincent.evalab.runner import paired_bootstrap as ref
    import random
    rng = random.Random(0)
    a = [float(rng.random() < 0.7) for _ in range(200)]
    b = [float(rng.random() < 0.6) for _ in range(200)]
    mine, theirs = stats.paired_bootstrap(a, b, 4000), ref(a, b, 4000)
    assert mine["delta"] == pytest.approx(theirs["delta"])
    assert mine["lo"] == pytest.approx(theirs["lo"], abs=0.02) and mine["hi"] == pytest.approx(theirs["hi"], abs=0.02)

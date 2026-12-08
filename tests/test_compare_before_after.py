import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("cba", Path(__file__).resolve().parents[1] / "scripts/compare_before_after.py")
cba = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cba)


def _journal(path, model, oks, suite="math", skipped=()):
    lines = [{"type": "header", "plan_hash": "x"}]
    for i, ok in enumerate(oks):
        lines.append({"type": "result", "model": model, "suite": suite, "item": f"i{i}", "sample": 0, "ok": ok,
                      **({"status": "skipped"} if i in skipped else {})})
    path.write_text("\n".join(json.dumps(x) for x in lines))
    return str(path)


def test_pairs_items_and_reports_improvement_and_regression(tmp_path):
    before = cba.load(_journal(tmp_path / "b", "base", [0] * 40), "base")
    after = cba.load(_journal(tmp_path / "a", "sft", [1] * 30 + [0] * 10), "sft")
    r = cba.compare(before, after)
    assert r["paired"] == 40 and r["overall"]["gained"] == 30 and r["overall"]["lost"] == 0
    assert r["verdict"] == "improved" and r["overall"]["mcnemar_p"] < 1e-6
    worse = cba.compare(after, before)
    assert worse["verdict"] == "regressed" and worse["regressed_suites"] == ["math"]


def test_skipped_and_unpaired_items_are_not_imputed(tmp_path):
    before = cba.load(_journal(tmp_path / "b", "base", [1, 1, 1, 1], skipped={0}), "base")
    after = cba.load(_journal(tmp_path / "a", "sft", [1, 1]), "sft")
    r = cba.compare(before, after)
    assert r["paired"] == 1 and r["only_before"] == 2 and r["only_after"] == 1
    assert r["verdict"] == "no significant change"

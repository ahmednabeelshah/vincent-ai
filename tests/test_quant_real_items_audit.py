"""real_v1 audit, real_v2 build and privacy checks on the committed Rupaiyya export (CPU, offline)."""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
import re
from fractions import Fraction
from pathlib import Path

import pytest

from vincent.quant.tasks.core import Item, check
from vincent.quant.training import real_audit as A
from vincent.quant.training import real_items_v2 as R

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "data" / "quant" / "real_v2"
UNDERIVABLE = ["real-te-paper_r-0b861bb22eec", "real-te-paper_r-50c0220833a0", "real-te-paper_r-93dd81d07ce2",
               "real-tr-paper_r-0505854f3b2e", "real-tr-paper_r-0776a235cd89", "real-tr-paper_r-33af62c0f3bc",
               "real-tr-paper_r-3e0a2f650d1e", "real-tr-paper_r-d99fd5a0d865", "real-tr-paper_r-dc3899a285ae",
               "real-tr-paper_r-e6a7df495d0e", "real-tr-paper_r-ecb17aae3fee"]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def export():
    return A.read_export()


@pytest.fixture(scope="module")
def audit():
    return A.run_audit()


@pytest.fixture(scope="module")
def v2_built():
    return R.build(R.supervision_rows())


@pytest.fixture(scope="module")
def v2_disk():
    return A.load_items(V2)


# ------------------------------------------------------------------ independence + label correctness
def test_audit_parser_is_independent_of_real_examples():
    tree = ast.parse((ROOT / "vincent/quant/training/real_audit.py").read_text())
    mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    mods |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not any("real_examples" in m or "supervision" in m for m in mods), mods


def test_export_integrity_and_closed_rows(export):
    rows, info = export
    assert info["rows"] == 296 and info["md5"] == "9e3e07260727ba9f9f2262a2d4b058f3"
    closed = [r for r in rows.values() if r["state"] == "closed"]
    assert len(closed) == 232
    for r in closed:  # stored realized R agrees with an exact recomputation from the raw fields
        rc = A.recompute(r)
        assert abs(rc["stored_r"] - rc["realized_r"]) <= Fraction(1, 10 ** 8)


def test_all_436_answers_recompute(audit):
    lab = audit["labels"]
    assert lab["items_checked"] == 436 and lab["all_correct"]
    for k in ("answer_mismatch", "exact_mismatch", "provenance_mismatch", "stored_r_mismatch", "verifier_failures",
              "prompt_mismatch"):
        assert lab[k] == [], k


def test_label_audit_catches_a_wrong_answer(export):
    rows, _ = export
    items = copy.deepcopy(A.load_items())
    it = next(x for x in items["test"] if x["meta"]["variant"] == "real.fill_vs_plan")
    it["answer"] = "BEYOND_STOP" if it["answer"] != "BEYOND_STOP" else "INSIDE_PLAN"
    r = next(x for x in items["train"] if x["meta"]["variant"] == "real.paper_realized_r")
    r["meta"]["exact"] = str(Fraction(r["meta"]["exact"]) + Fraction(1, 10 ** 6))
    out = A.audit_labels(items, rows)
    assert [x["id"] for x in out["answer_mismatch"]] == [it["id"]]
    assert [x["id"] for x in out["exact_mismatch"]] == [r["id"]]
    assert not out["all_correct"]


def test_underivable_realized_r_items_are_flagged(audit):
    bad = audit["labels"]["answer_not_derivable_from_prompt"]
    assert sorted(x["id"] for x in bad) == UNDERIVABLE == audit["recommended_eval_exclusions"]
    assert all(x["abs_deviation_vs_exact"] > 0.00005 for x in bad)
    assert audit["findings"][0]["severity"] == "high" and audit["findings"][0]["id"] == "prompt-rounding-breaks-answer"


def test_round_str_half_up_and_no_negative_zero():
    assert A.round_str(Fraction(5, 1000), 2) == "0.01"
    assert A.round_str(Fraction(-5, 1000), 2) == "-0.01"
    assert A.round_str(Fraction(-1, 10 ** 6), 4) == "0.0000"


# ------------------------------------------------------------------ leakage, drift, contamination
def test_leakage_embargo_and_cycle_straddle(audit):
    lk = audit["leakage"]
    assert lk["signal_ids_disjoint"] and all(lk["chronological"].values())
    assert all(v["ok"] for v in lk["embargo"].values())
    assert {k: v["gap_minutes"] for k, v in lk["embargo"].items()} == \
        {"train->validation": 1.55, "validation->test": 11.01, "train->test": 220.95}
    assert lk["decision_cycle_straddle_counts"]["validation&test"] == {"1796540400": {"validation": 4, "test": 5}}
    assert lk["single_user_export"]


def test_near_duplicates(audit):
    nd = audit["near_duplicates"]
    assert nd["exact_duplicate_count"] == 0 and nd["duplicate_ids"] == [] and nd["duplicate_signal_variant"] == []
    assert nd["cross_split_pairs_jaccard8_ge"]["count"] == 0
    assert nd["sig3_groups_with_different_answers"] == 0


def test_beyond_stop_drift_is_flagged(audit):
    ld = audit["coverage"]["label_drift"]
    assert ld["flag"] and ld["beyond_stop_share"] == {"train": 0.3602, "validation": 0.0909, "test": 0.0857}
    assert ld["chi2_labels_x_splits"]["p_value"] < 0.001
    assert ld["fisher_beyond_stop_train_vs_later"]["p_value"] < 0.001
    st = audit["stratified_alternative"]
    assert st["chi2_labels_x_splits"]["p_value"] > 0.05
    assert sum(st["trades_kept"].values()) + st["trades_purged"] == 218
    assert set().union(*map(set, st["assignment"].values())) and \
        not set(st["assignment"]["train"]) & set(st["assignment"]["test"])


def test_stats_helpers():
    assert A.chi2_homogeneity([[10, 10], [10, 10]])["p_value"] == 1.0
    assert abs(A.fisher_two_sided(3, 1, 1, 3) - 0.4857) < 1e-4       # classic tea-tasting table
    assert abs(A._chi2_sf(3.841458820694124, 1) - 0.05) < 1e-6


def test_no_contamination(audit):
    con = audit["contamination"]
    assert con["answer_contract_suffix_excluded"] and con["compared_against"]
    assert all(v["items_with_shared_8gram"] == 0 and v["exact_prompt_matches"] == 0 for v in con["per_split"].values())
    assert con["signal_ids_found_in_corpus_or_eval"] == [] and con["item_ids_found_in_corpus_or_eval"] == []


def test_audit_files_current():
    assert _script("audit_real_items").main(["--check"]) == 0


def test_real_v1_unchanged():
    man = A.verify_manifest(A.REAL_V1)
    assert man["ok"]
    assert man["sha256"] == {   # pinned at the state real_v1 was committed in; the audit and real_v2 never write it
        "train": "8c84bd058689b065f96e9d64c3f600a78c1f775fc4d25d8a759f2142bdf58c91",
        "validation": "35b92512f3751bedc2a387277510de7f469e141f492711f86037668c3ff4c1da",
        "test": "f09d278ef9b45248ad5b17b9804cd6af2b1e1bd374c8f49861a9d871ceb10c5d"}


# ------------------------------------------------------------------ real_v2
def test_real_v2_files_current_and_reproducible():
    assert _script("build_real_items_v2").main(["--check"]) == 0


def test_real_v2_manifest(v2_disk):
    man = json.loads((V2 / "manifest.json").read_text())
    assert man["dual_verified_with_supervision"] and man["verifier"]["ok"]
    assert man["items"] == {s: len(v2_disk[s]) for s in A.SPLITS} and sum(man["items"].values()) == 693
    assert man["sha256"] == {s: hashlib.sha256((V2 / f"{s}.jsonl").read_bytes()).hexdigest() for s in A.SPLITS}
    assert man["real_v1_manifest_sha256"] == json.loads((A.REAL_V1 / "manifest.json").read_text())["sha256"]
    au = man["audit"]
    assert au["exact_duplicate_prompts"] == 0 and au["duplicate_ids"] == [] and au["cross_split_jaccard8_ge_0_8"] == 0
    assert all(v == 0 for v in au["contamination_corpus_eval"].values())
    assert all(v == 0 for v in au["items_sharing_numeric_8gram_with_other_split_real_v1"].values())
    assert au["signal_ids_found_in_corpus_or_eval"] == []


def test_real_v2_verifier_round_trip(v2_disk):
    n = 0
    for s, its in v2_disk.items():
        for d in its:
            it = Item.from_dict(d)
            assert it.split == s
            assert check(it, it.reference).correct and check(it, f"ANSWER: {it.answer}").correct, it.id
            assert not check(it, R.wrong_reply(it)).correct, it.id
            n += 1
    assert n == 693


def test_real_v2_splits_follow_real_v1(v2_disk):
    v1 = A.load_items(A.REAL_V1)
    split_of = {it["meta"]["provenance"]["signal_id"]: s for s, its in v1.items() for it in its}
    trades = {s: set() for s in A.SPLITS}
    for s, its in v2_disk.items():
        for d in its:
            sid = d["meta"]["provenance"].get("signal_id")
            if sid is not None:
                assert split_of[sid] == s, d["id"]
                trades[s].add(sid)
            else:
                assert d["family"] == "research" and R.FILE_SPLIT[d["meta"]["provenance"]["file"]] == s
    assert {s: len(v) for s, v in trades.items()} == {"train": 161, "validation": 22, "test": 35}


def test_real_v2_answers_recompute_from_export(export, v2_disk):
    rows, _ = export
    seen = set()
    for its in v2_disk.values():
        for d in its:
            v = d["meta"]["variant"]
            seen.add(v)
            sid = d["meta"]["provenance"].get("signal_id")
            if sid is None:
                continue
            r, rc = rows[sid], A.recompute(rows[sid])
            n = A.norm_num
            if v == "real.cost_drag_r":
                assert d["answer"] == A.round_str(rc["cost_r"], 4)
                assert f"plan entry {n(r['entry'])}, stop {n(r['sl'])}. Actual fill {n(r['entry_px'])}" in d["prompt"]
            elif v == "real.exit_label_consistency":
                assert r["term_key"] in ("sl", "tp2")
                ok = (rc["realized_r"] < 0) == (r["term_key"] == "sl")
                assert d["answer"] == ("CONSISTENT" if ok else "INCONSISTENT")
            elif v == "real.stop_gap_bps":
                m = re.search(r"stop level (\S+)\. The stop-loss exit filled at (\S+)\.", d["prompt"])
                stop, fill = Fraction(m.group(1)), Fraction(m.group(2))
                assert (m.group(1), m.group(2)) == (n(r["sl"]), n(r["term_px"]))   # verbatim export numbers
                assert d["answer"] == A.round_str(rc["side"] * (stop - fill) / stop * 10000, 2)
            elif v == "real.approval_delay_drift":
                ms = int(re.search(r"approved it ([\d,]+) ms", d["prompt"]).group(1).replace(",", ""))
                assert ms == rc["approval_delay_ms"]
                got = json.loads(d["answer"])
                assert Fraction(str(got["delay_min"])) == Fraction(A.round_str(Fraction(ms, 60000), 2))
                assert Fraction(str(got["drift_bps"])) == Fraction(A.round_str(rc["entry_drift_bps"], 2))
            else:
                raise AssertionError(v)
    assert {"real.cost_drag_r", "real.exit_label_consistency", "real.stop_gap_bps", "real.approval_delay_drift",
            "research.audit_expected_false_positives", "research.audit_fwer", "research.audit_bonferroni",
            "research.audit_fold_hit_rate", "research.audit_transfer_ratio"} == seen


def test_real_v2_research_numbers_match_pinned_audit(v2_disk):
    raw = R.AUDIT_JSON.read_bytes()
    audit = json.loads(raw)
    man = json.loads((V2 / "manifest.json").read_text())
    assert man["research_audit_sha256"] == hashlib.sha256(raw).hexdigest() and man["research_audit_commit"] == audit["commit"]
    assert man["research_number_checks"] and all(all(c["agree"].values()) for c in man["research_number_checks"])
    confirmed = {(f["file"], f["line"]): f for f in audit["findings"] if f.get("disposition") == "confirmed"}
    for its in v2_disk.values():
        for d in its:
            if d["family"] != "research":
                continue
            prov = d["meta"]["provenance"]
            f = confirmed[(prov["file"], prov["line"])]
            assert prov["evidence"] == f["evidence"] and f["evidence"].strip() in d["prompt"]
            assert prov["file_blob"] == audit["files"][prov["file"]]["blob"]
            assert prov["audit_sha256"] == man["research_audit_sha256"]
            if d["meta"]["variant"] == "research.audit_transfer_ratio":
                assert d["answer"] == "0.951903" and "in-sample" not in d["prompt"]
            if d["meta"]["variant"] == "research.audit_fold_hit_rate":
                assert d["answer"] == "0.1715"


def test_real_v2_build_is_deterministic(v2_built, v2_disk):
    assert {s: [it.to_dict() for it in v] for s, v in v2_built["items"].items()} == \
        {s: [json.loads(json.dumps(d)) for d in v] for s, v in v2_disk.items()}


# ------------------------------------------------------------------ privacy
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
IPV4 = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")


def test_privacy_single_pseudonym_column(export):
    rows, info = export
    users = {r["user"] for r in rows.values()}
    assert info["distinct_user_pseudonyms"] == len(users) == 1
    assert all(re.fullmatch(r"[0-9a-f]{12}", u) for u in users)
    for r in rows.values():   # the pseudonym is the only non-market text field besides ids / labels
        for k, v in r.items():
            if k not in ("user", "_line") and v and re.fullmatch(r"[0-9a-f]{12}", str(v)):
                pytest.fail(f"unexpected hex token in {k}")


def test_privacy_no_contact_or_network_identifiers():
    text = A.EXPORT.read_text()
    assert not EMAIL.search(text)
    assert not IPV4.search(text)
    assert "firebase" not in text.lower()


def test_privacy_pseudonym_not_propagated(export):
    rows, _ = export
    (user,) = {r["user"] for r in rows.values()}
    for d in (A.REAL_V1, V2):
        for p in sorted(d.iterdir()):
            assert user not in p.read_text(encoding="utf-8"), p


def test_privacy_review_present():
    txt = (ROOT / "data" / "rupaiyya_real" / "PRIVACY_REVIEW.md").read_text()
    for needle in ("linkable pseudonym", "armed_ms", "project ref", "no history rewrite", "HMAC".lower()):
        assert needle.lower() in txt.lower(), needle

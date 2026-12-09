"""vincent.quant.tasks: answer contract, exact solvers, split isolation, Rupaiyya pins, seed policy, corpus_v1.

Each block pins a concrete failure: the V5 pilot's malformed ``-4066\\n</think>\\n\\n-4066`` output, sign and
factor-of-ten funding errors, several distinct ANSWER lines, held-out sub-families leaking into train, parameter
bands crossing splits, seed rows becoming trainable/approved, and corpus files drifting from their manifest.
"""
from __future__ import annotations

import gzip
import json
import random
from fractions import Fraction
from pathlib import Path

import pytest

from vincent.quant.tasks import FAMILIES, Item, check, family_of, final_segment, holdout_variants, variants
from vincent.quant.tasks import corpus as C
from vincent.quant.tasks import rupaiyya_ref, seed_verify
from vincent.quant.tasks.core import ERROR_CLASSES, INSTRUCTIONS, SPLITS, agree, band_split, dec_sqrt
from vincent.quant.tasks.funding import FundingNotionalBps, FundingSingle
from vincent.quant.tasks.scanner import xcheck_expected

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "quant" / "corpus_v1"
SEED = ROOT / "data" / "quant" / "rupaiyya_seed_v1"


def _num(answer: str, kind: str = "int", unit: str = "USDT", tolerance=None, exact=None, **meta) -> Item:
    m = {"variant": "unit.test", "unit": unit, **meta}
    if exact is not None:
        m["exact"] = exact
    return Item(id="t", family="funding", split="test", prompt="p", answer=answer, answer_kind=kind,
                tolerance=tolerance, meta=m)


def _label(answer: str, labels, opposites=None) -> Item:
    meta = {"variant": "unit.test", "labels": list(labels)}
    if opposites:
        meta["opposites"] = opposites
    return Item(id="t", family="research", split="test", prompt="p", answer=answer, answer_kind="label", meta=meta)


def _gen(name: str, split: str, seed: int = 0) -> Item:
    fam = next(f for f in FAMILIES.values() if any(v.name == name for v in f.variants))
    return fam.generate(random.Random(f"test:{name}:{split}:{seed}"), split, name)


def _allowed(name: str):
    return ("test",) if variants()[name].holdout else SPLITS


# ------------------------------------------------------------------ answer contract
class TestAnswerContract:
    def test_v5_malformed_orphan_think_is_a_format_error(self):
        it = _num("-4066")
        v = check(it, "-4066\n</think>\n\n-4066")
        assert not v.correct and v.error_class == "format"

    def test_bare_value_without_answer_line_is_format(self):
        for reply in ("-4066", "The answer is -4066.", "", "   "):
            v = check(_num("-4066"), reply)
            assert not v.correct and v.error_class == "format", reply

    def test_orphan_close_think_grades_only_the_tail(self):
        it = _num("-4066")
        assert check(it, "ANSWER: -4066\n</think>\n\nANSWER: -4066").correct
        assert check(it, "scratch ANSWER: 99\n</think>\nANSWER: -4066").correct
        assert check(it, "ANSWER: -4066\n</think>\nI think it is -4066.").error_class == "format"

    def test_think_blocks_are_stripped(self):
        it = _num("-4066")
        assert check(it, "<think>long math... ANSWER: 4066</think>\nANSWER: -4066").correct
        assert check(it, "<think>ANSWER: -4066</think>\nnot sure").error_class == "format"
        assert check(it, "<think>still thinking\nANSWER: -4066").error_class == "format"
        assert check(it, "a</think>b</think>\nANSWER: -4066").error_class == "format"
        seg, why = final_segment("<THINK>x</THINK>ANSWER: 1")
        assert seg == "ANSWER: 1" and why == ""

    def test_multiple_distinct_answers_rejected_repeats_allowed(self):
        it = _num("-4066")
        v = check(it, "ANSWER: -4066\nANSWER: 4066")
        assert not v.correct and v.error_class == "format"
        assert not check(it, "ANSWER: 4066\nANSWER: -4066").correct
        assert check(it, "ANSWER: -4066\nANSWER: -4,066").correct

    def test_number_formats(self):
        it = _num("-4066")
        for reply in ("ANSWER: -4066", "ANSWER: -4,066", "ANSWER: -4066 USDT", "**ANSWER: -4066**", "ANSWER: `-4066`",
                      "ANSWER: -4066.", "ANSWER: -4066.00", "ANSWER = -4066", "  ANSWER: -4.066e3"):
            assert check(it, reply).correct, reply

    def test_wrong_unit_suffix_is_unit_error(self):
        v = check(_num("12.5", "decimal", unit="bps"), "ANSWER: 12.5%")
        assert not v.correct and v.error_class == "unit_error"

    def test_sign_and_magnitude_classes(self):
        it = _num("-4066")
        assert check(it, "ANSWER: 4066").error_class == "sign_error"
        assert check(it, "ANSWER: -40660").error_class == "magnitude_error"
        assert check(it, "ANSWER: -406.6").error_class == "magnitude_error"
        assert check(_num("3600"), "ANSWER: -36000").error_class == "magnitude_error"
        assert check(it, "ANSWER: -4067").error_class in ("rounding", "wrong_value")
        assert check(it, "ANSWER: 123").error_class == "wrong_value"

    def test_rate_unit_confusion_is_unit_error(self):
        it = _num("25", "decimal", unit="bps")
        assert check(it, "ANSWER: 0.25").error_class == "unit_error"       # answered in percent
        assert check(it, "ANSWER: 0.0025").error_class == "unit_error"     # answered as a fraction
        assert check(it, "ANSWER: 250").error_class == "magnitude_error"

    def test_tolerance_is_against_the_exact_value(self):
        it = _num("10.33", "decimal", tolerance={"abs": "0.005"}, exact="31/3")
        assert check(it, "ANSWER: 10.33").correct
        assert check(it, "ANSWER: 10.333333").correct
        assert check(it, "ANSWER: 10.3").error_class == "rounding"
        assert not check(it, "ANSWER: 10.34").correct
        exact = _num("7", "decimal")
        assert not check(exact, "ANSWER: 7.0001").correct       # exact by default

    def test_labels(self):
        it = _label("LONG", ["LONG", "SHORT", "REJECT_VOLUME"], {"LONG": "SHORT"})
        assert check(it, "ANSWER: long").correct
        assert check(it, "ANSWER: SHORT").error_class == "sign_error"
        assert check(it, "ANSWER: REJECT_VOLUME").error_class == "wrong_value"
        assert check(it, "ANSWER: INSUFFICIENT_DATA").error_class == "abstain"
        assert check(it, "ANSWER: LONG\nANSWER: SHORT").error_class == "format"
        assert check(it, "ANSWER: BUY").error_class in ("wrong_value", "format")

    def test_abstain_on_numeric(self):
        for reply in ("ANSWER: unknown", "ANSWER: cannot be determined", "ANSWER: N/A"):
            assert check(_num("5"), reply).error_class == "abstain", reply

    def test_error_classes_are_the_contract(self):
        assert ERROR_CLASSES == ("correct", "format", "sign_error", "magnitude_error", "rounding", "wrong_value",
                                 "unit_error", "abstain")

    def test_v5_regression_table(self):
        rows = C.v5_regressions()
        raw = [r for r in rows if not r["reply"].startswith("ANSWER")]
        assert raw and all(r["error_class"] == "format" and not r["correct"] for r in raw)
        by = {(r["gold"], r["reply"]): r["error_class"] for r in rows}
        assert by[("-4066", "ANSWER: -40660")] == "magnitude_error"
        assert by[("3600", "ANSWER: -3600")] == "sign_error"
        assert by[("-4066", "ANSWER: -4066\n</think>\n\nANSWER: -4066")] == "correct"


# ------------------------------------------------------------------ solvers
class TestSolvers:
    def test_v5_funding_cases(self):
        v = FundingNotionalBps()
        long_pays = {"side": 1, "notional": Fraction(2140000), "bps": Fraction(19), "sign": 1, "n": 1}
        short_gets = {"side": -1, "notional": Fraction(2000000), "bps": Fraction(18), "sign": 1, "n": 1}
        assert v.solve(long_pays).answer == "-4066" and agree(v.solve(long_pays), v.alt(long_pays))
        assert v.solve(short_gets).answer == "3600" and agree(v.solve(short_gets), v.alt(short_gets))
        neg = dict(short_gets, sign=-1)                       # negative funding: shorts pay longs
        assert v.solve(neg).answer == "-3600"
        three = dict(long_pays, n=3)
        assert v.solve(three).answer == "-12198"

    def test_funding_single_sign_convention(self):
        v = FundingSingle()
        it = _gen("funding.single", "train")
        p = it.meta["params"]
        assert it.answer.startswith("-") == ((Fraction(str(p["rate"])) > 0) == (p["side"] == 1)) or Fraction(it.answer) == 0
        assert v.name == "funding.single"

    def test_dec_sqrt_exactness(self):
        r = dec_sqrt(Fraction(2))
        assert abs(r * r - 2) < Fraction(1, 10 ** 45)

    @pytest.mark.parametrize("name", sorted(variants()))
    def test_every_variant_generates_and_cross_checks(self, name):
        for split in _allowed(name):
            for seed in range(3):
                it = _gen(name, split, seed)
                assert it.split == split and it.meta["variant"] == name and it.family == family_of(it).name
                assert it.answer_kind in ("int", "decimal", "fraction", "label", "json")
                assert it.reference.rstrip().splitlines()[-1] == f"ANSWER: {it.answer}"
                assert check(it, it.reference).correct
                assert check(it, f"<think>\n{it.reference}\n</think>\n\nANSWER: {it.answer}").correct
                res = C.probe_item(it)
                assert all(res["pass"].values()), res
                assert all(r["rejected"] and r["class_ok"] for r in res["fail"].values()), res
                assert Item.from_dict(json.loads(json.dumps(it.to_dict()))).to_dict() == it.to_dict()

    def test_generation_is_deterministic(self):
        a = _gen("pnl.taker_fees", "train", 7)
        b = _gen("pnl.taker_fees", "train", 7)
        assert a.to_dict() == b.to_dict()

    @pytest.mark.parametrize("name", holdout_variants())
    def test_holdout_variants_only_in_test(self, name):
        fam = FAMILIES[name.split(".")[0]]
        for split in ("train", "validation"):
            with pytest.raises(ValueError):
                fam.generate(random.Random(0), split, name)
            assert variants()[name] not in fam.variants_for(split)
        assert len(holdout_variants()) >= 7 and {n.split(".")[0] for n in holdout_variants()} >= {
            "funding", "pnl", "sizing", "micro", "risk", "research", "scanner"}


# ------------------------------------------------------------------ split isolation
class TestIsolation:
    def test_templates_are_split_disjoint(self):
        for v in variants().values():
            if v.holdout:
                continue
            ids = {s: {t for t, _ in v.templates_for(s)} for s in SPLITS}
            assert not ids["train"] & ids["validation"] and not ids["train"] & ids["test"]
            assert not ids["validation"] & ids["test"], v.name

    def test_instructions_are_split_disjoint(self):
        for a in SPLITS:
            for b in SPLITS:
                if a < b:
                    assert not set(INSTRUCTIONS[a]) & set(INSTRUCTIONS[b])

    @pytest.mark.parametrize("name", sorted(variants()))
    def test_parameters_stay_in_their_split_bands(self, name):
        for split in _allowed(name):
            for seed in range(4):
                it = _gen(name, split, 100 + seed)
                for k, (lo, hi) in it.meta.get("band_params", {}).items():
                    val = it.meta["params"].get(k)
                    if val is not None:
                        assert band_split(abs(Fraction(str(val))), lo, hi) == split, (it.id, k, val)

    def test_band_partition(self):
        seen = [band_split(Fraction(10) ** Fraction(i, 10), 1, 1e6) for i in range(1, 60)]
        assert set(seen) == {"train", "validation", "test"}


# ------------------------------------------------------------------ Rupaiyya (read-only pinned clone)
needs_clone = pytest.mark.skipif(not rupaiyya_ref.available(), reason="pinned Rupaiyya clone not present")


@needs_clone
class TestRupaiyya:
    def test_constants_found_in_pinned_blobs(self):
        out = rupaiyya_ref.verify_constants()
        assert out["all_found"], {k: v for k, v in out["constants"].items() if not v["found"]}

    def test_actual_functions_agree_with_generated_items(self):
        items = [_gen(n, s, k) for n in ("scanner.decision", "scanner.levels", "scanner.paper_return",
                                         "scanner.exit_event", "scanner.window_validity")
                 for s in _allowed(n)[:2] for k in range(2)]
        res = rupaiyya_ref.cross_check([it.meta["_xcheck"] for it in items], timeout=300)
        assert res is not None and len(res) == len(items)
        for it, r in zip(items, res):
            assert xcheck_expected(it.meta, it.answer, r), (it.id, r)

    def test_harness_has_no_network_or_publish(self):
        h = rupaiyya_ref.HARNESS
        assert "_deny" in h and "publish=False" in h


# ------------------------------------------------------------------ seed rows stay non-trainable, unapproved
class TestSeed:
    def test_seed_rows_are_not_trainable_or_approved(self):
        for fname in seed_verify.SEED_FILES:
            for line in (SEED / fname).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    assert row["trainable"] is False, row["id"]
                    assert "approved" not in str(row.get("review_status", "")).lower() or "pending" in row["review_status"]

    def test_verification_report_policy(self):
        rep = json.loads((SEED / "verification_v1.json").read_text(encoding="utf-8"))
        assert rep["approved_rows"] == 0 and rep["trainable_rows"] == 0
        assert len(rep["rows"]) == 30
        for r in rep["rows"]:
            assert r["trainable"] is False and r["approved"] is False and r["human_review_required"] is True
            assert r["status"] in ("source_consistent", "not_checkable_offline", "contradicted_or_changed", "no_claims_defined")
        assert rep["counts"].get("contradicted_or_changed", 0) == 0

    @needs_clone
    def test_verification_report_is_reproducible(self):
        fresh = seed_verify.verify_rows()
        stored = json.loads((SEED / "verification_v1.json").read_text(encoding="utf-8"))
        assert fresh["counts"] == stored["counts"]
        assert [(r["id"], r["status"], r["row_sha256"]) for r in fresh["rows"]] == \
               [(r["id"], r["status"], r["row_sha256"]) for r in stored["rows"]]

    def test_verifier_refuses_trainable_rows(self, tmp_path):
        for fname in seed_verify.SEED_FILES:
            rows = [json.loads(x) for x in (SEED / fname).read_text(encoding="utf-8").splitlines() if x.strip()]
            if fname == seed_verify.SEED_FILES[0]:
                rows[0]["trainable"] = True
            (tmp_path / fname).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        with pytest.raises(ValueError):
            seed_verify.verify_rows(tmp_path)


# ------------------------------------------------------------------ committed corpus
@pytest.fixture(scope="module")
def splits():
    return {s: C.load_split(CORPUS, s) for s in SPLITS}


@pytest.fixture(scope="module")
def manifest():
    return json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))


class TestCorpus:
    def test_manifest_hashes(self, manifest):
        for entry in manifest["files"].values():
            p = CORPUS / entry["file"]
            assert C.sha256_file(p) == entry["sha256"], entry["file"]
        total = sum(p.stat().st_size for p in CORPUS.iterdir())
        assert total < 40 * 1024 * 1024

    def test_tampered_file_is_refused(self, tmp_path, manifest):
        for p in CORPUS.iterdir():
            (tmp_path / p.name).write_bytes(p.read_bytes())
        (tmp_path / "test.jsonl").write_text((CORPUS / "test.jsonl").read_text(encoding="utf-8").replace("ANSWER", "ANSWR", 1),
                                             encoding="utf-8")
        with pytest.raises(ValueError):
            C.load_split(tmp_path, "test")

    def test_sizes_and_isolation(self, splits):
        assert 20000 <= len(splits["train"]) <= 40000
        assert len(splits["validation"]) == 2000 and len(splits["test"]) == 2000
        held = set(holdout_variants())
        assert not any(it.meta["variant"] in held for s in ("train", "validation") for it in splits[s])
        assert {it.meta["variant"] for it in splits["test"]} >= held
        norm = {s: {" ".join(it.prompt.lower().split()) for it in its} for s, its in splits.items()}
        assert not norm["train"] & norm["validation"] and not norm["train"] & norm["test"]
        assert not norm["validation"] & norm["test"]
        ids = [it.id for its in splits.values() for it in its]
        assert len(ids) == len(set(ids))

    def test_every_reference_passes(self, splits):
        for its in splits.values():
            for it in its:
                assert it.split in SPLITS and it.reference.endswith(f"ANSWER: {it.answer}")
                assert check(it, it.reference).correct, it.id
                assert "_xcheck" not in it.meta

    def test_sampled_probes(self, splits):
        rng = random.Random(5)
        for its in splits.values():
            for it in rng.sample(its, 150):
                res = C.probe_item(it)
                assert all(res["pass"].values()) and all(r["rejected"] and r["class_ok"] for r in res["fail"].values()), it.id

    def test_v5_shape_is_well_represented(self, splits):
        nb = [it for it in splits["train"] if it.meta["variant"] == "funding.notional_bps"]
        assert len(nb) >= 500
        combos = {(it.meta["params"]["side"], it.meta["params"]["sign"]) for it in nb}
        assert combos == {(1, 1), (1, -1), (-1, 1), (-1, -1)}

    def test_quality_report(self):
        q = json.loads((CORPUS / "quality_report.json").read_text(encoding="utf-8"))
        assert all(v == 1.0 for v in q["verifier_pass_rate"].values())
        assert all(p["rejection_rate"] == 1.0 for p in q["reward_hack_probes"].values())
        assert q["rupaiyya_crosscheck"]["mismatches"] == 0 or q["rupaiyya_crosscheck"]["mismatches"] == []
        lk = q["leakage"]
        assert lk["holdout_variants_outside_test"] == 0 and lk["parameter_bands"]["out_of_split_band"] == 0
        assert lk["ngram8_validation_vs_test"]["violations"] == 0
        assert all(v == 0 for v in lk["exact_prompt_overlap"].values())
        assert all(v == 0 for v in lk["template_overlap"].values())
        assert lk["pilot_holdout_guard"]["checked"] and lk["pilot_holdout_guard"]["same_question_body"] == 0

    def test_chat_export(self, splits, manifest):
        assert "test_chat.jsonl" not in manifest["files"]
        rows = C.read_jsonl(CORPUS / manifest["files"]["train_chat.jsonl"]["file"])
        assert len(rows) == len(splits["train"])
        by_id = {it.id: it for it in splits["train"]}
        for r in rows[:2000]:
            assert [m["role"] for m in r["messages"]] == ["user", "assistant"] and r["loss"] == "assistant_only"
            it = by_id[r["id"]]
            assert r["prompt"] == r["messages"][0]["content"] == it.prompt
            assert r["response"] == r["messages"][1]["content"] == it.reference
        diffs = [r["difficulty"] for r in rows]
        assert diffs == sorted(diffs)                     # easy-first curriculum

    def test_gzip_is_deterministic(self, tmp_path):
        rows = [{"a": 1}, {"b": [1, 2]}]
        p1 = C.write_jsonl(tmp_path / "x.jsonl", rows, True)
        b1 = p1.read_bytes()
        p2 = C.write_jsonl(tmp_path / "x.jsonl", rows, True)
        assert p2.read_bytes() == b1 and json.loads(gzip.decompress(b1).splitlines()[0]) == {"a": 1}

    def test_staged_inputs_adapter(self):
        d = C.staged_inputs(CORPUS)
        assert len(d["gold"]) == len(d["prompts"]) and d["holdout_rows"]
        p, ref = d["gold"][0]
        assert d["verify"](p, ref) and not d["verify"](p, "no answer") and not d["verify"]("unknown prompt", ref)
        heldp = {r["prompt"] for r in d["holdout_rows"]}
        assert not heldp & set(d["prompts"])
        with pytest.raises(ValueError):
            C.staged_inputs(CORPUS, rl_split="test")


def test_pilot_holdout_regenerated_from_notebook():
    rows = C.pilot_holdout_rows()
    assert rows is not None and len(rows) == 8
    assert {"-4066", "3600"} <= {r["reference"] for r in rows}


def test_small_build_end_to_end(tmp_path):
    r = C.build(tmp_path / "c", 300, 120, 160, seed="unit-test")
    q = r["quality"]
    assert all(v == 1.0 for v in q["verifier_pass_rate"].values())
    assert q["leakage"]["holdout_variants_outside_test"] == 0
    assert q["leakage"]["parameter_bands"]["out_of_split_band"] == 0
    again = C.build(tmp_path / "d", 300, 120, 160, seed="unit-test")
    assert again["manifest"]["dataset_sha256"] == r["manifest"]["dataset_sha256"]

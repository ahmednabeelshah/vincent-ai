"""Quant evaluation: holdout eval sets, contamination refusal, executed runner, independent promotion gates.

Uses a small LOCAL fixture family registry (the real ``vincent.quant.tasks`` is built elsewhere); fixture families
implement only the Item/Family/Verdict interface. Backends are scripted, replayed or an OpenAI-compatible backend with
an in-process fake transport: no network, no model."""
import json
import os
import random
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

import pytest

from vincent.benchmarks.realeval import harness as H
from vincent.improve import lineage as L
from vincent.quant.evaluation import backends as B
from vincent.quant.evaluation import contamination as QC
from vincent.quant.evaluation import datasets as D
from vincent.quant.evaluation import gates as G
from vincent.quant.evaluation import runner as R
from vincent.quant.evaluation.__main__ import main
from vincent.quant.evaluation.protocol import (ERROR_CLASSES, EvalItem, FamilyLike, fallback_numeric_verdict, numbers,
                                               parse_confidence, strip_think)

ROOT = Path(__file__).resolve().parents[1]
V5 = ROOT / "runs" / "gpu_smoke" / "quant_32b_a10_v5_all_20261209.json"
P8B = ROOT / "runs" / "gpu_smoke" / "quant_pilot_8b_a10_20261208.json"
KEY = b"k" * 32


# ---------------------------------------------------------------------------------------------- fixture families
@dataclass
class Item:
    id: str
    family: str
    split: str
    prompt: str
    answer: Any
    answer_kind: str = "number"
    tolerance: Any = 0
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Verdict:
    correct: bool
    extracted: Any
    error_class: str


TAIL = " Show your work, then end with a line ANSWER: <value>."


class Funding:
    name = "funding_rate"

    def generate(self, rng, split):
        notional = rng.randrange(1000, 200000, 1000)
        bps = rng.choice([b for b in range(-40, 41) if b])
        periods = rng.randint(1, 3)
        tpl = rng.choice(["t0", "t1"])
        if split == "test" and rng.random() < 0.3:
            tpl = "t2"                                     # test-only phrasing (template holdout by construction)
        variant = "long_pays" if bps > 0 else "long_receives"
        if tpl == "t2":
            p = f"Over {periods} funding periods at {bps} bps each, what does a {notional} USDT long collect (negative = pays)?"
        elif tpl == "t0":
            p = f"A long perpetual position with notional {notional} USDT faces a funding rate of {bps} bps per period for {periods} periods. What is the net funding cash flow to the long in USDT?"
        else:
            p = f"Funding is {bps} basis points each interval. Over {periods} intervals, how many USDT does a long holder of {notional} USDT notional receive (negative if paying)?"
        ans = -notional * bps * periods // 10000 if (notional * bps * periods) % 10000 == 0 else round(-notional * bps * periods / 10000, 4)
        iid = f"fund-{notional}-{bps}-{periods}-{tpl}"
        return Item(iid, self.name, split, p + TAIL, ans, "number", 1e-6,
                    {"variant": variant, "template": tpl, "params": {"notional": notional, "bps": bps, "periods": periods}})

    def check(self, item, reply):
        v = fallback_numeric_verdict(reply, item.answer, item.tolerance)
        return Verdict(v.correct, v.extracted, v.error_class)


class Risk:
    name = "risk_sizing"

    def generate(self, rng, split):
        equity = rng.randrange(10000, 500000, 5000)
        risk = rng.choice([0.5, 1, 1.5, 2])
        stop = rng.choice([1, 2, 4, 5])
        p = f"Account equity is {equity} USDT. Risk {risk}% of equity per trade with a stop {stop}% from entry. What position notional in USDT?"
        ans = round(equity * risk / stop, 4)
        return Item(f"risk-{equity}-{risk}-{stop}", self.name, split, p + TAIL, ans, "number", 0.01,
                    {"template": "r0", "params": {"equity": equity, "risk_pct": risk, "stop_pct": stop}})

    def check(self, item, reply):
        return Funding.check(self, item, reply)


class NetPnl:
    name = "net_pnl"

    def generate(self, rng, split):
        qty = rng.randint(1, 50)
        entry = rng.randrange(100, 5000, 10)
        exit_ = entry + rng.randrange(-300, 300, 10)
        fee = rng.choice([2, 4, 5])
        day = rng.randint(1, 60)
        snap = f"2026-{10 + (day - 1) // 30:02d}-{(day - 1) % 30 + 1:02d}"
        p = (f"[snapshot {snap}] Bought {qty} contracts at {entry} and sold at {exit_}; taker fee {fee} bps per side "
             f"on notional. Net PnL in USDT?")
        ans = round(qty * (exit_ - entry) - qty * (entry + exit_) * fee / 10000, 4)
        return Item(f"pnl-{qty}-{entry}-{exit_}-{fee}-{day}", self.name, split, p + TAIL, ans, "number", 0.01,
                    {"template": "p0", "params": {"qty": qty, "entry": entry, "exit": exit_, "fee_bps": fee},
                     "provenance": {"snapshot_date": snap, "source": "fixture"}})

    def check(self, item, reply):
        return Funding.check(self, item, reply)


FAMILIES = {f.name: f for f in (Funding(), Risk(), NetPnl())}
FAMILY_SPEC = "test_quant_evaluation:FAMILIES"


def frozen(n=20, seed=7, spec=None, split="test", kind="frozen", only=None):
    return D.build_eval_set(FAMILIES, spec or D.HoldoutSpec(), kind=kind, split=split, seed=seed, n_per_family=n,
                            only=only)


def train_rows(n=40, seed=99, families=("funding_rate", "risk_sizing"), exclude=None):
    rng = random.Random(seed)
    rows = []
    while len(rows) < n:
        f = FAMILIES[rng.choice(list(families))]
        it = f.generate(rng, "train")
        if exclude and it.prompt in exclude:
            continue
        rows.append({"family": it.family, "meta": it.meta,
                     "messages": [{"role": "user", "content": it.prompt},
                                  {"role": "assistant", "content": f"ANSWER: {it.answer}"}]})
    return rows


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def clean_contam(es, tmp_path, name="train.jsonl"):
    p = write_jsonl(tmp_path / name, train_rows(exclude={it.prompt for it in es.items()}))
    rep = QC.check(es, [p])
    assert rep["passed"], rep["reasons"]
    return rep, p


# ---------------------------------------------------------------------------------------------- protocol
def test_fixture_families_satisfy_protocol_and_reply_helpers():
    assert all(isinstance(f, FamilyLike) for f in FAMILIES.values())
    assert strip_think("<think>a\nb</think>\nANSWER: 3") == "\nANSWER: 3"
    assert parse_confidence("ANSWER: 1\nCONFIDENCE: 80%") == 0.8 and parse_confidence("CONFIDENCE: 0.25") == 0.25
    assert parse_confidence("ANSWER: 1") is None
    assert numbers("pay 1,000.50 and -3 then 2e3") == ["1000.5", "-3", "2000"]
    v = fallback_numeric_verdict
    assert v("<think>x</think>\nANSWER: -4066", "-4066").error_class == "correct"
    assert v("-4066\n</think>\n\n-4066", "-4066").error_class == "format"           # V5 malformed think
    assert v("360", "3600").error_class == "magnitude_error"                         # V5 factor ten
    assert v("ANSWER: 4066", "-4066").error_class == "sign_error"
    assert v("ANSWER: 4066.5", "4066").error_class == "rounding"
    assert v("ANSWER: 17", "4066").error_class == "wrong_value"
    assert v("ANSWER: abstain", "1").error_class == "abstain"
    assert set(ERROR_CLASSES) >= {"format", "sign_error", "magnitude_error", "rounding", "unit_error"}


# ---------------------------------------------------------------------------------------------- datasets
def test_frozen_sets_are_deterministic_content_hashed_and_fresh_records_seed():
    a, b = frozen(), frozen()
    assert a.set_id == b.set_id and a.manifest["items_sha256"] == b.manifest["items_sha256"]
    assert frozen(seed=8).set_id != a.set_id
    assert a.manifest["n_items"] == 60 and a.manifest["families"] == {"funding_rate": 20, "net_pnl": 20, "risk_sizing": 20}
    assert len({r["item"]["id"] for r in a.records}) == 60 and len(set(a.prompt_hashes())) == 60
    with pytest.raises(ValueError):
        D.build_eval_set(FAMILIES, D.HoldoutSpec(), kind="frozen", seed=None)
    f1 = D.build_eval_set(FAMILIES, D.HoldoutSpec(), kind="fresh", seed=None, n_per_family=4)
    f2 = D.build_eval_set(FAMILIES, D.HoldoutSpec(), kind="fresh", seed=None, n_per_family=4)
    assert isinstance(f1.manifest["seed"], int) and f1.manifest["seed"] != f2.manifest["seed"]
    again = D.build_eval_set(FAMILIES, D.HoldoutSpec(), kind="fresh", seed=f1.manifest["seed"], n_per_family=4)
    assert again.set_id == f1.set_id                                              # regenerable from the recorded seed


def test_holdout_axes_and_training_filter():
    spec = D.HoldoutSpec(families=["risk_sizing"], variants={"funding_rate": ["long_receives"]}, templates=["funding_rate:t1"],
                         param_ranges={"funding_rate": {"notional": [150000, 200000]}}, training_cutoff="2026-10-31")
    es = frozen(n=30, spec=spec)
    by = {r["item"]["id"]: r for r in es.records}
    for r in es.records:
        it = r["item"]
        if it["family"] == "risk_sizing":
            assert "family" in r["axes"]
        if it["meta"].get("variant") == "long_receives":
            assert "variant" in r["axes"]
        if it["meta"].get("template") == "t1":
            assert "template" in r["axes"]
        if it["family"] == "funding_rate" and it["meta"]["params"]["notional"] >= 150000:
            assert "param_range" in r["axes"]
        if it["family"] == "net_pnl":
            assert r["axes"] == ["temporal"] and it["meta"]["provenance"]["snapshot_date"] > "2026-10-31"
    assert es.manifest["dropped"].get("pre_cutoff_grounded", 0) > 0              # grounded items on/before cutoff
    assert {"family", "variant", "template", "param_range", "temporal"} <= set(es.manifest["axes"])
    assert not spec.trainable("risk_sizing", {}) and spec.trainable("funding_rate", {"variant": "long_pays", "template": "t0",
                                                                                     "params": {"notional": 1000}})
    assert not spec.trainable("net_pnl", {"provenance": {"snapshot_date": "2026-11-02"}})
    strict = D.HoldoutSpec(**{**spec.to_json(), "require_holdout_axis": True})
    es2 = frozen(n=10, spec=strict)
    assert all(r["axes"] for r in es2.records) and "in_distribution" not in es2.manifest["axes"]
    assert any(not r["axes"] for r in by.values())                               # non-strict keeps in-distribution stratum


class TrainHeldOut:
    """A family the generator never emits for train (whole-family holdout by construction)."""
    name = "liquidation"

    def generate(self, rng, split):
        if split == "train":
            raise ValueError("liquidation is held out of train")
        px = rng.randrange(100, 1000)
        return Item(f"liq-{px}", self.name, split, f"Liquidation price for entry {px} at 10x?" + TAIL, px * 0.9, "number",
                    0.01, {"variant": "isolated", "template": 0, "holdout_variant": True,
                           "params": {"entry": str(px)}, "band_params": {"entry": [100, 1000]}})

    def check(self, item, reply):
        return Funding.check(self, item, reply)


def test_train_support_probe_tags_generator_holdouts():
    fams = dict(FAMILIES, liquidation=TrainHeldOut())
    probe = D.probe_train_support(fams, n_per_family=100)
    assert probe["liquidation"]["n"] == 0 and "held out" in probe["liquidation"]["error"]
    assert "funding_rate::t2" not in probe["funding_rate"]["templates"] and probe["funding_rate"]["n"] == 100
    es = D.build_eval_set(fams, D.HoldoutSpec(param_ranges={"liquidation": {"entry": [100, 500]}}), seed=4,
                          n_per_family=20, probe=probe)
    assert es.manifest["train_probe"]["liquidation"]["n"] == 0
    for r in es.records:
        it = r["item"]
        if it["family"] == "liquidation":
            assert {"family", "variant", "declared_param_band"} <= set(r["axes"])
            assert ("param_range" in r["axes"]) == (float(it["meta"]["params"]["entry"]) <= 500)   # numeric strings
        if it["meta"].get("template") == "t2":
            assert "template" in r["axes"]
        if it["family"] == "risk_sizing":
            assert r["axes"] == []                       # inside the empirical train support: in-distribution
    assert any(r["item"]["meta"].get("template") == "t2" for r in es.records)
    # a training file containing a generator-declared holdout variant is a holdout violation
    assert not D.HoldoutSpec().trainable("liquidation", {"holdout_variant": True})


def test_eval_sets_are_immutable_and_tamper_evident(tmp_path):
    es = frozen(n=4)
    d = D.write_eval_set(es, tmp_path / "set")
    assert stat.S_IMODE(os.stat(d / "items.jsonl").st_mode) == 0o444
    assert D.write_eval_set(es, d) == d                                          # identical rewrite: no-op
    with pytest.raises(D.EvalSetIntegrityError):
        D.write_eval_set(frozen(n=4, seed=9), d)
    assert D.load_eval_set(d).set_id == es.set_id
    p = d / "items.jsonl"
    os.chmod(p, 0o644)
    p.write_text(p.read_text().replace("USDT", "USD", 1))
    with pytest.raises(D.EvalSetIntegrityError):
        D.load_eval_set(d)
    # consistent re-hash of the file but an edited item -> item hash mismatch
    import hashlib
    man = json.loads((d / "manifest.json").read_text())
    os.chmod(d / "manifest.json", 0o644)
    man["items_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    (d / "manifest.json").write_text(json.dumps(man))
    with pytest.raises(D.EvalSetIntegrityError, match="content hash"):
        D.load_eval_set(d)


# ---------------------------------------------------------------------------------------------- contamination
def test_contamination_clean_and_each_leak_kind_refused(tmp_path):
    es = frozen(n=10)
    rep, clean = clean_contam(es, tmp_path)
    assert rep["counts"] == {"exact": 0, "ngram8": 0, "numeric_tuple": 0, "param_tuple": 0}
    assert rep["training"][0]["rows"] == 40 and len(rep["training"][0]["sha256"]) == 64 and QC.verify_report(rep)
    base = json.loads("[" + ",".join(clean.read_text().splitlines()) + "]")
    it = es.items()[0]
    pnl = next(x for x in es.items() if x.family == "net_pnl")
    cases = {
        "exact": {"prompt": it.prompt, "response": "ANSWER: 1"},
        "ngram8": {"text": "Lecture notes. " + pnl.prompt.replace("Net PnL", "net profit") + f" Answer {pnl.answer}."},
        "numeric_tuple": {"prompt": "Different words entirely: " + " , ".join(numbers(it.prompt)[::-1])},
        "param_tuple": {"family": it.family, "meta": {"params": it.meta["params"]}, "prompt": "re-templated"},
    }
    for kind, row in cases.items():
        p = write_jsonl(tmp_path / f"{kind}.jsonl", base + [row])
        r = QC.check(es, [p])
        assert not r["passed"] and r["counts"][kind] >= 1, (kind, r["counts"])
        with pytest.raises(QC.ContaminationRefused):
            QC.require_clean(r, es.set_id)
    # holdout-axis violation in training (a held-out family trained on), canary, no training at all
    spec = D.HoldoutSpec(families=["net_pnl"])
    es2 = frozen(n=5, spec=spec)
    viol = write_jsonl(tmp_path / "viol.jsonl", base + [{"family": "net_pnl", "meta": {}, "prompt": "pnl lesson"}])
    r = QC.check(es2, [viol])
    assert not r["passed"] and r["holdout_violations"] == 1
    from vincent.evalsuite.contamination import CANARY
    can = write_jsonl(tmp_path / "canary.jsonl", base + [{"text": CANARY}])
    assert QC.check(es, [can])["canary_in_training"]
    assert not QC.check(es, [])["passed"]
    # tampered / mismatched report refused
    bad = dict(rep, passed=True, flagged_fraction=0.0, counts=rep["counts"], eval_set_id="x" * 64)
    with pytest.raises(QC.ContaminationRefused):
        QC.require_clean(bad, es.set_id)
    with pytest.raises(QC.ContaminationRefused):
        QC.require_clean(rep, frozen(n=10, seed=1).set_id)


def test_template_boilerplate_is_not_contamination(tmp_path):
    """Many training rows from the SAME templates (different numbers) must not flag eval items."""
    es = frozen(n=8, only=["funding_rate"])
    rows = train_rows(n=200, families=("funding_rate",), exclude={i.prompt for i in es.items()})
    rep = QC.check(es, [write_jsonl(tmp_path / "t.jsonl", rows)])
    assert rep["passed"] and rep["counts"]["ngram8"] == 0 and rep["max_containment"] < QC.Thresholds().ngram_containment


# ---------------------------------------------------------------------------------------------- runner
def test_runner_refuses_without_clean_contamination(tmp_path):
    es = frozen(n=3)
    with pytest.raises(QC.ContaminationRefused):
        R.run(B.ScriptedQuantBackend(0.5), es, tmp_path / "r", families=FAMILIES, contamination=None)
    p = write_jsonl(tmp_path / "leak.jsonl", [{"prompt": es.items()[0].prompt}])
    with pytest.raises(QC.ContaminationRefused):
        R.run(B.ScriptedQuantBackend(0.5), es, tmp_path / "r", families=FAMILIES, contamination=QC.check(es, [p]))
    assert not (tmp_path / "r" / "journal.jsonl").exists()


def test_runner_reports_family_cis_error_classes_tokens_loss_calibration(tmp_path):
    es = frozen(n=20)
    cont, _ = clean_contam(es, tmp_path)
    rep = R.run(B.ScriptedQuantBackend(0.6, seed=1), es, tmp_path / "run", families=FAMILIES, contamination=cont,
                loss_fn=lambda it: 0.1 + (len(it.prompt) % 7) / 100, max_output_chars=30)
    s = rep["summary"]
    assert rep["complete"] and rep["units_done"] == 60 and rep["evidence"]["level"] == "L0"
    assert set(s["families"]) == set(FAMILIES)
    for blk in s["families"].values():
        assert blk["n"] == 20 and len(blk["wilson95"]) == 2 and blk["loss"]["n"] == 20
    errs = s["overall"]["errors"]["counts"]
    assert errs["correct"] == s["overall"]["correct"]
    assert {"sign_error", "magnitude_error", "format", "rounding"} <= set(errs)
    assert s["overall"]["format_error_rate"] == round(errs["format"] / 60, 4)
    assert s["tokens"]["completion"]["mean"] > 0 and s["tokens"]["completion"]["median"] > 0
    assert s["calibration"]["n"] == 60 and s["confidence_coverage"] == 1.0
    assert s["loss"]["n"] == 60 and s["strata"]["in_distribution"]["n"] == 60
    rows = R.load_run(tmp_path / "run")["rows"]
    assert all(len(r["raw_output"]) <= 30 for r in rows) and any(r["output_truncated"] for r in rows)
    assert all(r["score_source"] == "exact_match" for r in rows)
    md = (tmp_path / "run" / "report.md").read_text()
    assert "funding_rate" in md and "Evidence L0" in md
    # resumable: a second run does not re-score anything
    calls = []
    bk = B.ScriptedQuantBackend(0.6, seed=1)
    orig = bk.chat
    bk.chat = lambda *a, **k: calls.append(1) or orig(*a, **k)
    R.run(bk, es, tmp_path / "run", families=FAMILIES, contamination=cont, loss_fn=lambda it: 0.1 + (len(it.prompt) % 7) / 100,
          max_output_chars=30)
    assert calls == []
    # edited report detected
    rp = tmp_path / "run" / "report.json"
    d = json.loads(rp.read_text())
    d["summary"]["overall"]["accuracy"] = 1.0
    rp.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="digest"):
        R.load_run(tmp_path / "run")


def test_raw_outputs_redact_secrets_and_missing_recordings_fail(tmp_path):
    es = frozen(n=2, only=["risk_sizing"])
    cont, _ = clean_contam(es, tmp_path)
    secret = "sk-ant-" + "A1b2C3d4" * 6
    items = es.items()
    replay = B.ReplayBackend({items[0].id: f"key {secret}\nANSWER: {items[0].answer}"}, id="rec", model="m")
    rep = R.run(replay, es, tmp_path / "rp", families=FAMILIES, contamination=cont)
    rows = {r["item"]: r for r in R.load_run(tmp_path / "rp")["rows"]}
    assert secret not in json.dumps(rows) and "[REDACTED" in rows[items[0].id]["raw_output"]
    assert rows[items[0].id]["correct"] and rows[items[1].id]["error_class"] == "format"
    assert rows[items[1].id]["error"] == "missing_recording" and rep["evidence"]["level"] == "L1"


def _fake_transport(es, acc, wrong="sign", conf=False):
    by_prompt = {it.prompt: it for it in es.items()}

    def transport(spec, messages, seed):
        it = by_prompt[messages[-1]["content"]]
        u = random.Random(it.id).random()
        if u < acc:
            text = f"<think>ok</think>\nANSWER: {it.answer}"
        elif wrong == "format":
            text = f"{it.answer}\n</think>\n{it.answer}"
        else:
            text = f"ANSWER: {-float(it.answer) if float(it.answer) else 1}"
        return {"text": text, "prompt_tokens": 50, "completion_tokens": 20}
    return transport


def _openai(es, acc, id, wrong="sign", budget=None):
    spec = H.ModelSpec(id=id, base_url="http://127.0.0.1:9/v1", model=id, price_in=0.0, price_out=0.0, max_tokens=64)
    return B.OpenAIBackend(spec, budget or H.Budget(10000, 10 ** 8, 0.0), allow_provider_calls=True, revision="r1",
                           transport=_fake_transport(es, acc, wrong))


def test_openai_backend_requires_flag_and_respects_budget(tmp_path):
    es = frozen(n=5)
    spec = H.ModelSpec(id="m", base_url="http://127.0.0.1:9/v1", model="m", price_in=0.0, price_out=0.0)
    with pytest.raises(B.ProviderCallsRefused):
        B.OpenAIBackend(spec, H.Budget(1, 1, 0.0))
    cont, _ = clean_contam(es, tmp_path)
    rep = R.run(_openai(es, 0.5, "m", budget=H.Budget(4, 10 ** 6, 0.0)), es, tmp_path / "b", families=FAMILIES,
                contamination=cont)
    assert rep["stopped"] and "request cap" in rep["stopped"] and rep["units_done"] == 4 and not rep["complete"]
    assert rep["budget"]["requests"] == 4


# ---------------------------------------------------------------------------------------------- gates
@pytest.fixture()
def gate_world(tmp_path):
    test = frozen(n=20)
    val = frozen(n=10, seed=1234, split="validation")
    cont, _ = clean_contam(test, tmp_path)
    log = G.make_selection_log(val, [{"kind": "early_stopping", "metric": "val_loss", "chosen_step": 18},
                                     {"kind": "lr_selection", "metric": "val_loss", "chosen": 1e-4}], run_id="v6")

    def scored(name, acc, loss, wrong="sign", es=test, contam=cont):
        R.run(_openai(es, acc, name, wrong), es, tmp_path / name, families=FAMILIES, contamination=contam,
              losses={it.id: loss for it in es.items()})
        return R.load_run(tmp_path / name)
    return {"test": test, "val": val, "cont": cont, "log": log, "scored": scored, "tmp": tmp_path}


def test_gate_passes_real_gain_signs_and_records_lineage(gate_world):
    w = gate_world
    base, cand = w["scored"]("base", 0.35, 0.50), w["scored"]("cand", 0.95, 0.40)
    rep = G.evaluate(base, cand, eval_set=w["test"], contamination=w["cont"], selection_log=w["log"], signing_key=KEY)
    assert rep["promotable"], {k: v for k, v in rep["checks"].items() if not v["passed"]}
    pg = rep["checks"]["paired_accuracy_gain"]
    assert pg["lost"] == 0 and pg["mcnemar_p"] < 0.05 and pg["ci95"][0] > 0 and pg["n"] == 60
    assert rep["signed"] and G.verify(rep, KEY) and not G.verify(rep, b"z" * 32)
    led = L.LineageLedger()
    row = G.record_candidate(led, rep, model="vincent-quant", version="v6", manifest_sha256="a" * 64,
                             data_sha256="b" * 64, config_sha256="c" * 64, key=KEY)
    assert row["evidence_sha256"] == rep["report_sha256"] and led.verify_chain() == 1
    forged = dict(rep, checks={**rep["checks"]})
    forged["checks"]["eval_loss_not_increased"] = {"passed": True, "base": 9}
    assert not G.verify(forged, KEY)
    with pytest.raises(G.GateError):
        G.record_candidate(led, forged, model="m", version="x", manifest_sha256="a" * 64, data_sha256="b" * 64,
                           config_sha256="c" * 64, key=KEY)
    unsigned = G.evaluate(base, cand, eval_set=w["test"], contamination=w["cont"], selection_log=w["log"])
    if not os.environ.get("VINCENT_PROMOTION_SIGNING_KEY"):
        assert not unsigned["signed"] and G.verify(unsigned, require_signature=False)


def test_gate_fails_each_independent_condition(gate_world):
    w = gate_world
    base, cand = w["scored"]("base", 0.35, 0.50), w["scored"]("cand", 0.95, 0.40)
    ev = lambda **kw: G.evaluate(**{"base": base, "candidate": cand, "eval_set": w["test"], "contamination": w["cont"],
                                    "selection_log": w["log"], **kw})
    assert ev()["promotable"]
    # test set used for early stopping / missing or unnamed selection log
    on_test = G.make_selection_log(w["test"], [{"kind": "early_stopping"}])
    assert ev(selection_log=on_test)["failed"] == ["test_set_independent"]
    assert ev(selection_log=None)["failed"] == ["test_set_independent"]
    unnamed = {"schema": G.SELECTION_SCHEMA, "decisions": [{"kind": "lr_selection", "chosen": 3e-4}]}
    assert "without a dataset id" in ev(selection_log=unnamed)["checks"]["test_set_independent"]["reason"]
    leaky = dict(w["log"], validation_item_hashes=w["test"].item_hashes()[:1])
    leaky.pop("log_sha256")
    assert ev(selection_log=leaky)["failed"] == ["test_set_independent"]
    # loss increased (V5 pattern) / loss missing
    worse = w["scored"]("cand_loss", 0.95, 0.60)
    assert ev(candidate=worse)["failed"] == ["eval_loss_not_increased"]
    noloss = dict(cand, rows=[dict(r, loss=None) for r in cand["rows"]],
                  report=dict(cand["report"], summary=dict(cand["report"]["summary"], loss={"n": 0, "mean": None})))
    assert "eval_loss_not_increased" in ev(candidate=noloss)["failed"]
    # format errors increased (malformed <think>)
    fmt = w["scored"]("cand_fmt", 0.90, 0.40, wrong="format")
    r = ev(candidate=fmt)
    assert "format_errors_not_increased" in r["failed"] and r["checks"]["format_errors_not_increased"]["candidate"] > 0
    # funding regression while overall improves
    rows = [dict(x) for x in cand["rows"]]
    lost_funding = 0
    for x in rows:
        b = next(y for y in base["rows"] if y["item"] == x["item"])
        if x["family"] == "funding_rate" and b["correct"] and lost_funding < 1:
            x.update(correct=False, ok=False, error_class="sign_error")
            lost_funding += 1
    r = ev(candidate=dict(cand, rows=rows))
    assert "guarded_families_non_regressing" in r["failed"]
    assert any("do not match its report" in p for p in r["checks"]["frozen_test_set"]["problems"])   # rows edited
    no_risk = G.GateConfig(guarded_families=["*funding*", "*liquidation*"])
    assert "guarded_families_non_regressing" in ev(config=no_risk)["failed"]          # guarded family absent
    # contamination: missing, failing, or a different report than the runs used
    assert ev(contamination=None)["failed"] == ["contamination_passed"]
    other, _ = clean_contam(w["test"], w["tmp"], name="other.jsonl")
    other = QC.check(w["test"], [w["tmp"] / "other.jsonl", w["tmp"] / "train.jsonl"])
    assert ev(contamination=other)["failed"] == ["contamination_passed"]
    # fresh (non-frozen) set / not the scored set
    fresh = D.build_eval_set(FAMILIES, D.HoldoutSpec(), kind="fresh", seed=5, n_per_family=20)
    assert "frozen_test_set" in ev(eval_set=fresh)["failed"]
    import copy
    tampered = copy.deepcopy(w["test"])
    tampered.records[0]["item"]["answer"] = 0                                    # answer key edited in memory
    assert "frozen_test_set" in ev(eval_set=tampered)["failed"]
    # executed evidence only: scripted harness and judge-scored rows refused
    R.run(B.ScriptedQuantBackend(0.99, seed=3), w["test"], w["tmp"] / "scr", families=FAMILIES, contamination=w["cont"],
          losses={it.id: 0.3 for it in w["test"].items()})
    assert "executed_evidence_only" in ev(candidate=R.load_run(w["tmp"] / "scr"))["failed"]
    judged = dict(cand, rows=[dict(x, llm_judge_score=1.0) for x in cand["rows"]])
    assert "executed_evidence_only" in ev(candidate=judged)["failed"]
    # no significant gain: same model twice
    same = ev(candidate=w["scored"]("base2", 0.35, 0.50))
    assert "paired_accuracy_gain" in same["failed"] and same["checks"]["paired_accuracy_gain"]["mcnemar_p"] == 1.0


def test_gate_rejects_v5_and_8b_pilot_reported_numbers():
    b5, c5 = G.reported_fixture(V5)
    r5 = G.evaluate(b5, c5, eval_set=None, contamination=None, selection_log=None)
    assert not r5["promotable"]
    assert {"paired_accuracy_gain", "eval_loss_not_increased", "format_errors_not_increased"} <= set(r5["failed"])
    pg = r5["checks"]["paired_accuracy_gain"]
    assert (pg["base_correct"], pg["candidate_correct"], pg["n"], pg["gained"], pg["lost"]) == (6, 6, 8, 0, 0)
    loss = r5["checks"]["eval_loss_not_increased"]
    assert loss["base"] == pytest.approx(0.097137, abs=1e-6) and loss["candidate"] == pytest.approx(0.253913, abs=1e-6)
    assert r5["checks"]["format_errors_not_increased"]["candidate"] == 0.125      # malformed </think> funding reply
    funding = [r for r in c5["rows"] if r["family"] == "funding"]
    assert sorted(r["error_class"] for r in funding) == ["format", "magnitude_error"]

    b8, c8 = G.reported_fixture(P8B)
    r8 = G.evaluate(b8, c8, eval_set=None, contamination=None, selection_log=None)
    assert not r8["promotable"] and "paired_accuracy_gain" in r8["failed"]
    pg = r8["checks"]["paired_accuracy_gain"]
    assert (pg["gained"], pg["lost"], pg["mcnemar_p"]) == (3, 0, 0.25)
    assert r8["checks"]["eval_loss_not_increased"]["passed"]                      # loss fell, still not promotable
    assert "McNemar p=0.25 >= alpha=0.05" in pg["reasons"]
    for r in (r5, r8):
        assert {"frozen_test_set", "contamination_passed", "test_set_independent", "executed_evidence_only"} <= set(r["failed"])
        with pytest.raises(G.GateError):
            G.record_candidate(L.LineageLedger(), G.sign(r, KEY), model="m", version="v", manifest_sha256="a" * 64,
                               data_sha256="b" * 64, config_sha256="c" * 64, key=KEY)
    # even with every other condition granted, the 8B paired result alone fails at n=8
    lenient = G.GateConfig(min_items=1)
    assert "paired_accuracy_gain" in G.evaluate(b8, c8, eval_set=None, contamination=None, selection_log=None,
                                                config=lenient)["failed"]


# ---------------------------------------------------------------------------------------------- CLI
def test_cli_build_contaminate_run_compare_gate(tmp_path, capsys):
    s = tmp_path / "set"
    assert main(["build-sets", "--families", FAMILY_SPEC, "--out", str(s), "--seed", "3", "--n-per-family", "5",
                 "--holdout-families", "net_pnl", "--training-cutoff", "2026-10-15"]) == 0
    built = json.loads(capsys.readouterr().out)
    assert built["n_items"] == 15 and built["axes"]["family"] == 5
    es = D.load_eval_set(s)
    train = write_jsonl(tmp_path / "train.jsonl", train_rows(exclude={i.prompt for i in es.items()}))
    assert main(["contamination", "--set", str(s), "--train", str(train), "--out", str(tmp_path / "c.json")]) == 0
    leak = write_jsonl(tmp_path / "leak.jsonl", [{"prompt": es.items()[0].prompt}])
    capsys.readouterr()
    assert main(["run", "--families", FAMILY_SPEC, "--set", str(s), "--train", str(leak), "--scripted", "0.5",
                 "--out", str(tmp_path / "refused")]) == 4
    assert "refused" in capsys.readouterr().out and not (tmp_path / "refused" / "journal.jsonl").exists()
    for name, p in (("a", "0.4"), ("b", "0.8")):
        assert main(["run", "--families", FAMILY_SPEC, "--set", str(s), "--train", str(train), "--scripted", p,
                     "--out", str(tmp_path / name)]) == 0
    capsys.readouterr()
    assert main(["compare", str(tmp_path / "a"), str(tmp_path / "b")]) == 0
    cmp = json.loads(capsys.readouterr().out)
    assert cmp["paired"] == 15 and cmp["same_eval_set"] and "mcnemar_p" in cmp["overall"]
    assert main(["gate", "--set", str(s), "--base", str(tmp_path / "a"), "--candidate", str(tmp_path / "b"),
                 "--contamination", str(tmp_path / "a" / "contamination.json"), "--out", str(tmp_path / "g.json")]) == 3
    g = json.loads((tmp_path / "g.json").read_text())
    assert not g["promotable"] and "executed_evidence_only" in g["failed"] and "test_set_independent" in g["failed"]
    assert main(["gate", "--fixture", str(V5)]) == 3
    assert main(["run", "--families", FAMILY_SPEC, "--fresh", "--seed", "11", "--n-per-family", "3", "--train", str(train),
                 "--scripted", "0.5", "--out", str(tmp_path / "fresh")]) == 0
    assert D.load_eval_set(tmp_path / "fresh" / "eval_set").manifest["kind"] == "fresh"
    capsys.readouterr()
    assert main(["compare", str(tmp_path / "a"), str(tmp_path / "fresh")]) == 0
    pert = json.loads(capsys.readouterr().out)
    assert not pert["same_eval_set"] and pert["perturbation_gap"]["n_original"] == 15
    models = tmp_path / "models.yaml"
    models.write_text("models:\n  - id: local\n    base_url: http://127.0.0.1:9/v1\n    model: m\n    price_per_mtok: {input: 0, output: 0}\n")
    with pytest.raises(SystemExit) as e:
        main(["run", "--families", FAMILY_SPEC, "--set", str(s), "--train", str(train), "--models", str(models),
              "--out", str(tmp_path / "nocalls")])
    assert e.value.code == 2


def _chat(es_items):
    return [{"messages": [{"role": "user", "content": it.prompt}, {"role": "assistant", "content": f"ANSWER: {it.answer}"}],
             "family": it.family} for it in es_items]


def test_training_selection_log_is_accepted_by_gate_and_test_misuse_is_refused(tmp_path):
    """Integration: vincent.quant.training writes the log, vincent.quant.evaluation.gates checks it."""
    from vincent.quant.training import data as TD, quality as Q
    test = frozen(n=10, seed=7)
    val_items = [r["item"] for r in frozen(n=10, seed=11, split="validation").records]
    tr_items = [r["item"] for r in frozen(n=10, seed=23, split="train").records]
    to_item = lambda d: type("I", (), {"prompt": d["prompt"], "answer": d["answer"], "family": d["family"]})
    test_rows = _chat([to_item(r["item"]) for r in test.records])
    val_rows, tr_rows = _chat([to_item(d) for d in val_items]), _chat([to_item(d) for d in tr_items])

    def run(read_test_early):
        g = TD.SplitGuard(tr_rows, val_rows, test_rows)
        st, log = Q.EarlyStopper(patience=1), Q.SelectionLog(g)
        if read_test_early:
            _ = g.test
        for step, v in [(1, 0.5), (2, 0.4), (3, 0.45)]:
            log.consider(step, v)
            if st.update(step, v):
                break
        return log.write(tmp_path / f"sel_{read_test_early}.json", st)

    written = run(False)
    ok = G.check_selection_log(json.loads((tmp_path / "sel_False.json").read_text()), test)
    assert ok["passed"], ok
    assert written["decisions"] and all(d["dataset_sha256"] == written["validation_set_id"] for d in written["decisions"])
    bad = G.check_selection_log(run(True), test)
    assert not bad["passed"] and "TEST read" in bad["reason"]
    leaked = run(False)
    leaked["validation_prompt_hashes"] = leaked["validation_prompt_hashes"] + test.prompt_hashes()[:1]
    from vincent.quant.evaluation.protocol import sha256_json
    leaked["log_sha256"] = sha256_json({k: v for k, v in leaked.items() if k != "log_sha256"})
    assert not G.check_selection_log(leaked, test)["passed"]
    edited = run(False)
    edited["decisions"][0]["dataset_sha256"] = test.set_id
    assert "digest mismatch" in G.check_selection_log(edited, test)["reason"]


def test_notebook_api_records_replays_and_gates(tmp_path):
    """V6 notebook path: record base/candidate replies with a generate() callable, then gate via replay scoring."""
    from vincent.quant.evaluation import notebook_api as NB
    test = frozen(n=25)
    D.write_eval_set(test, tmp_path / "test_set")
    es = D.load_eval_set(tmp_path / "test_set")
    train = tmp_path / "train.jsonl"
    write_jsonl(train, train_rows(n=40, seed=5))
    val = frozen(n=10, seed=1234, split="validation")
    (tmp_path / "sel.json").write_text(json.dumps(G.make_selection_log(val, [{"kind": "early_stopping"}])))
    answers = {it.prompt: it.answer for it in es.items()}
    flip = {it.prompt for i, it in enumerate(es.items()) if i % 3}

    def base_gen(messages):            # wrong on 2/3 of items (sign), right otherwise
        p = messages[-1]["content"]
        return f"ANSWER: -{answers[p]}" if p in flip else f"ANSWER: {answers[p]}"

    calls = []

    def cand_gen(messages):
        calls.append(1)
        return f"<think>w</think>\nANSWER: {answers[messages[-1]['content']]}"

    NB.record_replies(base_gen, es, tmp_path / "base.jsonl")
    r = NB.record_replies(cand_gen, es, tmp_path / "cand.jsonl")
    NB.record_replies(cand_gen, es, tmp_path / "cand.jsonl")          # resumable: no regeneration
    assert r["n"] == len(es.records) and len(calls) == len(es.records)
    rep = NB.evaluate_candidate(eval_set_dir=tmp_path / "test_set", train_paths=[train],
                                selection_log_path=tmp_path / "sel.json", base_replies=tmp_path / "base.jsonl",
                                candidate_replies=tmp_path / "cand.jsonl", out_dir=tmp_path / "runs",
                                model="qwen3-32b", revision="r", families=FAMILIES,
                                losses_base={it.id: 0.5 for it in es.items()},
                                losses_candidate={it.id: 0.4 for it in es.items()})
    assert rep["promotable"], rep["failed"]
    # same candidate, but the training log says the test set was read before selection
    bad = json.loads((tmp_path / "sel.json").read_text())
    bad["test_accessed"] = True
    bad["log_sha256"] = __import__("vincent.quant.evaluation.protocol", fromlist=["x"]).sha256_json(
        {k: v for k, v in bad.items() if k != "log_sha256"})
    (tmp_path / "sel_bad.json").write_text(json.dumps(bad))
    rep2 = NB.evaluate_candidate(eval_set_dir=tmp_path / "test_set", train_paths=[train],
                                 selection_log_path=tmp_path / "sel_bad.json", base_replies=tmp_path / "base.jsonl",
                                 candidate_replies=tmp_path / "cand.jsonl", out_dir=tmp_path / "runs2",
                                 model="qwen3-32b", revision="r", families=FAMILIES,
                                 losses_base={it.id: 0.5 for it in es.items()},
                                 losses_candidate={it.id: 0.4 for it in es.items()})
    assert not rep2["promotable"]


def test_notebook_api_record_losses_on_references(tmp_path):
    """Per-item assistant-only loss on the reference solution (the gate's eval-loss check): resumable, finite only."""
    from vincent.quant.evaluation import notebook_api as NB
    es = D.load_eval_set(Path(__file__).resolve().parents[1] / "data/quant/eval/frozen_test_v1")   # has references
    seen = []

    def loss(messages):
        seen.append(messages)
        assert messages[-1]["role"] == "assistant" and messages[-2]["role"] == "user"
        return 0.25 + len(messages[-1]["content"]) * 1e-4

    m = NB.record_losses(loss, es, tmp_path / "l.jsonl")
    assert set(m) == {it.id for it in es.items()} and len(seen) == len(es.records)
    assert all(s[-1]["content"] == it.reference for s, it in zip(seen, es.items()))
    assert NB.record_losses(loss, es, tmp_path / "l.jsonl") == m and len(seen) == len(es.records)   # no recompute
    with pytest.raises(ValueError, match="non-finite"):
        NB.record_losses(lambda _m: float("nan"), es, tmp_path / "nan.jsonl")
    D.write_eval_set(frozen(n=3), tmp_path / "noref")                    # items without a reference solution
    with pytest.raises(ValueError, match="no reference"):
        NB.record_losses(loss, D.load_eval_set(tmp_path / "noref"), tmp_path / "x.jsonl")

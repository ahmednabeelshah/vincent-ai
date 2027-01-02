"""Tests for vincent.routing: dataset parsing and cluster-level splits (anti-leak), overlap audit, metrics, routers."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vincent.routing import dataset as D  # noqa: E402
from vincent.routing import metrics as Mx  # noqa: E402
from vincent.routing import routers as R  # noqa: E402

K = R.K


# ---------------------------------------------------------------- dataset parsing / splits
SRC = """# comment line
## cluster: cooking
coding|easy|-|write a python function for a recipe\\nwith two lines
general|medium|amb=creative|tell me about soup
## cluster: travel
multilingual|hard|lang=ur,amb=general|مجھے سفر کا مشورہ دیں
"""


def test_parse_source_fields_and_escapes(tmp_path):
    p = tmp_path / "batch_z.txt"
    p.write_text(SRC, encoding="utf-8")
    rows = D.parse_source(p)
    assert [r["label"] for r in rows] == ["coding", "general", "multilingual"]
    assert rows[0]["text"] == "write a python function for a recipe\nwith two lines" and rows[0]["lang"] == "en"
    assert rows[1]["ambiguous"] and rows[1]["alt_label"] == "creative" and rows[1]["cluster"] == "cooking"
    assert rows[2]["lang"] == "ur" and rows[2]["alt_label"] == "general" and rows[2]["batch"] == "z"


@pytest.mark.parametrize("bad", ["nonsense|easy|-|x", "coding|extreme|-|x", "coding|easy|amb=nope|x"])
def test_parse_source_rejects_bad_rows(tmp_path, bad):
    p = tmp_path / "batch_q.txt"
    p.write_text("## cluster: c\n" + bad + "\n")
    with pytest.raises(ValueError):
        D.parse_source(p)


def test_parse_source_row_before_cluster_is_an_error(tmp_path):
    p = tmp_path / "batch_q.txt"
    p.write_text("coding|easy|-|x\n")
    with pytest.raises(ValueError):
        D.parse_source(p)


def synthetic_rows(batches=("a", "b"), clusters=6, per=3):
    return [{"batch": b, "cluster": f"{b}-c{c}", "text": f"{b}{c}{i}"} for b in batches for c in range(clusters) for i in range(per)]


def test_assign_splits_is_cluster_level_stratified_and_deterministic():
    rows = synthetic_rows()
    D.assign_splits(rows)
    by_cluster = {}
    for r in rows:
        by_cluster.setdefault(r["cluster"], set()).add(r["split"])
    assert all(len(v) == 1 for v in by_cluster.values())                  # a cluster never spans two splits
    for b in ("a", "b"):                                                  # every batch feeds every split
        got = {}
        for r in rows:
            if r["batch"] == b:
                got.setdefault(r["split"], set()).add(r["cluster"])
        assert {k: len(v) for k, v in got.items()} == {"test": 2, "dev": 1, "train": 3}
    again = synthetic_rows()
    D.assign_splits(again)
    assert [r["split"] for r in rows] == [r["split"] for r in again]
    other = synthetic_rows()
    D.assign_splits(other, seed=7)
    assert [r["split"] for r in rows] != [r["split"] for r in other]


def test_build_assigns_ids_and_roundtrips_jsonl(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "batch_a.txt").write_text("\n".join(f"## cluster: c{i}\ncoding|easy|-|text {i}" for i in range(5)) + "\n")
    rows = D.build(src)
    assert [r["id"] for r in rows] == [f"rt{i:04d}" for i in range(5)] and {r["split"] for r in rows} == {"test", "dev", "train"}
    out = tmp_path / "x.jsonl"
    D.write_jsonl(rows, out)
    back = D.load(out)
    assert [r["text"] for r in back] == [r["text"] for r in rows] and back[0]["split"] == rows[0]["split"]


# ---------------------------------------------------------------- the shipped dataset
@pytest.fixture(scope="module")
def rows():
    return D.load()


def test_shipped_dataset_integrity(rows):
    assert len(rows) == D.N_ROWS == 405
    assert len({r["id"] for r in rows}) == len(rows)
    assert {r["label"] for r in rows} == set(D.CLASSES)
    assert {r["split"] for r in rows} == {"train", "dev", "test"}
    assert all(r["label"] != r["alt_label"] for r in rows)
    assert all((r["alt_label"] is None) == (not r["ambiguous"]) for r in rows)
    assert all(chr(0x2014) not in r["text"] for r in rows)


def test_shipped_dataset_has_no_cluster_leak_and_every_class_in_every_split(rows):
    spl = {}
    for r in rows:
        spl.setdefault(r["cluster"], set()).add(r["split"])
    assert all(len(v) == 1 for v in spl.values())
    for s in ("train", "dev", "test"):
        assert {r["label"] for r in D.split(rows, s)} == set(D.CLASSES), s
    assert len({r["text"] for r in rows}) == len(rows)                    # no exact duplicate prompts at all


def test_shipped_dataset_overlap_audit_is_clean(rows):
    tr, te = [r["text"] for r in D.split(rows, "train")], [r["text"] for r in D.split(rows, "test")]
    rep = D.overlap_report(tr, te)
    assert rep["near_dup_frac"] == 0.0 and rep["char5_maxjaccard_max"] < 0.5
    assert rep["word3_frac_seen_mean"] < 0.1


def test_load_refuses_a_tampered_dataset(tmp_path, monkeypatch):
    for p in D.DATA_DIR.glob("part_*.jsonl"):
        (tmp_path / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "part_0.jsonl").write_text((tmp_path / "part_0.jsonl").read_text(encoding="utf-8").replace("a", "b", 1), encoding="utf-8")
    monkeypatch.setattr(D, "DATA_DIR", tmp_path)
    with pytest.raises(ValueError, match="DATA_SHA256"):
        D.load()
    assert len(D.load(tmp_path, verify=False)) == 405


def test_overlap_report_extremes():
    same = D.overlap_report(["the quick brown fox jumps"], ["the quick brown fox jumps"])
    assert same["near_dup_frac"] == 1.0 and same["char5_maxjaccard_max"] == pytest.approx(1.0) and same["word3_frac_seen_mean"] == 1.0
    far = D.overlap_report(["alpha beta gamma delta"], ["zzzz yyyy xxxx wwww"])
    assert far["near_dup_frac"] == 0.0 and far["word3_frac_seen_mean"] == 0.0
    assert D.overlap_report([], ["a b c d"])["char5_maxjaccard_max"] == 0.0


def test_ngram_helpers():
    assert D.word_ngrams("A b c d", 3) == {("a", "b", "c"), ("b", "c", "d")} and D.word_ngrams("a b", 3) == set()
    assert D.char_ngrams("ab  cd", 3) == {"ab ", "b c", " cd"}


# ---------------------------------------------------------------- metrics
def test_accuracy_macro_f1_hand_computed():
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([0, 1, 1, 1, 2, 0])
    assert Mx.accuracy(p, y) == pytest.approx(4 / 6)
    # class 0: tp=1 fp=1 fn=1 -> 2/4 ; class 1: tp=2 fp=1 fn=0 -> 4/5 ; class 2: tp=1 fp=0 fn=1 -> 2/3
    assert Mx.macro_f1(p, y, 3) == pytest.approx((0.5 + 0.8 + 2 / 3) / 3)
    assert Mx.macro_f1(p, y, 5) == pytest.approx((0.5 + 0.8 + 2 / 3) / 3)   # absent classes are skipped, not averaged as 0


def test_ece_and_nll_boundaries():
    y = np.array([0, 1, 2, 0])
    perfect = np.eye(3)[y]
    assert Mx.ece(perfect, y) == pytest.approx(0.0) and Mx.nll(perfect, y) == pytest.approx(0.0, abs=1e-6)
    confident_wrong = np.eye(3)[(y + 1) % 3]
    assert Mx.ece(confident_wrong, y) == pytest.approx(1.0)
    uniform = np.full((4, 3), 1 / 3)
    assert Mx.nll(uniform, y) == pytest.approx(math.log(3), rel=1e-6)


def test_bootstrap_ci_and_paired_bootstrap():
    rng = np.random.default_rng(0)
    c = (rng.random(200) < 0.7).astype(float)
    ci = Mx.bootstrap_ci(lambda idx: float(c[idx].mean()), len(c))
    assert ci["lo"] < ci["point"] < ci["hi"] and ci["hi"] - ci["lo"] < 0.2
    assert Mx.bootstrap_ci(lambda idx: float(c[idx].mean()), len(c), seed=1) == Mx.bootstrap_ci(lambda idx: float(c[idx].mean()), len(c), seed=1)
    better = np.minimum(1.0, c + (rng.random(200) < 0.15))
    d = Mx.paired_bootstrap(better, c)
    assert d["significant"] and d["lo"] > 0
    assert not Mx.paired_bootstrap(c, c)["significant"] and Mx.paired_bootstrap(c, c)["diff"] == 0.0


# ---------------------------------------------------------------- calibration
def test_temperature_recovers_overconfidence_and_identity():
    rng = np.random.default_rng(1)
    n = 600
    y = rng.integers(0, K, n)
    logit = rng.normal(0, 1, (n, K))
    logit[np.arange(n), y] += 1.0                         # weak signal
    over = R._softmax(logit * 5.0)                        # over-confident: true temperature is 5 relative to `logit`
    T = R.fit_temperature(over, y)
    assert T > 2.5
    assert Mx.nll(R.apply_temperature(over, T), y) < Mx.nll(over, y)
    assert R.apply_temperature(over, 1.0) is over
    assert R._softmax(np.array([[1000.0, 1000.0, -1000.0]])).sum() == pytest.approx(1.0)


# ---------------------------------------------------------------- features
CORPUS = ["write python code", "fix this python bug", "summarise the article", "translate to urdu", "مجھے مدد چاہیے"]


def test_tfidf_rows_are_unit_norm_and_script_agnostic():
    f = R.CharTfidf().fit(CORPUS)
    X = f.transform(CORPUS + ["completely unseen اردو"])
    norms = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())
    assert np.allclose(norms, 1.0)
    assert np.asarray(f.transform(["مجھے مدد"]).sum(1))[0, 0] > 0      # Urdu produces features


def test_tfidf_idf_formula_and_sublinear_tf():
    f = R.CharTfidf(lo=2, hi=2).fit(["aa bb", "aa cc"])
    j = f.vocab["w:aa"]
    assert f.idf[j] == pytest.approx(1 + math.log((1 + 2) / (1 + 2)))          # in both docs
    k = f.vocab["w:bb"]
    assert f.idf[k] == pytest.approx(1 + math.log(3 / 2))
    c = f._grams("aa aa aa")
    assert c["w:aa"] == 3


# ---------------------------------------------------------------- routers on a separable toy problem
LAB = ["coding", "general", "reasoning"]
TOY = {"coding": ["write a python function", "fix this javascript bug", "def foo class method compile error", "rust borrow checker error"],
       "general": ["tell me about your day", "what is the capital of france", "recommend a good movie", "who wrote hamlet"],
       "reasoning": ["prove that the sum is even", "step by step logic puzzle", "derive the probability carefully", "solve this riddle using deduction"]}
TX = [t for l in LAB for t in TOY[l]]
TY = [l for l in LAB for _ in TOY[l]]


@pytest.mark.parametrize("mk", [lambda: R.LogRegRouter(), lambda: R.KNNRouter(k=3)])
def test_classical_routers_fit_toy_and_emit_valid_distributions(mk):
    m = mk().fit(TX, TY)
    P = m.proba(TX + ["unseen text about python bug"])
    assert P.shape == (13, K) and np.allclose(P.sum(1), 1.0) and (P >= 0).all()
    assert m.predict(TX) == TY
    assert m.predict(["fix the python bug"])[0] == "coding"


def test_logreg_is_deterministic_and_regularisation_shrinks_weights():
    a, b = R.LogRegRouter(10.0).fit(TX, TY), R.LogRegRouter(10.0).fit(TX, TY)
    assert np.allclose(a.proba(TX), b.proba(TX))
    weak = R.LogRegRouter(1000.0).fit(TX, TY)
    strong = R.LogRegRouter(0.01).fit(TX, TY)
    assert np.abs(strong.W).sum() < np.abs(weak.W).sum()
    assert strong.proba(TX).max(1).mean() < weak.proba(TX).max(1).mean()      # stronger L2 -> less confident


def test_logreg_gradient_matches_finite_differences():
    """The closure inside fit() is not exposed, so re-derive the same objective and check its analytic gradient."""
    from scipy.optimize import check_grad
    f = R.CharTfidf().fit(TX)
    X, y = f.transform(TX), R.labels_to_idx(TY)
    n, d = X.shape
    Y = np.eye(K)[y]
    lam = 1.0 / (10.0 * n)

    def fun(w):
        W, b = w[:d * K].reshape(d, K), w[d * K:]
        P = R._softmax(np.asarray(X @ W) + b)
        return -np.log(P[np.arange(n), y] + R.EPS).mean() + 0.5 * lam * (W * W).sum()

    def grad(w):
        W, b = w[:d * K].reshape(d, K), w[d * K:]
        P = R._softmax(np.asarray(X @ W) + b)
        G = (P - Y) / n
        return np.concatenate([(X.T @ G + lam * W).ravel(), G.sum(0)])

    w0 = np.random.default_rng(0).normal(0, 0.1, d * K + K)
    assert check_grad(fun, grad, w0, epsilon=1e-6) < 1e-5


def test_knn_probabilities_follow_the_formula():
    m = R.KNNRouter(k=2, tau=0.1, eps=0.02).fit(["aaa bbb", "ccc ddd"], ["coding", "general"])
    P = m.proba(["aaa bbb"])[0]
    s = m.feats.transform(["aaa bbb"]) @ m.X.T
    sims = np.asarray(s.todense())[0]
    num = np.full(K, 0.02)
    num[R.CLASSES.index("coding")] += math.exp(sims[0] / 0.1)
    num[R.CLASSES.index("general")] += math.exp(sims[1] / 0.1)
    assert np.allclose(P, num / num.sum())


def test_calibrate_sets_temperature_and_does_not_change_argmax():
    m = R.LogRegRouter(100.0).fit(TX, TY)
    before = m.proba(TX).argmax(1)
    T = m.calibrate(TX, TY)
    assert m.T == T and (m.proba(TX).argmax(1) == before).all()


def test_ensemble_is_weighted_mean_of_member_probabilities():
    a, b = R.LogRegRouter().fit(TX, TY), R.KNNRouter(k=3).fit(TX, TY)
    e = R.EnsembleRouter([a, b], weights=[3, 1])
    assert np.allclose(e.w, [0.75, 0.25])
    assert np.allclose(e.proba(TX), 0.75 * a.proba(TX) + 0.25 * b.proba(TX))
    assert np.allclose(R.EnsembleRouter([a, b]).w, [0.5, 0.5])


def test_cascade_escalates_below_threshold_and_last_stage_takes_the_rest():
    texts = ["t0", "t1", "t2", "t3"]
    P1 = np.tile(np.eye(K)[0], (4, 1))
    P2 = np.tile(np.eye(K)[1], (4, 1))
    conf1 = np.array([0.9, 0.2, 0.8, 0.1])
    seen = {}

    def s2(ts):
        seen["n"] = len(ts)
        return P2[:len(ts)], np.zeros(len(ts))
    c = R.CascadeRouter([("cheap", lambda ts: (P1[:len(ts)], conf1[:len(ts)] if len(ts) == 4 else conf1[[0, 1, 2, 3][:len(ts)]]), 0.5),
                         ("big", s2, 0.0)])
    P, stage = c.route(texts)
    assert list(stage) == [0, 1, 0, 1] and seen["n"] == 2
    assert P[0].argmax() == 0 and P[1].argmax() == 1
    assert R.CascadeRouter([("only", lambda ts: (P1[:len(ts)], np.zeros(len(ts))), 0.99)]).route(texts)[1].tolist() == [0] * 4


def test_byte_transformer_handles_non_ascii_and_learns_the_toy_task():
    ur = ["مجھے ایک کہانی سنائیں", "اس کا ترجمہ کریں"]
    m = R.ByteTransformerRouter(seed=0, d=32, layers=1, heads=2, max_len=64, epochs=60, lr=3e-3, bs=8)
    m.fit(TX + ur, TY + ["general", "general"])
    P = m.proba(ur + ["a very long " * 30])
    assert P.shape == (3, K) and np.allclose(P.sum(1), 1.0)
    assert Mx.accuracy(m.proba(TX).argmax(1), R.labels_to_idx(TY)) > 0.8


def test_neural_router_adapter_wraps_engine_router():
    m = R.NeuralRouterAdapter(seed=0, hidden=16, epochs=30).fit(TX, TY)
    P = m.proba(TX)
    assert P.shape == (len(TX), K) and np.allclose(P.sum(1), 1.0, atol=1e-5)


def test_time_per_decision_reports_positive_numbers():
    r = R.time_per_decision(lambda ts: [t.upper() for t in ts], ["a", "b", "c"], reps=2)
    assert set(r) == {"latency_us_median", "latency_us_p95", "throughput_per_s"} and all(v > 0 for v in r.values())


# ---------------------------------------------------------------- end-to-end sanity on the shipped data
def test_logreg_beats_majority_on_held_out_clusters(rows):
    tr, te = D.split(rows, "train"), D.split(rows, "test")
    m = R.LogRegRouter(10.0).fit([r["text"] for r in tr], [r["label"] for r in tr])
    y = R.labels_to_idx([r["label"] for r in te])
    acc = Mx.accuracy(m.proba([r["text"] for r in te]).argmax(1), y)
    maj = float(np.mean(y == np.bincount(R.labels_to_idx([r["label"] for r in tr]), minlength=K).argmax()))
    assert acc > 0.7 > maj + 0.4 and maj < 0.25


def test_regex_router_requires_the_production_orchestrator(rows):
    orch = pytest.importorskip("orchestrator", reason="needs the repo-root orchestrator.py on sys.path")
    rr = R.RegexRouter()
    P = rr.proba(["write a python function to reverse a list"])
    assert P.shape == (1, K) and P.sum() == 1.0
    assert isinstance(rr.margin("hello"), float) and hasattr(orch, "classify_intent")

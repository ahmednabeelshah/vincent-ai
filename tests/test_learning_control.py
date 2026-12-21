"""Regression tests for vincent.learning_control: verified traces, exact no-op mechanisms, objectives, PCGrad, matching and scoring.

CPU only, no private weights, no network, a few tens of seconds.
"""
import json
import random
import tempfile
from pathlib import Path

import pytest
import torch

from experiments.native_diagnostic_v2 import scoring
from experiments.native_diagnostic_v2 import tasks as V2
from vincent.learning_control import control as C
from vincent.learning_control import diagnostics as D
from vincent.learning_control import mechanisms as M
from vincent.learning_control import run_control as R
from vincent.learning_control import traces as T
from vincent.learning_core.arch import build_testbed
from vincent.learning_core.encoding import digit_token_ids
from vincent.learning_core.run_arm import get_tokenizer

torch.set_num_threads(1)


@pytest.fixture(scope="module")
def tok():
    return get_tokenizer()


@pytest.fixture(scope="module")
def ev():
    return V2.generate_tasks(64)


@pytest.fixture(scope="module")
def train(ev):
    return T.generate(240, 3, exclude_sources=T.sources(ev))


def fresh_base(tok, seed=0):
    return build_testbed(tok, digit_token_ids(tok), seed=seed, max_seq_len=256).base


# ---------------------------------------------------------------------------------------------------- traces
def test_traces_are_executed_and_verified(train):
    assert len(train) == 240
    for t in train:
        ans = V2.run_snippet(t["source"])
        assert t["trace"].endswith(f" ans={ans}")
        assert t["options"][t["answer_index"]] == ans
        assert len(t["trace"]) <= T.MAX_TRACE_CHARS
        assert len(set(t["options"])) == 4


def test_training_programs_never_overlap_evaluation(ev, train):
    assert not (T.sources(train) & T.sources(ev))
    assert len(T.sources(train)) == len(train)


def test_trace_generation_is_deterministic(ev):
    a = T.generate(40, 9, exclude_sources=T.sources(ev))
    b = T.generate(40, 9, exclude_sources=T.sources(ev))
    assert [t["source"] for t in a] == [t["source"] for t in b]


def test_response_text_modes(train):
    t = train[0]
    assert T.response_text(t, "letter", 2) == "C"
    assert T.response_text(t, "trace", 2) == t["trace"] + "|C"
    with pytest.raises(ValueError):
        T.response_text(t, "nope", 0)


# ------------------------------------------------------------------------------------------------ mechanisms
X = torch.randint(0, 700, (3, 33))


@pytest.mark.parametrize("mechs", [(), *[(m,) for m in M.MECHANISMS], tuple(M.MECHANISMS)])
def test_mechanisms_are_exact_noops_at_init(tok, mechs):
    base = fresh_base(tok)
    base.eval()
    ref = base(X)["logits"]
    m = M.ControlLM(base, mechs)
    m.eval()
    assert torch.equal(m(X)["logits"], ref)


def test_control_loss_matches_base_loss(tok):
    base = fresh_base(tok)
    base.eval()
    y = X.clone()
    y[:, :5] = -100
    ref = base(X, labels=y)
    out = M.ControlLM(base, ()).eval()(X, labels=y)
    assert torch.equal(out["logits"], ref["logits"])
    assert abs(float(out["ce_loss"].detach()) - float(ref["ce_loss"].detach())) < 1e-6


@pytest.mark.parametrize("mech", M.MECHANISMS)
def test_new_parameters_receive_gradient_and_change_outputs(tok, mech):
    base = fresh_base(tok)
    m = M.ControlLM(base, (mech,))
    new = [p for n, p in m.named_parameters() if not n.startswith("base.")]
    assert new, mech
    y = X.clone()
    y[:, :5] = -100
    m(X, labels=y)["loss"].backward()
    assert all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in new), mech
    m.eval()
    ref = m(X)["logits"].detach().clone()
    with torch.no_grad():
        for p in new:
            p.add_(0.3)
    assert not torch.equal(m(X)["logits"], ref), "mechanism is not wired into the forward pass"


def test_frozen_peers_stay_frozen_and_buffers_unchanged(tok):
    base = fresh_base(tok)
    before = {n: b.clone() for n, b in base.named_buffers() if b.dtype == torch.int8}
    m = M.ControlLM(base, M.MECHANISMS)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    y = X.clone()
    y[:, :5] = -100
    for _ in range(3):
        opt.zero_grad()
        m(X, labels=y)["loss"].backward()
        opt.step()
    for n, b in base.named_buffers():
        if b.dtype == torch.int8:
            assert torch.equal(b, before[n]), n
    rep = M.trainable_report(m)
    assert rep["frozen_int8"] > 0


def test_omit_peer_changes_output_and_unknown_peer_is_identity(tok):
    base = fresh_base(tok)
    m = M.ControlLM(base, ()).eval()
    ref = m(X)["logits"]
    repo = base.layers[0].peer_ids[0]
    assert not torch.equal(m(X, omit_peer=repo)["logits"], ref)
    assert torch.equal(m(X, omit_peer="no/such/peer")["logits"], ref)


def test_unknown_mechanism_is_rejected(tok):
    with pytest.raises(ValueError):
        M.ControlLM(fresh_base(tok), ("tokenizer_swap",))


# ------------------------------------------------------------------------------------------------ encoding
@pytest.mark.parametrize("enc_kind", ["digit", "bpe"])
@pytest.mark.parametrize("resp", ["letter", "trace"])
def test_encoder_boundary_labels_and_letter_position(tok, train, enc_kind, resp):
    enc = C.ControlEncoder(tok, enc_kind, resp, max_len=250, answer_weight=3.0)
    ex = enc.example(train[0], 1)
    assert ex is not None
    p = ex["prompt_len"]
    assert all(v == -100 for v in ex["labels"][:p])
    assert all(v != -100 for v in ex["labels"][p:])
    pos = ex["letter_pos"]
    assert pos is not None and ex["input_ids"][pos] in enc.letter_ids and ex["input_ids"][pos + 1] in enc.stop
    assert ex["weights"][pos] == 3.0 and sum(w != 1.0 for w in ex["weights"]) == 1
    _, ans = V2.rotated(train[0], 1)
    assert enc.letter_ids.index(ex["input_ids"][pos]) == ans


def test_letters_are_distinct_single_tokens(tok):
    enc = C.ControlEncoder(tok)
    assert len(set(enc.letter_ids)) == 4


# ------------------------------------------------------------------------------------------------ objectives
def test_choice_loss_matches_manual_cross_entropy(tok, train):
    enc = C.ControlEncoder(tok, "digit", "letter")
    x, y, w, lp = enc.batch(train[:6], [0, 1, 2, 3, 0, 1])
    logits = torch.randn(x.shape[0], x.shape[1], 777)
    got = float(C.choice_loss(logits, x, lp, enc.letter_ids))
    tot = 0.0
    for r in range(x.shape[0]):
        sel = logits[r, lp[r] - 1][enc.letter_ids]
        tot += float(torch.nn.functional.cross_entropy(sel[None], torch.tensor([enc.letter_ids.index(int(x[r, lp[r]]))])))
    assert abs(got - tot / x.shape[0]) < 1e-5


def test_pcgrad_removes_conflict_and_is_identity_without_it():
    g = [torch.tensor([1.0, 0.0, 0.0]), torch.tensor([-1.0, 1.0, 0.0])]
    stats = {}
    out = C.pcgrad(g, random.Random(0), stats)
    assert stats == {"pairs": 2, "conflicts": 2}
    assert all(float(torch.dot(out, x)) >= -1e-6 for x in g)
    h = [torch.tensor([1.0, 0.0]), torch.tensor([1.0, 1.0]), torch.tensor([0.5, 2.0])]
    assert torch.allclose(C.pcgrad(h, random.Random(1)), torch.stack(h).sum(0))


def test_cosine_lr_schedule():
    assert C.cosine_lr(0, 1000, 2e-3) < C.cosine_lr(49, 1000, 2e-3) <= 2e-3
    assert C.cosine_lr(999, 1000, 2e-3) < 0.2 * 2e-3 + 1e-9
    assert C.cosine_lr(999, 1000, 2e-3) >= 0.1 * 2e-3 - 1e-9


# ----------------------------------------------------------------------------------------- matching and scoring
def test_arms_of_a_seed_share_initial_weights_and_batch_order(tok, train):
    enc = C.ControlEncoder(tok, "digit", "letter")
    a = M.ControlLM(fresh_base(tok, 5), ())
    b = M.ControlLM(fresh_base(tok, 5), ("embed_gain", "head_bias"))
    sa, sb = a.base.state_dict(), b.base.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    ta = C.ControlTrainer(a, enc, bs=8, seed=5)
    tb = C.ControlTrainer(b, enc, bs=8, seed=5, pcgrad_groups=2, choice_aux=0.5)
    draws_a = [ta.rng.randrange(1000) for _ in range(50)]
    draws_b = [tb.rng.randrange(1000) for _ in range(50)]
    assert draws_a == draws_b


def test_training_is_deterministic(tok, train):
    enc = C.ControlEncoder(tok, "digit", "letter")
    outs = []
    for _ in range(2):
        m = M.ControlLM(fresh_base(tok, 2), ("head_bias",))
        tr = C.ControlTrainer(m, enc, bs=8, seed=2)
        tr.run(3, train, log_every=3)
        outs.append(torch.cat([p.detach().reshape(-1) for p in m.parameters() if p.requires_grad]))
    assert torch.equal(outs[0], outs[1])


def test_forced_choice_is_the_v2_scorer_and_deterministic(tok, ev):
    enc = C.ControlEncoder(tok, "digit", "letter")
    m = M.ControlLM(fresh_base(tok), ())
    r1 = C.forced_choice(m, enc, ev[:16])
    r2 = C.forced_choice(m, enc, ev[:16])
    assert r1 == r2
    assert r1["chance"] == scoring.CHANCE and r1["rotations"] == 4
    assert set(r1["letter_pick_counts"]) == set("ABCD")
    assert sum(r1["letter_pick_counts"].values()) == 16 * 4


def test_parse_letter():
    assert C.parse_letter("C", "letter") == 2
    assert C.parse_letter(" x=3 ans=7|B", "trace") == 1
    assert C.parse_letter("x=3 ans=7", "trace") is None
    assert C.parse_letter("E", "letter") is None


def test_generation_accuracy_report_shape(tok, ev):
    enc = C.ControlEncoder(tok, "digit", "letter")
    m = M.ControlLM(fresh_base(tok), ())
    rep = C.generation_accuracy(m, enc, ev[:8], 3)
    assert 0.0 <= rep["task_accuracy"] <= 1.0 and 0.0 <= rep["valid_format_rate"] <= 1.0
    assert rep["evidence_above_chance"] is False or rep["ci95"][0] > scoring.LOWER_BOUND_REQUIRED


def test_diagnostics_report_shapes(tok, train):
    enc = C.ControlEncoder(tok, "digit", "letter")
    m = M.ControlLM(fresh_base(tok), ())
    g = D.gradient_report(m, enc, train, per_family=2)
    assert "lm_head" in g["grad_norm_by_group"] and -1.0 <= g["mean_family_cosine"] <= 1.0
    pa = D.peer_ablation(m, enc, train, n=6)
    assert len(pa["omit_delta"]) == 9
    assert "mean_cos_embed_head" in D.head_stats(m)


def test_run_control_smoke_writes_result(tmp_path):
    out = tmp_path / "r.json"
    R.main(["--arm", "balance", "--steps", "4", "--bs", "4", "--resp", "letter", "--n-train", "80", "--out", str(out)])
    d = json.loads(out.read_text())
    assert d["arm"] == "balance" and d["mechanisms"] == ["embed_gain", "layer_gain"]
    assert d["final"]["v2_forced_choice"]["tasks"] == 64 and "grad" in d["init"]


# --------------------------------------------------------------------------------------------------- aggregation
def _fake(arm, seed, accs, ce):
    return {"arm": arm, "seed": seed, "enc": "digit", "resp": "trace", "steps": 10, "bs": 4,
            "final": {"v2_generation": {"task_accuracy": sum(accs) / len(accs), "per_task": accs, "valid_format_rate": 1.0},
                      "wide_teacher_forced": {"response_ce": ce}, "v2_forced_choice": None}}


def test_aggregate_decisions():
    from vincent.learning_control import aggregate as A
    n = 64
    base = [0.25] * n
    good = [0.5] * n
    res = [_fake("control", s, base, 1.0) for s in (0, 1, 2)] + [_fake("good", s, good, 0.9) for s in (0, 1, 2)]
    res += [_fake("flat", s, base, 1.0) for s in (0, 1, 2)]
    res += [_fake("onlyone", 0, good, 1.0), _fake("onlyone", 1, base, 1.0), _fake("onlyone", 2, base, 1.0)]
    res += [_fake("badce", s, good, 1.3) for s in (0, 1, 2)]
    out = A.summarize(res)["cells"][0]["arms"]
    assert out["good"]["decision"] == "ACCEPTED" and out["good"]["gain_mean"] == 0.25
    assert out["flat"]["decision"] == "INCONCLUSIVE"
    assert out["onlyone"]["decision"] != "ACCEPTED"
    assert out["badce"]["decision"] == "REJECTED"
    assert "control" in A.render(A.summarize(res))

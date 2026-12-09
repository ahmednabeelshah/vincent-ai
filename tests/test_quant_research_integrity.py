"""Research-integrity engine: adversarial tests for artifact verification (rupaiyya-mcp compatible), statistics,
walk-forward auditing and claim verdicts on Rupaiyya's real evidence.

Reference values are derived by enumeration, brute force or closed forms written out in the comments; nothing is
copied from memory.
"""
from __future__ import annotations

import base64
import itertools
import json
import math
import random
import shutil
import time
from fractions import Fraction
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from vincent.quant.research_integrity import artifacts as A
from vincent.quant.research_integrity import claims as C
from vincent.quant.research_integrity import stats as S
from vincent.quant.research_integrity import walkforward as W

MCP = Path(A.MCP_REPO)
HAS_MCP = (MCP / "scripts" / "sign_published.py").exists()
HAS_NODE = shutil.which("node") is not None and HAS_MCP
NOW = 1_796_795_000.0
SUBJECT = "auth0|owner"
POLICY = "c" * 64
ARGS = {"notebook_sha": "a" * 64, "research_id": "b" * 32, "timeout_seconds": 900}


# ============================================================================================ artifacts
@pytest.fixture(scope="module")
def key():
    return Ed25519PrivateKey.generate()


@pytest.fixture(scope="module")
def ref_signer():
    if not HAS_MCP:
        pytest.skip("rupaiyya-mcp clone not available")
    return A.load_sign_published()


def _payload(**kw):
    p = A.approval_payload(SUBJECT, "secondary", "publish_run", dict(ARGS), POLICY, "nonce_0123456789abcd", int(NOW) + 120)
    p.update(kw)
    return p


def _verify(tok, pub, **kw):
    base = dict(subject=SUBJECT, account="secondary", operation="publish_run", args=ARGS, policy=POLICY, now=NOW,
                public_key=pub, require_owner_key=False)
    base.update(kw)
    return A.verify_approval(tok, **base)


def _nb(cells, **top):
    return {"nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": cells, **top}


def test_owner_key_is_the_pinned_ed25519_key():
    k = A.load_public_key(A.OWNER_PUBLIC_KEY_DER_B64)
    der = base64.b64decode(A.OWNER_PUBLIC_KEY_DER_B64)
    assert der[:12] == A.ED25519_SPKI_PREFIX and len(der) == 44
    assert A.spki_b64(k) == A.OWNER_PUBLIC_KEY_DER_B64 and A.is_owner_key(A.public_pem(k))
    if HAS_MCP:
        assert f'expected_public="{A.OWNER_PUBLIC_KEY_DER_B64}"' in A.mcp_git_show("scripts/sign_published.py")


VALUES = [
    {"b": 1, "a": [3, 2, {"z": None, "y": True}], "é": "ünïcødé 😀", "": False},
    {"subject": "auth0|ü", "args": {"timeout_seconds": 900, "notebook_sha": "a" * 64}, "nonce": "x" * 16},
    ["\n\t\"\\", "  ", "\x7f", "\x01", 0, -5, 2 ** 53 - 1],
    {"\U0001F600": 1, "￿": 2, "a": 3},
]


@pytest.mark.parametrize("v", VALUES)
def test_canonical_digest_b64_byte_identical_to_sign_published(ref_signer, v):
    assert A.canonical(v) == ref_signer.canonical(v)
    assert A.digest(v) == ref_signer.digest(v)
    assert A.b64url(A.canonical(v)) == ref_signer.b64(ref_signer.canonical(v))
    assert A.b64url_decode(A.b64url(A.canonical(v))) == A.canonical(v)


def test_reordered_keys_have_one_canonical_form():
    a = {"x": 1, "y": {"b": 2, "a": [1, {"d": 4, "c": 3}]}}
    b = json.loads('{"y":{"a":[1,{"c":3,"d":4}],"b":2},"x":1}')
    assert A.canonical(a) == A.canonical(b) and A.digest(a) == A.digest(b) and A.canonical_js(a) == A.canonical_js(b)


def test_canonical_divergence_between_python_and_js_is_reported():
    assert A.canonical_divergence(_payload()) is None             # protocol payloads: identical bytes
    assert A.canonical_divergence({"x": 1.0}) is not None          # "1.0" vs "1"
    assert A.canonical_divergence({"\U0001F600": 1, "￿": 2}) is not None   # code point vs UTF-16 key order
    assert A.canonical_js({"x": 1.0, "y": 1e-7, "z": 1e21, "w": 1e-5}) == '{"w":0.00001,"x":1,"y":1e-7,"z":1e+21}'


NOTEBOOKS = [
    _nb([{"cell_type": "markdown", "source": ["# T\r\n", "x\n"], "metadata": {}},
         {"cell_type": "code", "source": ["print(1)\r\n", "\n\n"], "outputs": [], "execution_count": None, "metadata": {}}]),
    _nb([{"cell_type": "code", "source": "x = 'ünï😀'\n", "outputs": [], "execution_count": None}]),
]


@pytest.mark.parametrize("nb", NOTEBOOKS)
def test_cells_from_notebook_identical_to_reference(ref_signer, tmp_path, nb):
    p = tmp_path / "n.ipynb"
    p.write_text(json.dumps(nb), encoding="utf-8")
    assert A.cells_from_notebook(nb) == ref_signer.cells_from_notebook(p)
    assert A.notebook_sha(p) == ref_signer.digest(ref_signer.cells_from_notebook(p))


BAD_NOTEBOOKS = [
    ("outputs", _nb([{"cell_type": "code", "source": "1", "outputs": [{"output_type": "stream"}], "execution_count": None}])),
    ("execution_count", _nb([{"cell_type": "code", "source": "1", "outputs": [], "execution_count": 3}])),
    ("raw cell", _nb([{"cell_type": "raw", "source": "1"}, {"cell_type": "code", "source": "1"}])),
    ("NUL", _nb([{"cell_type": "code", "source": "a\x00b"}])),
    ("empty code", _nb([{"cell_type": "markdown", "source": "x"}, {"cell_type": "code", "source": "  \n"}])),
    ("too many", _nb([{"cell_type": "code", "source": "1"}] * 257)),
    ("nbformat 3", {"nbformat": 3, "cells": [{"cell_type": "code", "source": "1"}]}),
    ("source type", _nb([{"cell_type": "code", "source": ["a", 1]}])),
]


@pytest.mark.parametrize("label,nb", BAD_NOTEBOOKS, ids=[b[0] for b in BAD_NOTEBOOKS])
def test_bad_notebooks_rejected_like_reference(ref_signer, tmp_path, label, nb):
    p = tmp_path / "n.ipynb"
    p.write_text(json.dumps(nb), encoding="utf-8")
    with pytest.raises(A.NotebookRejected):
        A.cells_from_notebook(nb)
    with pytest.raises(ValueError):
        ref_signer.cells_from_notebook(p)
    v = A.verify_published_notebook(nb, "x.y", research_id="b" * 32, timeout_seconds=900, subject=SUBJECT,
                                    account="secondary", policy=POLICY, now=NOW)
    assert not v.ok and v.reasons[0].startswith("notebook_rejected")


@pytest.mark.skipif(not HAS_MCP, reason="rupaiyya-mcp clone not available")
def test_real_mcp_notebooks_match_owner_pinned_auto_plans():
    pub = A.mcp_git_show("lib/publishing.js")
    plans = A.auto_plans(pub)
    assert len(plans) == 3
    for nb, line in (("research/frozen_spot_forward_mcp.ipynb", 22), ("research/secondary_checkpoint_pilot.ipynb", 24)):
        v = A.verify_against_auto_plans(A.mcp_git_show(nb), pub)
        assert v.ok and [m["line"] for m in v.details["matches"]] == [line]
    edited = json.loads(A.mcp_git_show("research/secondary_checkpoint_pilot.ipynb"))
    edited["cells"][-1]["source"] = "".join(edited["cells"][-1]["source"]) + "\nprint('tampered')"
    v = A.verify_against_auto_plans(edited, pub)
    assert not v.ok and v.reasons[0].startswith("not_pinned")


def test_sign_verify_roundtrip_and_openssl_rawin_bytes(key):
    pl = _payload()
    tok = A.sign_approval(pl, key)
    v = _verify(tok, key.public_key())
    assert v.ok and v.trusted and v.payload == pl and v.details["signature"] == "valid"
    sig = A.openssl_sign(A.canonical(pl), key)
    if sig is None:
        pytest.skip("openssl without Ed25519 -rawin")
    assert sig == key.sign(A.canonical(pl))          # Ed25519 is deterministic: openssl pkeyutl -rawin == raw Ed25519
    assert tok == A.b64url(A.canonical(pl)) + "." + A.b64url(sig)


def test_test_key_token_is_not_trusted_under_owner_key(key):
    tok = A.sign_approval(_payload(), key)
    v = A.verify_approval(tok, subject=SUBJECT, account="secondary", operation="publish_run", args=ARGS, policy=POLICY, now=NOW)
    assert not v.ok and not v.trusted and any(r.startswith("bad_signature") for r in v.reasons)
    v = _verify(tok, key.public_key(), require_owner_key=True)
    assert not v.ok and any(r.startswith("wrong_key") for r in v.reasons)


def test_wrong_key_rejected(key):
    other = Ed25519PrivateKey.generate()
    v = _verify(A.sign_approval(_payload(), other), key.public_key())
    assert not v.ok and v.reasons == [v.reasons[0]] and v.reasons[0].startswith("bad_signature")


@pytest.mark.parametrize("part,idx", [(1, 0), (1, 31), (1, 63), (0, 0), (0, 40)])
def test_tampered_byte_rejected(key, part, idx):
    tok = A.sign_approval(_payload(), key)
    parts = tok.split(".")
    raw = bytearray(A.b64url_decode(parts[part]))
    raw[idx] ^= 0x01
    parts[part] = A.b64url(bytes(raw))
    v = _verify(".".join(parts), key.public_key())
    assert not v.ok and v.reasons[0].startswith("bad_signature") and v.payload is None


def test_expiry_window(key):
    pub = key.public_key()
    assert _verify(A.sign_approval(_payload(exp=int(NOW) + 300), key), pub).ok
    v = _verify(A.sign_approval(_payload(exp=int(NOW)), key), pub)
    assert not v.ok and v.reasons == [f"expired: exp {int(NOW)} <= now {int(NOW)}"]
    v = _verify(A.sign_approval(_payload(exp=int(NOW) + 301), key), pub)
    assert not v.ok and v.reasons[0].startswith("exp_too_far")
    v = _verify(A.sign_approval(_payload(exp=int(NOW) + 120), key), pub, now=NOW + 3600)
    assert not v.ok and v.reasons[0].startswith("expired")
    for bad in (True, "1796795100", -1, 2 ** 60, 1.5):
        assert "bad_exp: not a positive safe integer" in _verify(A.sign_approval(_payload(exp=bad), key), pub).reasons


def test_reordered_payload_bytes_still_verify(key):
    pl = _payload()
    rev = json.dumps(dict(reversed(list(pl.items()))), ensure_ascii=False).encode("utf-8")   # Node JSON.stringify style
    assert rev != A.canonical(pl)
    v = _verify(A.sign_approval(pl, key, payload_bytes=rev), key.public_key())
    assert v.ok, v.reasons
    v = _verify(A.sign_approval(pl, key, payload_bytes=rev), key.public_key(), args=dict(reversed(list(ARGS.items()))))
    assert v.ok


def test_unicode_subject_exact_match_only(key):
    nfc, nfd = "auth0|Jörg😀", "auth0|Jörg😀"
    tok = A.sign_approval(_payload(subject=nfc), key)
    assert _verify(tok, key.public_key(), subject=nfc).ok
    assert _verify(tok, key.public_key(), subject=nfd).reasons == ["field_mismatch: subject"]


@pytest.mark.parametrize("field,value,reason", [
    ("account", "primary", "field_mismatch: account"),
    ("operation", "publish_resume", "field_mismatch: operation"),
    ("args", dict(ARGS, timeout_seconds=901), "field_mismatch: args"),
    ("policy", "d" * 64, "field_mismatch: policy"),
    ("extra", 1, "unexpected_field: extra"),
    ("nonce", "short", "bad_nonce: must match [a-zA-Z0-9_-]{16,64}"),
    ("nonce", 1234567890123456789, "bad_nonce: must match [a-zA-Z0-9_-]{16,64}"),
])
def test_every_bound_field_is_checked(key, field, value, reason):
    v = _verify(A.sign_approval(_payload(**{field: value}), key), key.public_key())
    assert not v.ok and reason in v.reasons


def test_missing_field(key):
    pl = _payload()
    del pl["policy"]
    v = _verify(A.sign_approval(pl, key), key.public_key())
    assert not v.ok and "missing_field: policy" in v.reasons


@pytest.mark.parametrize("tok,prefix", [
    (None, "unsigned"), ("", "unsigned"), ("abc", "malformed_token"), ("a.b.c", "malformed_token"),
    ("YQ==.YQ==", "malformed_token"), ("a" * 9000, "malformed_token"), ("YWJjZ.YWJj", "malformed_token"),
    ("YWJj.YWJj", "bad_signature: Ed25519 signature must be 64 bytes"),
    ("YWJj." + A.b64url(bytes(64)), "bad_signature: Ed25519 verification failed"),
])
def test_unsigned_and_malformed_tokens(key, tok, prefix):
    v = _verify(tok, key.public_key())
    assert not v.ok and v.payload is None and v.reasons[0].startswith(prefix), v.reasons


def test_noncanonical_base64_spelling_rejected(key):
    tok = A.sign_approval(_payload(), key)
    p0, p1 = tok.split(".")
    # 64-byte signature -> 86 chars; the last char carries 2 unused bits. Flip one unused bit.
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
    last = alphabet[alphabet.index(p1[-1]) ^ 1]
    assert base64.urlsafe_b64decode(p1[:-1] + last + "==") == base64.urlsafe_b64decode(p1 + "==")
    v = _verify(p0 + "." + p1[:-1] + last, key.public_key())
    assert not v.ok and "non-canonical" in v.reasons[0]


def test_published_notebook_binding(key, tmp_path):
    nb = NOTEBOOKS[0]
    sha = A.notebook_sha(nb)
    args = {"notebook_sha": sha, "research_id": "b" * 32, "timeout_seconds": 900}
    tok = A.sign_approval(_payload(args=args), key)
    kw = dict(research_id="b" * 32, timeout_seconds=900, subject=SUBJECT, account="secondary", policy=POLICY,
              public_key=key.public_key(), now=NOW, require_owner_key=False)
    assert A.verify_published_notebook(nb, tok, **kw).ok
    edited = json.loads(json.dumps(nb))
    edited["cells"][1]["source"] = ["print(2)"]
    v = A.verify_published_notebook(edited, tok, **kw)
    assert not v.ok and "field_mismatch: args" in v.reasons
    v = A.verify_published_notebook(nb, tok, **dict(kw, timeout_seconds=900.0))
    assert not v.ok and any(r.startswith("bad_plan: timeout") for r in v.reasons)


def test_artifact_digest_verification(tmp_path):
    obj = {"b": [1, 2], "a": "ü"}
    raw = json.dumps(obj, indent=2, ensure_ascii=False).encode()
    p = tmp_path / "artifact.json"
    p.write_bytes(raw)
    import hashlib
    bsha = hashlib.sha256(raw).hexdigest()
    v = A.verify_artifact_digest(p, bsha, claimed_size=len(raw))
    assert v.ok and v.details["matched"] == ["bytes"]
    v = A.verify_artifact_digest(json.dumps(dict(reversed(list(obj.items())))).encode(), A.digest(obj), mode="canonical")
    assert v.ok and v.details["matched"] == ["canonical"]          # key order / whitespace / escaping irrelevant
    assert not A.verify_artifact_digest(raw, bsha, mode="canonical").ok
    assert not A.verify_artifact_digest(raw + b" ", bsha, mode="bytes").ok
    assert "size_mismatch" in A.verify_artifact_digest(p, bsha, claimed_size=1).reasons[0]
    assert A.verify_artifact_digest(None, bsha).reasons == ["unverifiable: artifact bytes not available"]
    assert A.verify_artifact_digest(raw, "ABC").reasons[0].startswith("bad_claim")
    assert not A.verify_artifact_digest(obj, bsha, mode="bytes").ok


@pytest.mark.skipif(not HAS_NODE, reason="node or rupaiyya-mcp clone not available")
def test_node_authorize_approval_agrees_with_python(key):
    pub_pem = A.public_pem(key.public_key())
    now_ms = (time.time()) * 1000
    pl = _payload(exp=int(now_ms / 1000) + 120)
    good = A.sign_approval(pl, key)
    rev = A.sign_approval(pl, key, payload_bytes=json.dumps(dict(reversed(list(pl.items())))).encode())
    bad = good[:-2] + ("A" if good[-2] != "A" else "B") + good[-1]
    cells = A.cells_from_notebook(NOTEBOOKS[0])
    canon = {"z": [1, 2.5, "ü😀", None, True], "\U0001F600": 1, "￿": 2, "a": {"y": -3, "x": 1e-7}}
    for tok, want in ((good, True), (rev, True), (bad, False)):
        q = {"token": tok, "subject": SUBJECT, "account": "secondary", "operation": "publish_run", "args": ARGS,
             "pem": pub_pem, "policy": POLICY, "now_ms": now_ms, "cells": cells, "research_id": "b" * 32,
             "timeout_seconds": 900, "canon": canon}
        r = A.node_cross_check(q)
        py = _verify(tok, key.public_key(), now=now_ms / 1000).ok
        assert r["approved"] is want and py is want
        assert r["cells_sha"] == A.digest(cells)          # notebookPlan(...).args.notebook_sha == sign_published digest
        assert r["canonical"] == A.canonical_js(canon)
    q.update(token=good, account="primary")
    assert A.node_cross_check(q)["approved"] is False and not _verify(good, key.public_key(), account="primary").ok


# ============================================================================================ multiple testing
# Hand derivation for p = (0.01, 0.04, 0.03, 0.005), m = 4:
#   Bonferroni 4p                         = (0.04, 0.16, 0.12, 0.02)
#   Holm: sorted .005*4=.02, .01*3=.03, .03*2=.06, .04*1=.04 -> running max (.02,.03,.06,.06) -> (0.03, 0.06, 0.06, 0.02)
#   BH:   sorted .005*4/1=.02, .01*4/2=.02, .03*4/3=.04, .04*4/4=.04 -> running min from top -> (0.02, 0.04, 0.04, 0.02)
#   BY:   BH * c(4), c(4) = 1 + 1/2 + 1/3 + 1/4 = 25/12 -> (1/24, 1/12, 1/12, 1/24)
HAND = ["0.01", "0.04", "0.03", "0.005"]


@pytest.mark.parametrize("method,want", [
    ("bonferroni", ["0.04", "0.16", "0.12", "0.02"]), ("holm", ["0.03", "0.06", "0.06", "0.02"]),
    ("bh", ["0.02", "0.04", "0.04", "0.02"]), ("by", ["1/24", "1/12", "1/12", "1/24"]),
])
def test_adjustments_hand_derived(method, want):
    assert S.adjust(HAND, method) == [Fraction(w) for w in want]
    r = S.multiple_testing(HAND, "0.05", method)
    assert r["dual_verified"] and r["adjusted"] == [str(Fraction(w)) for w in want]


def _rand_ps(rng, m):
    pool = [Fraction(0), Fraction(1), Fraction(1, 2)] + [Fraction(rng.randint(0, 1000), 1000) for _ in range(5)]
    return [rng.choice(pool) if rng.random() < 0.4 else Fraction(rng.randint(0, 10000), 10000) for _ in range(m)]


def test_holm_shortcut_equals_literal_closed_testing_enumeration():
    rng = random.Random(1)
    for _ in range(60):
        ps = _rand_ps(rng, rng.randint(1, 8))
        assert S.adjust(ps, "holm") == S.adjust_independent(ps, "holm") == S.holm_closed_testing_enumerated(ps)


def test_adjustments_dual_and_properties_random_with_ties():
    rng = random.Random(7)
    for _ in range(150):
        ps = _rand_ps(rng, rng.randint(1, 25))
        adj = {m: S.adjust(ps, m) for m in S.METHODS}
        for m in S.METHODS:
            assert adj[m] == S.adjust_independent(ps, m)
            for alpha in ("0.01", "0.05", "0.2", "1/3"):
                S.multiple_testing(ps, alpha, m)                          # raises on any disagreement
            assert all(p <= a <= 1 for p, a in zip(ps, adj[m]))
            # monotone: a smaller raw p never gets a larger adjusted p; ties get equal adjusted p
            for i, j in itertools.combinations(range(len(ps)), 2):
                if ps[i] < ps[j]:
                    assert adj[m][i] <= adj[m][j]
                elif ps[i] == ps[j]:
                    assert adj[m][i] == adj[m][j]
        for i in range(len(ps)):
            assert adj["bh"][i] <= adj["holm"][i] <= adj["bonferroni"][i] and adj["bh"][i] <= adj["by"][i]


def test_pvalue_edge_cases():
    for m in S.METHODS:
        assert S.adjust([], m) == []
        assert S.adjust([0], m) == [0] and S.adjust([1], m) == [1]
        assert S.adjust([1, 1, 1], m) == [1, 1, 1]
        assert S.adjust([0, 0, 1], m)[:2] == [0, 0]
        assert S.multiple_testing([0, 1], "0.05", m)["rejected"] == [0]
        with pytest.raises(ValueError):
            S.adjust([Fraction(-1, 10)], m)
        with pytest.raises(ValueError):
            S.adjust([1.5], m)
        with pytest.raises(ValueError):
            S.adjust([float("nan")], m)
    assert S.adjust(["0.02", "0.02", "0.02"], "bh") == [Fraction("0.02")] * 3
    assert S.adjust(["0.02", "0.02", "0.02"], "holm") == [Fraction("0.06")] * 3


def test_task_library_cross_checks_and_bonferroni_threshold():
    assert S.multiple_testing(["0.001", "0.02", "0.3"], "0.05", "holm")["task_library_check"] == "ResearchHolm"
    assert S.multiple_testing(["0.001", "0.02"], "0.05", "bonferroni")["task_library_check"] == "ResearchMultipleTesting"
    bt = S.bonferroni_threshold("0.05", 402523)
    assert Fraction(bt["threshold"]) == Fraction(1, 20 * 402523) and Fraction(bt["expected_false_positives"]) == Fraction(402523, 20)
    assert abs(S._phi_erfc(-bt["critical_z_one_sided"]) - 1 / (20 * 402523)) < 1e-15


def test_binomial_tail_by_enumeration():
    n, p = 10, Fraction(1, 3)
    for k in range(n + 1):
        brute = sum((p ** sum(o) * (1 - p) ** (n - sum(o)) for o in itertools.product((0, 1), repeat=n) if sum(o) >= k),
                    Fraction(0))
        assert S.binomial_upper_tail(k, n, p) == brute


# ============================================================================================ effective sample size
def test_neff_never_exceeds_n_and_agrees_with_fft():
    rng = random.Random(3)
    for _ in range(30):
        n = rng.randint(5, 300)
        x = [rng.gauss(0, 1) for _ in range(n)]
        if rng.random() < 0.3:
            x = [(-1) ** i + 0.01 * v for i, v in enumerate(x)]           # strongly negative autocorrelation
        for meth in ("geyer", "bartlett"):
            r = S.neff_autocorr(x, meth)
            assert 0 < r["n_eff"] <= n and r["tau"] >= 1 and r["dual_verified"]
    alt = [(-1) ** i for i in range(100)]
    assert S.neff_autocorr(alt, "bartlett")["tau_raw"] < 1 and S.neff_autocorr(alt, "bartlett")["n_eff"] == 100


def test_neff_repeated_blocks_and_ar1():
    rng = random.Random(5)
    base = [rng.gauss(0, 1) for _ in range(200)]
    rep = [v for v in base for _ in range(5)]                                 # each value repeated 5 times
    r = S.neff_autocorr(rep, "geyer")
    assert r["n_eff"] < len(rep) / 3                                          # ~200 independent values, not 1000
    phi, x, v = 0.5, [], 0.0
    for _ in range(40000):
        v = phi * v + rng.gauss(0, 1)
        x.append(v)
    tau = S.neff_autocorr(x, "geyer")["tau"]
    assert abs(tau - (1 + phi) / (1 - phi)) < 0.3                            # AR(1): tau = (1+phi)/(1-phi) = 3
    with pytest.raises(ValueError):
        S.neff_autocorr([1.0] * 10)


def test_cluster_neff_venue_replicas():
    decisions = [random.Random(i).gauss(0, 1) for i in range(40)]
    clusters = [d for d in range(40) for _ in range(5)]
    values = [decisions[d] for d in clusters]                                  # 5 identical venue replicas each
    r = S.neff_clusters(clusters, values)
    assert r["icc"] == 1 and r["design_effect"] == 5 and r["n_eff_design"] == 40 == r["n_eff_conservative"]
    rng = random.Random(9)
    sizes = [rng.randint(1, 9) for _ in range(30)]
    cl = [i for i, s in enumerate(sizes) for _ in range(s)]
    vals = [rng.gauss(0, 1) + (i % 3) for i in cl]
    r = S.neff_clusters(cl, vals)
    assert r["n_eff_design"] <= r["n"] and r["design_effect"] >= 1
    r = S.neff_clusters(cl, [float(i) for i in cl])                            # within-cluster variance 0 -> ICC 1
    assert r["icc"] == 1 and r["n_eff_design"] <= r["clusters"]               # unequal sizes: N^2 / sum m^2 <= k
    a = S.icc_anova(cl, cl)
    assert a["msw"] == 0 and a["icc"] == 1                                    # exact rational ANOVA
    assert S.design_effect(5, 1) == 5 and S.design_effect(5, 0) == 1 and S.design_effect(5, "-0.3") == 1
    assert S.neff_clusters(["a", "a", "b"])["n_eff_conservative"] == 2


# ============================================================================================ HAC / bootstrap
def _nw_brute(x, L):
    n = len(x)
    m = sum(x, Fraction(0)) / n
    e = [v - m for v in x]
    return sum((e[t] * e[s] * max(Fraction(0), 1 - Fraction(abs(t - s), L + 1)) for t in range(n) for s in range(n)),
               Fraction(0)) / n / n


@pytest.mark.parametrize("x,L", [([1, -1] * 10, 1), ([1, 2, 3, 4, 5, 6, 7, 8], 3), (["0.5", "-0.25", "2", "1", "-3"], 0)])
def test_newey_west_matches_brute_double_sum(x, L):
    xs = [Fraction(v) for v in x]
    r = S.newey_west_se(xs, L)
    assert abs(r["se_hac"] - math.sqrt(_nw_brute(xs, L))) < 1e-12
    if L == 0:
        assert abs(r["se_hac"] - r["se_iid_pop"]) < 1e-15


def test_block_bootstrap_deterministic_and_exact_moments():
    rng = random.Random(11)
    x = [rng.gauss(0.1, 1) for _ in range(97)]
    a = S.block_bootstrap_ci(x, block=5, B=1500, seed=42)
    b = S.block_bootstrap_ci(x, block=5, B=1500, seed=42)
    c = S.block_bootstrap_ci(x, block=5, B=1500, seed=43)
    assert a == b and a["ci"] != c["ci"] and a["ci"][0] < a["mean"] < a["ci"][1]
    xs = [Fraction(v).limit_denominator(10 ** 6) for v in x]
    em, ev = S.block_bootstrap_exact_moments(xs, 1, circular=True)
    m = sum(xs, Fraction(0)) / len(xs)
    assert em == m and ev == sum(((v - m) ** 2 for v in xs), Fraction(0)) / len(xs) / len(xs)   # iid bootstrap: s^2/n
    assert S.block_bootstrap_exact_moments(xs, 7, circular=True)[0] == m                        # CBB is mean-unbiased
    assert S.block_bootstrap_ci(x, block=4, B=800, seed=1, circular=False)["dual_verified"]


def test_moving_block_exact_moments_by_enumeration():
    x = [Fraction(v) for v in (3, -1, 4, 1, -5, 9, 2)]                       # n = 7, b = 3 -> 2 full blocks + 1 partial
    n, b = len(x), 3
    starts = range(n - b + 1)
    vals = []
    for s1, s2, s3 in itertools.product(starts, repeat=3):
        res = [x[s1 + j] for j in range(b)] + [x[s2 + j] for j in range(b)] + [x[s3]]
        vals.append(sum(res, Fraction(0)) / n)
    mean = sum(vals, Fraction(0)) / len(vals)
    var = sum(((v - mean) ** 2 for v in vals), Fraction(0)) / len(vals)
    assert S.block_bootstrap_exact_moments(x, b, circular=False) == (mean, var)


# ============================================================================================ Sharpe
def test_expected_max_normal_closed_forms():
    # E[max(X1,X2)] = E|X1-X2|/2 = sqrt(2)*sqrt(2/pi)/2 = 1/sqrt(pi); for N=3 the classic result is 3/(2 sqrt(pi)).
    assert abs(S.expected_max_normal_exact(2) - 1 / math.sqrt(math.pi)) < 1e-9
    assert abs(S.expected_max_normal_exact(3) - 3 / (2 * math.sqrt(math.pi))) < 1e-9
    assert abs(S.expected_max_normal_exact(1)) < 1e-12 and S.expected_max_normal_approx(1) == 0
    for n in (10, 100, 10 ** 4, 402523):
        assert abs(S.expected_max_normal_approx(n) / S.expected_max_normal_exact(n) - 1) < 0.03


def test_psr_dsr_mintrl_consistency():
    assert S.psr(0.1, 50, sr_benchmark=0.1)["psr"] == 0.5
    assert S.psr(0.1, 200)["psr"] > S.psr(0.1, 50)["psr"] > 0.5
    # normal returns: PSR(0) = Phi(SR sqrt(n-1) / sqrt(1 + SR^2/2))
    z = 0.2 * math.sqrt(99) / math.sqrt(1 + 0.02)
    assert abs(S.psr(0.2, 100)["psr"] - 0.5 * math.erfc(-z / math.sqrt(2))) < 1e-12
    d1 = S.deflated_sharpe(0.2, 100, 1)
    assert d1["sr0"] == 0 and d1["dsr"] == S.psr(0.2, 100)["psr"]
    dsrs = [S.deflated_sharpe(0.2, 100, t)["dsr"] for t in (1, 10, 100, 1000)]
    assert dsrs == sorted(dsrs, reverse=True)
    assert S.deflated_sharpe(0.05, 100, 1000)["excess_sr"] < 0
    t = S.min_track_record_length(0.15, -0.5, 6.0, 0.0, 0.05)
    n = t["min_trl"]
    assert n > 2
    zz = 0.15 * math.sqrt(n - 1) / math.sqrt(1 + 0.5 * 0.15 + 5 / 4 * 0.15 ** 2)
    assert abs(0.5 * math.erfc(-zz / math.sqrt(2)) - 0.95) < 1e-9
    assert S.min_track_record_length(-0.1)["min_trl"] == math.inf


def test_moments_textbook():
    m = S.moments([-1, 1] * 10)
    assert m["skew"] == 0 and m["kurtosis"] == 1 and m["mean"] == 0          # two-point symmetric: g3 = 0, g4 = 1
    assert S.one_sided_p_from_t(0)["p_one_sided"] == 0.5


# ============================================================================================ walk-forward
DAY = 86400


def _wf(k=6, gap=2 * DAY, test_len=30 * DAY, step=30 * DAY, metrics=None):
    folds = []
    for i in range(k):
        tr_end = 100 * DAY + i * step
        te0 = tr_end + gap
        folds.append(W.Fold(f"f{i}", (0, tr_end), (te0, te0 + test_len),
                            is_metric=None if metrics is None else metrics[i][0],
                            oos_metric=None if metrics is None else metrics[i][1]))
    return folds


def test_clean_walkforward_passes():
    r = W.audit_walkforward(_wf(gap=2 * DAY, test_len=28 * DAY), label_horizon=DAY, embargo=DAY)
    assert r["verdict"] == "PASS" and r["findings"] == []


def test_leakage_overlap_and_purge_and_embargo():
    r = W.audit_walkforward(_wf(gap=-DAY, test_len=20 * DAY), label_horizon=0)
    assert r["verdict"] == "FAIL" and {f["check"] for f in r["findings"]} >= {"leakage_overlap"}
    r = W.audit_walkforward(_wf(gap=3600, test_len=20 * DAY), label_horizon=DAY, embargo=DAY)
    assert "missing_purge" in {f["check"] for f in r["findings"]} and r["verdict"] == "FAIL"
    r = W.audit_walkforward(_wf(gap=int(1.5 * DAY), test_len=20 * DAY), label_horizon=DAY, embargo=DAY)
    assert {f["check"] for f in r["findings"]} == {"missing_embargo"} and r["verdict"] == "WARN"
    r = W.audit_walkforward(_wf(gap=0, test_len=20 * DAY), label_horizon=0)      # touching half-open windows: no leak
    assert r["verdict"] == "PASS"


def test_validation_split_leakage_and_iso_timestamps():
    f = W.Fold("v", ("2026-01-01T00:00:00Z", "2026-03-01T00:00:00Z"), ("2026-04-01T00:00:00Z", "2026-05-01T00:00:00Z"),
               validation=("2026-02-15T00:00:00Z", "2026-03-20T00:00:00Z"))
    r = W.audit_walkforward([f], min_folds=1)
    assert [x["splits"] for x in r["findings"] if x["check"] == "leakage_overlap"] == [["train", "validation"]]


def test_non_monotone_cross_fold_overlap_and_backwards_test():
    folds = _wf(test_len=20 * DAY)
    folds[3], folds[4] = folds[4], folds[3]
    checks = [f["check"] for f in W.audit_walkforward(folds)["findings"]]
    assert checks.count("non_monotone_folds") >= 1
    r = W.audit_walkforward(_wf(test_len=45 * DAY))                              # 45-day tests, 30-day steps
    assert "oos_overlap_across_folds" in {f["check"] for f in r["findings"]}
    r = W.audit_walkforward(_wf(test_len=29 * DAY), label_horizon=2 * DAY)      # only the label horizon overlaps
    assert "oos_overlap_across_folds" in {f["check"] for f in r["findings"]}
    back = W.Fold("b", (50 * DAY, 80 * DAY), (0, 40 * DAY))
    r = W.audit_walkforward([back], label_horizon=DAY, min_folds=1)
    assert {f["check"] for f in r["findings"]} == {"test_precedes_train"}
    r = W.audit_walkforward([W.Fold("b", (50 * DAY, 80 * DAY), (0, 49.5 * DAY))], label_horizon=DAY, min_folds=1)
    assert "missing_purge" in {f["check"] for f in r["findings"]}


def test_oos_reuse_counts_and_too_few_folds():
    folds = _wf(k=3)
    sel = [{"fold": "f2", "split": "test", "metric": "sharpe", "decision": "pick model"},
           {"fold": "f2", "split": "test", "metric": "pf", "decision": "pick threshold"},
           {"fold": "f0", "split": "validation", "metric": "pf", "decision": "ok"},
           {"fold": "nope", "split": "test"}]
    r = W.audit_walkforward(folds, selection=sel)
    checks = [f["check"] for f in r["findings"]]
    assert checks.count("oos_used_for_selection") == 2 and r["holdout_reuse"] == {"f0": 0, "f1": 0, "f2": 2}
    assert {"holdout_reuse", "too_few_folds", "unknown_selection_fold"} <= set(checks) and r["verdict"] == "FAIL"


def test_invalid_windows_flagged_without_crashing():
    r = W.audit_walkforward([W.Fold("x", (10, 5), (20, 30)), *(_wf(k=5))])
    assert r["findings"][0]["check"] == "invalid_window" and r["verdict"] == "FAIL"


def test_overlap_dual_random():
    rng = random.Random(2)
    for _ in range(500):
        a0, b0 = rng.randint(0, 50), rng.randint(0, 50)
        a, b = (a0, a0 + rng.randint(1, 30)), (b0, b0 + rng.randint(1, 30))
        brute = len(set(range(*a)) & set(range(*b)))
        assert W.overlap(a, b) == brute


def test_degradation_with_uncertainty():
    m = [(1.0, 0.4), (1.2, 0.5), (0.9, 0.2), (1.1, 0.6), (1.0, 0.3), (0.8, 0.1)]
    r = W.audit_walkforward(_wf(metrics=m))
    d = r["degradation"]
    assert d["verdict"] == "DEGRADED" and abs(d["ratio"] - (2.1 / 6) / (6.0 / 6)) < 1e-12
    assert d["diff_ci"][0] <= d["mean_diff"] <= d["diff_ci"][1] and d["diff_ci"][1] < 0
    assert d == W.audit_walkforward(_wf(metrics=m))["degradation"]                     # deterministic seed
    neg = W.degradation(_wf(metrics=[(-0.1, 0.2)] * 6))
    assert neg["verdict"] == "IS_NOT_POSITIVE" and neg["ratio"] is None


# ============================================================================================ claims
def _good(**kw):
    c = dict(id="t", statement="s", metric="mean_net_return", value=0.01, n=1000, trials=10, effective_n=1000,
             costs_included=True, funding_included=True, oos=True, period_days=365, regimes=3, instrument="perpetual",
             horizon_hours=24, sr=0.2)
    c.update(kw)
    return C.Claim(**c)


def test_claim_accepted_only_with_complete_strong_evidence():
    r = C.evaluate(_good())
    assert r["verdict"] == "ACCEPT" and all(x["class"] == "note" for x in r["reasons"])


@pytest.mark.parametrize("kw,code,verdict", [
    ({"value": -0.001}, "NOT_PROFITABLE", "REJECT"),
    ({"metric": "profit_factor", "value": 0.98}, "NOT_PROFITABLE", "REJECT"),
    ({"costs_included": False}, "COSTS_OMITTED", "REJECT"),
    ({"funding_included": False}, "FUNDING_OMITTED", "REJECT"),
    ({"funding_included": False, "horizon_hours": 1}, "FUNDING_OMITTED", "INSUFFICIENT"),
    ({"oos": False}, "NO_OOS", "INSUFFICIENT"),
    ({"oos_reused": True}, "OOS_REUSED", "REJECT"),
    ({"effective_n": 60, "sr": 0.6}, "NEFF_BELOW_MIN", "INSUFFICIENT"),
    ({"regimes": 1}, "SINGLE_REGIME", "INSUFFICIENT"),
    ({"period_days": 1}, "SHORT_WINDOW", "INSUFFICIENT"),
    ({"trials": None}, "TRIALS_UNSTATED", "INSUFFICIENT"),
    ({"sr": 0.08, "trials": 402523}, "NOT_SIGNIFICANT_AFTER_MT", "REJECT"),
    ({"sr": 0.08, "trials": 402523}, "DSR_NOT_SIGNIFICANT", "REJECT"),
    ({"sr": None}, "NO_SIGNIFICANCE", "INSUFFICIENT"),
    ({"source_verdict": "zero passes"}, "SOURCE_REPORTS_FAILURE", "REJECT"),
])
def test_each_rejection_reason(kw, code, verdict):
    r = C.evaluate(_good(**kw))
    assert r["verdict"] == verdict and code in {x["code"] for x in r["reasons"]}


@pytest.fixture(scope="module")
def real():
    from vincent.quant.research_audit import git_show
    if git_show(C.HANDOFF) is None:
        pytest.skip("pinned Rupaiyya clone not available")
    return C.audit_real_evidence()


def test_real_evidence_verdicts(real):
    assert real["verdicts"] == {
        "composite_outcomes_edge": "REJECT", "okx_5m_shadow_edge": "REJECT", "paper_ledger_edge": "REJECT",
        "engine_batch01_candidates": "REJECT", "engine_batch03_folds": "REJECT",
        "calibration_pilot_november": "REJECT", "provisional_5m_cohort": "INSUFFICIENT"}
    by = {c["id"]: {r["code"] for r in c["reasons"]} for c in real["claims"]}
    assert {"FUNDING_OMITTED", "NO_OOS", "SINGLE_REGIME", "SHORT_WINDOW", "NEFF_BELOW_MIN"} <= by["composite_outcomes_edge"]
    assert {"NOT_PROFITABLE", "DSR_NOT_SIGNIFICANT", "NOT_SIGNIFICANT_AFTER_MT"} <= by["paper_ledger_edge"]
    assert "SOURCE_REPORTS_FAILURE" in by["engine_batch01_candidates"]
    assert {"NO_OOS", "NEFF_BELOW_MIN", "NO_SIGNIFICANCE"} <= by["provisional_5m_cohort"]


def test_real_evidence_inputs_traceable(real):
    from vincent.quant.research_audit import git_show
    handoff = git_show(C.HANDOFF).splitlines()
    recon = json.loads(C.RECON.read_text())
    for c in real["claims"]:
        assert c["inputs"], c["id"]
        for i in c["inputs"]:
            assert i["ref"]
            if "#$" in i["ref"]:
                assert C._jget(recon, i["ref"].split("#", 1)[1]) == i["value"]
            if i["ref"].startswith(C.HANDOFF):
                ln = int(i["ref"].split(":")[1].split("@")[0])
                assert handoff[ln - 1] == i["quote"]
            if i["ref"].endswith("(vincent-ai)"):
                path, ln = i["ref"].split(" ")[0].split(":")
                line = (C.ROOT / path).read_text().splitlines()[int(ln) - 1]
                assert i["value"].lstrip("-") in line
    vals = {i["name"]: i["value"] for c in real["claims"] for i in c["inputs"]}
    assert vals["family_size"] == 402523 and vals["candidates"] == 763 and vals["paper_composite_outcomes.rows"] == 14390
    assert vals["paper_composite_outcomes.decisions"] == 1800 and vals["okx_5m_shadow_outcomes.rows"] == 616
    assert vals["trades"] == 232 and round(vals["expectancy_r"], 4) == -0.3074
    pl = real["paper_ledger_statistics"]
    assert round(pl["moments"]["t"], 3) == -3.864 and pl["clusters"]["clusters"] <= 232
    assert all(pl[k]["n_eff"] <= 232 for k in ("geyer", "bartlett"))


def test_real_evidence_trust_and_committed_report(real):
    trust = {t["artifact"]: t for t in real["evidence_trust"]}
    assert trust["data/rupaiyya_real/paper_export_20261209.txt"]["trusted"]
    assert not trust["master_research_v3/shortlist.json"]["trusted"]
    if HAS_MCP:
        assert trust["rupaiyya-mcp:research/frozen_spot_forward_mcp.ipynb@fe73963"]["trusted"]
    committed = json.loads(C.OUT.read_text())
    assert committed == json.loads(json.dumps(C._jsonable(real), ensure_ascii=False))

"""Ed25519 evidence / approval / lineage signatures: forgery, key confusion across purposes, tampering, key files,
public-key-only verification and the HMAC migration flag."""
import hashlib
import hmac
import os
import stat
from dataclasses import replace

import pytest

from vincent.improve import promotion as P
from vincent.improve.lineage import LineageError, LineageLedger, sha256_json
from vincent.security import keygen
from vincent.security import signing as S
from tests.test_crossseed_promotion import _evidence

EV, AP, LN = S.SigningKey.generate("evidence"), S.SigningKey.generate("approval"), S.SigningKey.generate("lineage")


def _policy(**kw):
    return P.PromotionPolicy(evidence_public_key=EV.public, approval_public_key=AP.public, memory_ledger=True,
                             min_seeds=5, **kw)


def _signed():
    return P.sign_evidence(_evidence(), EV)


def test_signature_format_carries_purpose_and_key_id():
    ev = _signed()
    prefix, purpose, kid, sig = ev.signature.split(":")
    assert (prefix, purpose, kid, len(bytes.fromhex(sig))) == ("ed25519", "evidence", EV.kid, 64)
    assert EV.kid != AP.kid != LN.kid


def test_valid_evidence_verifies_with_public_key_only():
    ev = _signed()
    P.verify_evidence(ev, "m@v2", "m@v1", _policy())
    pub_hex_only = P.PromotionPolicy(evidence_public_key=EV.public.hex(), min_seeds=5)
    P.verify_evidence(ev, "m@v2", "m@v1", pub_hex_only)
    with pytest.raises(P.PromotionError, match="PUBLIC keys only"):
        P.verify_evidence(ev, "m@v2", "m@v1", P.PromotionPolicy(evidence_public_key=EV, min_seeds=5))


def test_forgery_and_tampering_refused():
    ev = _signed()
    pol = _policy()
    tampered = replace(ev, verifier_pass_rate=0.999)
    with pytest.raises(P.PromotionError, match="signature invalid"):
        P.verify_evidence(tampered, "m@v2", "m@v1", pol)
    flipped = ev.signature[:-2] + ("00" if ev.signature[-2:] != "00" else "11")
    with pytest.raises(P.PromotionError, match="signature invalid"):
        P.verify_evidence(replace(ev, signature=flipped), "m@v2", "m@v1", pol)
    rogue = P.sign_evidence(_evidence(), S.SigningKey.generate("evidence"))          # attacker's own key
    with pytest.raises(P.PromotionError, match="signature invalid"):
        P.verify_evidence(rogue, "m@v2", "m@v1", pol)
    # Attacker's key + forged kid header claiming to be the operator's key
    forged = rogue.signature.split(":")
    forged[2] = EV.kid
    with pytest.raises(P.PromotionError, match="signature invalid"):
        P.verify_evidence(replace(rogue, signature=":".join(forged)), "m@v2", "m@v1", pol)
    for junk in ("", "ed25519", "ed25519:evidence:" + EV.kid + ":zz", "0" * 64):
        with pytest.raises(P.PromotionError, match="signature invalid"):
            P.verify_evidence(replace(ev, signature=junk), "m@v2", "m@v1", pol)


def test_key_confusion_across_purposes_refused():
    ev = _signed()
    message = ev.digest().encode()
    # A signature made by one purpose's key never verifies for another purpose, even with a matching public key.
    assert S.verify("evidence", EV.public, message, EV.sign(message))
    assert not S.verify("approval", EV.public.raw, message, EV.sign(message))
    relabelled = EV.sign(message).replace(":evidence:", ":approval:")
    assert not S.verify("approval", EV.public.raw, message, relabelled)
    assert not S.verify("approval", EV.public, message, relabelled)          # PublicKey bound to another purpose
    # Same raw key pair (operator mistake) used for two purposes: domain separation still blocks reuse.
    same = os.urandom(32)
    as_ev, as_ap = S.SigningKey("evidence", same), S.SigningKey("approval", same)
    sig = as_ev.sign(message)
    assert not S.verify("approval", as_ap.public, message, sig.replace(":evidence:" + as_ev.kid, ":approval:" + as_ap.kid))
    # Lineage key cannot sign evidence, evidence key cannot mint approvals, and vice versa.
    with pytest.raises(P.PromotionError, match="cannot sign 'evidence'"):
        P.sign_evidence(_evidence(), LN)
    with pytest.raises(P.PromotionError, match="cannot sign 'approval'"):
        P.mint_approval_token(ev.digest(), "op", EV)
    tok = P.mint_approval_token(ev.digest(), "op", AP)
    evidence_signed_token = replace(tok, mac=EV.sign(tok.message().encode()))
    with pytest.raises(P.PromotionError, match="approval token signature"):
        P.verify_approval(evidence_signed_token, ev, _policy())
    P.verify_approval(tok, ev, _policy())
    # approval public key given as the evidence public key (and vice versa) is refused
    with pytest.raises(P.PromotionError):
        P.verify_evidence(ev, "m@v2", "m@v1", P.PromotionPolicy(evidence_public_key=AP.public, min_seeds=5))
    # identical evidence/approval public keys are refused outright
    with pytest.raises(P.PromotionError, match="must differ"):
        P.verify_approval(tok, ev, P.PromotionPolicy(evidence_public_key=AP.public.hex(),
                                                     approval_public_key=AP.public.hex(), memory_ledger=True))


def test_hmac_signing_removed_and_legacy_needs_explicit_migration_flag():
    with pytest.raises(P.PromotionError, match="HMAC signing was removed"):
        P.sign_evidence(_evidence(), b"s" * 32)
    old_secret, old_approval = b"s" * 32, b"a" * 32
    legacy = _evidence()
    legacy.signature = hmac.new(old_secret, legacy.digest().encode(), hashlib.sha256).hexdigest()
    with pytest.raises(P.PromotionError, match="signature invalid"):
        P.verify_evidence(legacy, "m@v2", "m@v1", _policy())                      # refused by default
    migrate = _policy(verify_old_hmac=True)
    migrate.signing_key, migrate.approval_key = old_secret, old_approval
    P.verify_evidence(legacy, "m@v2", "m@v1", migrate)
    migrate.signing_key = b"x" * 32
    with pytest.raises(P.PromotionError, match="signature invalid"):
        P.verify_evidence(legacy, "m@v2", "m@v1", migrate)
    tok = P.ApprovalToken(legacy.digest(), "op", 1e12, "n-legacy")
    tok.mac = hmac.new(old_approval, tok.message().encode(), hashlib.sha256).hexdigest()
    with pytest.raises(P.PromotionError, match="approval token signature"):
        P.verify_approval(tok, legacy, _policy())
    migrate.signing_key = old_secret
    P.verify_approval(tok, legacy, migrate)
    assert P.PromotionPolicy.from_spec({"verify_old_hmac": True, "evidence_public_key": "ab"}).verify_old_hmac is False


def test_key_files_are_0600_and_bound_to_purpose(tmp_path):
    private, public = S.generate_keypair("evidence", tmp_path)
    assert stat.S_IMODE(os.stat(private).st_mode) == 0o600
    key = S.load_signing_key(private, "evidence")
    assert S.load_public_key(public, "evidence") == key.public
    with pytest.raises(S.SigningError, match="purpose"):
        S.load_signing_key(private, "approval")
    with pytest.raises(S.SigningError, match="purpose"):
        S.load_public_key(public, "approval")
    os.chmod(private, 0o640)
    with pytest.raises(S.SigningError, match="0600"):
        S.load_signing_key(private, "evidence")
    os.chmod(private, 0o600)
    with pytest.raises(FileExistsError):
        S.generate_keypair("evidence", tmp_path)                                  # never overwrite a key
    link = tmp_path / "link.key"
    link.symlink_to(private)
    with pytest.raises(S.SigningError, match="regular file"):
        S.load_signing_key(link, "evidence")
    assert "kid" in repr(key) and private.read_text().split(":")[1].strip() not in repr(key)
    ev = P.sign_evidence(_evidence(), str(private))                               # sign from the key file
    P.verify_evidence(ev, "m@v2", "m@v1", P.PromotionPolicy(evidence_public_key=str(public), min_seeds=5))


def test_keygen_cli(tmp_path, capsys):
    assert keygen.main(["approval", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("approval:") and "kid=" in out
    assert stat.S_IMODE(os.stat(tmp_path / "approval.key").st_mode) == 0o600


def test_signed_lineage_head_detects_truncation_and_forgery():
    led = LineageLedger()
    for v in ("v1", "v2"):
        led.append("candidate", "m", v, manifest_sha256=sha256_json([v]), data_sha256=sha256_json(["d"]),
                   config_sha256=sha256_json(["c"]), evidence_sha256=sha256_json(["e", v]))
    cp = led.sign_head(LN)
    assert led.verify_signed_head(cp, LN.public) == 2
    with pytest.raises(LineageError):
        led.sign_head(EV)                                                         # wrong purpose
    with pytest.raises(LineageError, match="signature invalid"):
        led.verify_signed_head({**cp, "seq": 1}, LN.public)                       # tampered checkpoint
    with pytest.raises(LineageError, match="signature invalid"):
        led.verify_signed_head(cp, EV.public)                                     # key confusion
    with pytest.raises(LineageError, match="signature invalid"):
        led.verify_signed_head({**cp, "signature": EV.sign(b"x")}, LN.public)
    fresh = LineageLedger()                                                       # rewritten history
    fresh.append("candidate", "m", "v1", manifest_sha256=sha256_json(["other"]), data_sha256=sha256_json(["d"]),
                 config_sha256=sha256_json(["c"]), evidence_sha256=sha256_json(["e"]))
    with pytest.raises(LineageError, match="does not contain"):
        fresh.verify_signed_head(cp, LN.public)

"""Independent live receipt consumer; read-only contract, never authorizes a write.
Trusted caller must choose root pin, expected request and full provider claim
and obtain a fresh challenge response; no network/credentials/Delta mutations here.
"""
import hashlib
import json
import re

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

HASH = re.compile(r"[0-9a-f]{64}\Z")
SIGNATURE = re.compile(r"[0-9a-f]{128}\Z")
MAX_INT = 2**53 - 1

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def exact(obj, fields):
    return type(obj) is dict and set(obj) == set(fields.split())

def integer(x, minimum=0):
    return type(x) is int and minimum <= x <= MAX_INT

def digest(x):
    return type(x) is str and HASH.fullmatch(x) is not None

def canonical(obj):
    # Contract uses ASCII keys and values only, safe integers, null and booleans.
    def valid(x):
        if x is None or type(x) is bool:
            return True
        if type(x) is int:
            return -MAX_INT <= x <= MAX_INT
        if type(x) is str:
            return x.isascii()
        if type(x) is dict:
            return all(type(k) is str and k.isascii() and valid(v) for k,v in x.items())
        return False
    require(valid(obj), "INVALID_CANONICAL")
    return json.dumps(obj, sort_keys=True, separators=(",",":"), ensure_ascii=False).encode()

def verify(key, signature, payload):
    require(digest(key) and type(signature) is str and SIGNATURE.fullmatch(signature), "INVALID_SIGNATURE")
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(key)).verify(bytes.fromhex(signature), payload)

def verify_live(result, certificate, pinned_root, expected_request, provider_claim, provider_signature,
                expected_claim, *, now, max_age=10):
    require(integer(now,1) and integer(max_age,1) and max_age<=30, "INVALID_CLOCK")
    require(exact(certificate,"schema namespace epoch issued_at expires_at keys signature") and
            certificate["schema"]=="vincent-custody-authority-v1" and certificate["namespace"]=="native-v9b" and
            integer(certificate["epoch"],1) and integer(certificate["issued_at"],1) and integer(certificate["expires_at"],1) and
            certificate["issued_at"] <= now < certificate["expires_at"], "INVALID_CERTIFICATE")
    keys=certificate["keys"]
    require(exact(keys,"provider owner evaluator receipt") and all(digest(v) for v in keys.values())
            and digest(pinned_root) and len(set([pinned_root,*keys.values()]))==5, "INDEPENDENT_KEYS_REQUIRED")
    body={k:v for k,v in certificate.items() if k!="signature"}
    cert_bytes=b"vincent-custody-authority-v1\0"+canonical(body)
    verify(pinned_root,certificate["signature"],cert_bytes)
    authority_id=hashlib.sha256(cert_bytes).hexdigest()
    require(exact(result,"receipt signature"),"INVALID_RECEIPT")
    receipt=result["receipt"]
    require(exact(receipt,"schema request state observed_at") and receipt["schema"]=="vincent-fence-receipt-v1",
            "INVALID_RECEIPT")
    req=receipt["request"]
    require(exact(req,"schema namespace authority_id action nonce issued_at expires_at run fence") and
            canonical(req)==canonical(expected_request) and req["schema"]=="vincent-fence-request-v1" and
            req["namespace"]=="native-v9b" and req["authority_id"]==authority_id and req["action"]=="inspect" and
            digest(req["nonce"]) and integer(req["issued_at"],1) and integer(req["expires_at"],1) and
            integer(req["fence"],1) and type(req["run"]) is str and re.fullmatch(r"[1-9][0-9]{0,19}",req["run"]),
            "INVALID_CHALLENGE")
    observed=receipt["observed_at"]
    require(integer(observed,1) and req["issued_at"]<=observed<=now<req["expires_at"]<=certificate["expires_at"]
            and now-observed<=max_age, "STALE_RECEIPT")
    verify(keys["receipt"],result["signature"],b"vincent-fence-receipt-v1\0"+canonical(receipt))
    state=receipt["state"]
    require(exact(state,"fence revision root used_bytes capacity_bytes capacity_evidence run expires_at authority_id")
            and state["run"]==req["run"] and state["fence"]==req["fence"] and state["authority_id"]==authority_id
            and integer(state["expires_at"],1) and now<state["expires_at"]<=certificate["expires_at"]
            and integer(state["fence"],1) and integer(state["revision"]) and (state["root"] is None or digest(state["root"]))
            and integer(state["capacity_bytes"],1) and integer(state["used_bytes"]) and state["used_bytes"]<=state["capacity_bytes"]
            and digest(state["capacity_evidence"]), "STALE_OR_INVALID_FENCE")
    # Bind to the full independently provider-signed UC claim. Caller separately
    # runs ProviderAdmission.check(), including table/volume/campaign lease checks.
    require(exact(provider_claim,"schema purpose campaign parent commit review_digest job_id run_id fence capacity_bytes issued_at expires_at table volume free_compute private_acl_verified free_capacity_verified capacity_reserved registered_run exclusive_writer")
            and canonical(provider_claim)==canonical(expected_claim) and provider_claim["schema"]=="vincent-provider-custody-v1"
            and provider_claim["purpose"] in ("native","fixture") and provider_claim["run_id"]==req["run"]
            and type(provider_claim["fence"]) is int and provider_claim["fence"]==req["fence"]
            and type(provider_claim["capacity_bytes"]) is int and provider_claim["capacity_bytes"]==state["capacity_bytes"]
            and integer(provider_claim["issued_at"],1) and integer(provider_claim["expires_at"],1)
            and provider_claim["issued_at"]<=now<provider_claim["expires_at"]<=state["expires_at"]
            and all(provider_claim[k] is True for k in ("free_compute","private_acl_verified","free_capacity_verified",
                     "capacity_reserved","registered_run","exclusive_writer")), "PROVIDER_CLAIM_MISMATCH")
    claim_bytes=canonical(provider_claim)
    verify(keys["provider"],provider_signature,claim_bytes)
    require(hashlib.sha256(claim_bytes).hexdigest()==state["capacity_evidence"], "CAPACITY_EVIDENCE_MISMATCH")
    return state.copy()

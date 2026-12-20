"""Strict evidence contract for a separately administered native custody writer.

This rejects metadata-only capacity, incomplete ACLs and a runner holding direct
WRITE VOLUME. It cannot measure a managed provider quota or provision identities.
All externally collected reports stay private; this envelope binds their hashes.
No credentials, network, provisioning, signing keys or training hooks.
"""
import hashlib
import re
from .verify_live import canonical, digest, exact, integer, require, verify
from experiments.vincent_unified.uc_candidate_storage import TABLE, VOLUME

DOMAIN = b"vincent-native-custody-evidence-v1\0"
COMPONENTS = (
    "parent_restore", "candidate_weights", "optimizer", "rng",
    "rollback", "staging", "manifest_metadata", "unreclaimed_objects"
)
ACL = (
    "groups_resolved", "owner_independent", "runner_write_denied",
    "writer_only_non_admin", "registry_writer_only", "negative_write_test",
    "provider_fence_checked", "no_other_runtime_writer"
)
PRINCIPAL = re.compile(r"[a-zA-Z0-9_.:@-]{1,180}\Z")

def principal(value):
    return type(value) is str and PRINCIPAL.fullmatch(value) is not None

def required_bytes(components):
    # Explicit *additional* peak bytes beyond measured used bytes. Include
    # concurrent generations, staging and unreclaimed files conservatively.
    require(type(components) is dict and set(components) == set(COMPONENTS),
            "INCOMPLETE_STORAGE_ENVELOPE")
    require(all(integer(n) for n in components.values()), "INVALID_COMPONENT_BYTES")
    require(all(components[k] > 0 for k in COMPONENTS[:7]),
            "INCOMPLETE_NATIVE_STATE_ENVELOPE")
    total = sum(components.values())
    require(integer(total, 1), "STORAGE_ENVELOPE_OVERFLOW")
    return total

def verify_detailed_evidence(envelope, certificate, root_pin, provider_claim, *,
                             expected_writer, expected_runner, actual_principal,
                             expected_evidence_sha256, now):
    # Protected caller chooses independently pinned keys, claim, role identities
    # and evidence digest. No trust originates from a training process.
    require(integer(now, 1), "INVALID_CLOCK")
    require(exact(certificate, "schema namespace epoch issued_at expires_at keys signature")
            and certificate["schema"] == "vincent-custody-authority-v1"
            and certificate["namespace"] == "native-v9b"
            and integer(certificate["epoch"], 1)
            and integer(certificate["issued_at"], 1)
            and integer(certificate["expires_at"], 1)
            and certificate["issued_at"] <= now < certificate["expires_at"],
            "INVALID_AUTHORITY_CERTIFICATE")
    keys = certificate["keys"]
    require(exact(keys, "provider owner evaluator receipt")
            and all(digest(k) for k in keys.values()) and digest(root_pin)
            and len(set([root_pin, *keys.values()])) == 5, "INDEPENDENT_KEYS_REQUIRED")
    cert_payload = b"vincent-custody-authority-v1\0" + canonical(
        {k: v for k, v in certificate.items() if k != "signature"})
    verify(root_pin, certificate["signature"], cert_payload)
    require(exact(envelope, "body signatures") and
            exact(envelope["signatures"], "provider evaluator"), "DUAL_SIGNATURE_REQUIRED")
    body = envelope["body"]
    require(exact(body, "schema authority_id claim_sha256 volume table writer runner "
                        "provider_resource_sha256 capacity_report_sha256 acl_report_sha256 "
                        "denial_receipt_sha256 envelope_manifest_sha256 observed_at expires_at "
                        "limit_bytes used_bytes other_reserved_bytes safety_headroom_bytes "
                        "allocation_bytes components acl source"), "INVALID_EVIDENCE_SCHEMA")
    require(body["schema"] == "vincent-native-custody-evidence-v1"
            and body["source"] == "provider_authoritative_reservation"
            and body["authority_id"] == hashlib.sha256(cert_payload).hexdigest()
            and body["volume"] == str(VOLUME) and body["table"] == TABLE,
            "INVALID_STORAGE_SCOPE_OR_SOURCE")
    require(all(digest(body[k]) for k in (
        "claim_sha256", "provider_resource_sha256", "capacity_report_sha256",
        "acl_report_sha256", "denial_receipt_sha256", "envelope_manifest_sha256")),
        "REQUIRED_REPORT_HASH_MISSING")
    payload = DOMAIN + canonical(body)
    require(digest(expected_evidence_sha256)
            and hashlib.sha256(payload).hexdigest() == expected_evidence_sha256,
            "EVIDENCE_PIN_MISMATCH")
    for role in ("provider", "evaluator"):
        verify(keys[role], envelope["signatures"][role], payload)
    require(type(provider_claim) is dict and provider_claim.get("purpose") == "native"
            and provider_claim.get("table") == TABLE
            and provider_claim.get("volume") == str(VOLUME)
            and body["claim_sha256"] == hashlib.sha256(canonical(provider_claim)).hexdigest()
            and integer(provider_claim.get("capacity_bytes"), 1)
            and integer(provider_claim.get("expires_at"), 1)
            and integer(provider_claim.get("issued_at"), 1)
            and provider_claim["issued_at"] <= now < provider_claim["expires_at"],
            "PROVIDER_CLAIM_MISMATCH")
    require(integer(body["observed_at"], 1) and integer(body["expires_at"], 1)
            and body["observed_at"] <= now < body["expires_at"]
            <= min(certificate["expires_at"], provider_claim["expires_at"])
            and body["expires_at"] - body["observed_at"] <= 3600,
            "STALE_OR_UNBOUNDED_EVIDENCE")
    require(all(principal(p) for p in (expected_writer, expected_runner,
                                      actual_principal, body["writer"], body["runner"]))
            and expected_writer == actual_principal == body["writer"]
            and expected_runner == body["runner"]
            and expected_writer.casefold() != expected_runner.casefold(),
            "WRITER_IDENTITY_NOT_ISOLATED")
    require(type(body["acl"]) is dict and set(body["acl"]) == set(ACL)
            and all(body["acl"][k] is True for k in ACL),
            "EFFECTIVE_ACL_OR_FENCE_NOT_ENFORCED")
    nums = ("limit_bytes", "used_bytes", "other_reserved_bytes",
            "safety_headroom_bytes", "allocation_bytes")
    require(all(integer(body[k]) for k in nums)
            and body["limit_bytes"] > 0 and body["safety_headroom_bytes"] > 0
            and body["allocation_bytes"] > 0, "INVALID_CAPACITY_MEASUREMENT")
    free = body["limit_bytes"] - body["used_bytes"] - body["other_reserved_bytes"] - body["safety_headroom_bytes"]
    need = required_bytes(body["components"])
    require(need <= body["allocation_bytes"] <= free
            and body["allocation_bytes"] == provider_claim["capacity_bytes"],
            "INSUFFICIENT_OR_UNRESERVED_CAPACITY")
    return {"required_bytes": need, "reserved_bytes": body["allocation_bytes"],
            "free_after_other_reservations_and_headroom": free, "writer": body["writer"],
            "expires_at": body["expires_at"]}

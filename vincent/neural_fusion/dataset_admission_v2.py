"""Stricter exact-scope dataset evidence gate, not a loader or training approval.

Use only from a protected runtime whose independently administered trust root,
receipt verifier and replay ledger are provisioned outside Vincent. Nothing in
this module creates a key, signs an approval, downloads rows or admits data.
"""
import re
import time
from experiments.vincent_unified.trust_registry import canonical, make_persistent_verifier
from .frontier_datasets import candidates, BASE_CLAIMS

SHA40 = re.compile("[a-f0-9]{40}")
SHA64 = re.compile("[a-f0-9]{64}")
SIGN = re.compile(r"v3\.([A-Za-z0-9_-]{8,64})\.[a-f0-9]{128}\.([A-Za-z0-9_-]{8,64})\.[a-f0-9]{128}\.[a-f0-9]{64}")
FIELDS = {"schema","repo","revision","split","config","phase","issued_at","expires_at",
          "owner_key_id","evaluator_key_id","source_inventory_sha256","lineage_manifest_sha256",
          "teacher_terms_sha256","license_manifest_sha256","attribution_manifest_sha256",
          "filtered_manifest_sha256","filter_code_sha256","candidate_rows","accepted_rows",
          "rejected_rows","protected_evaluation_sha256","contamination_receipt_sha256",
          "contamination_checked_rows","accepted_overlap_rows","claims"}
DIGEST_FIELDS = {x for x in FIELDS if x.endswith("_sha256")}

def scope_status(doc, *, repo, revision, config, split, phase, evaluation_sha256, now):
    if type(doc) is not dict or set(doc) != FIELDS or doc["schema"] != "vincent-dataset-admission-v2":
        return "HOLD_SCHEMA"
    if (repo not in {r["repo"] for r in candidates()} or not isinstance(revision,str) or
            not SHA40.fullmatch(revision) or type(phase) is not int or phase not in (1,2) or
            split != "train" or not isinstance(config,str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}",config) or
            (doc["repo"],doc["revision"],doc["config"],doc["split"],doc["phase"]) !=
            (repo,revision,config,split,phase) or type(doc["phase"]) is not int):
        return "HOLD_SCOPE"
    if (any(not isinstance(doc[k],str) or not SHA64.fullmatch(doc[k]) or doc[k] == "0"*64
            for k in DIGEST_FIELDS) or doc["protected_evaluation_sha256"] != evaluation_sha256):
        return "HOLD_MANIFEST"
    issued, exp = doc["issued_at"],doc["expires_at"]
    if type(issued) is not int or type(exp) is not int or not 0 < issued <= now < exp or exp-issued > 86400:
        return "HOLD_WINDOW"
    n, a, r, checked, overlap = (doc[k] for k in ("candidate_rows","accepted_rows","rejected_rows",
        "contamination_checked_rows","accepted_overlap_rows"))
    if (any(type(x) is not int or x < 0 for x in (n,a,r,checked,overlap))
            or a < 1 or n != a+r or checked != n or overlap != 0):
        return "HOLD_CONTAMINATION_OR_COUNTS"
    required = BASE_CLAIMS | ({"trading_phase_accepted"} if phase == 2 else set())
    if type(doc["claims"]) is not dict or set(doc["claims"]) != required or any(
            v != "PASS" for v in doc["claims"].values()):
        return "HOLD_CLAIMS"
    owner, evaluator = doc["owner_key_id"],doc["evaluator_key_id"]
    if not all(isinstance(x,str) and re.fullmatch(r"[A-Za-z0-9_-]{8,64}",x) for x in (owner,evaluator)) or owner == evaluator:
        return "HOLD_ROLE_IDS"
    return "SCOPE_VALID_NOT_AUTHORIZED"

def build_admission_gate(root_public_key, registry_loader, replay_ledger, verify_receipts, *, clock=None):
    # Reuse actual external-root Ed25519 dual-role verifier; it atomically consumes
    # its nonce and prevents registry rollback. The signed v2 schema distinguishes
    # this payload from growth approvals. verify_receipts MUST independently
    # resolve manifests, exact filtered bytes, rights/teacher evidence, protected
    # evaluator corpus, phase acceptance, and recompute the contamination report.
    clock = time.time if clock is None else clock
    verify = make_persistent_verifier(root_public_key, registry_loader, replay_ledger, verify_receipts, clock=clock)
    def gate(doc, signature, *, repo, revision, config, split, phase, evaluation_sha256):
        status = scope_status(doc,repo=repo,revision=revision,config=config,split=split,phase=phase,
                              evaluation_sha256=evaluation_sha256,now=int(clock()))
        if status != "SCOPE_VALID_NOT_AUTHORIZED":
            return status
        match = SIGN.fullmatch(signature) if isinstance(signature,str) else None
        if not match or match.groups() != (doc["owner_key_id"],doc["evaluator_key_id"]):
            return "HOLD_ROLE_SIGNATURE"
        return "ELIGIBLE_FOR_VERIFIED_ROW_SELECTION_V2" if verify(canonical(doc),signature) else "HOLD_EXTERNAL_TRUST_OR_RECEIPTS"
    return gate

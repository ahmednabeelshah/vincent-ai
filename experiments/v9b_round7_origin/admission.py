"""Fail-closed planning contract, not an authorization issuer or execution entry.
Evidence must be independently verified by the private coordinator. The public
fixture cannot grant access, restore data, submit jobs, or approve promotion."""
import re
HEX=re.compile(r"[a-f0-9]{64}")
COMMIT=re.compile(r"[a-f0-9]{40}")
REQUIRED=("curriculum_semantics","source_manifest","protected_split_firewall","native_mask_roundtrip","domain_coverage","evaluation_locked","codex_round8_ack","exact_training_compatibility","exact_generation_policy","native_journal_fork","private_acl","free_only","idle_exclusive","transfer_capacity","source_review","cpu_ci","owner_admission")
def blockers(doc):
    bad=[]
    for field in ("entry_commit","engine_commit"):
        if not COMMIT.fullmatch(str(doc.get(field,""))):bad.append(field)
    for field in ("curriculum_digest","panel_digest","parent_manifest_digest","experiment_digest"):
        if not HEX.fullmatch(str(doc.get(field,""))):bad.append(field)
    if doc.get("mode")!="exact" or doc.get("approximate_dispatch") is not False:bad.append("exact_mode")
    if doc.get("journal")!="native" or doc.get("new_binding") is not True or doc.get("optimizer_policy")!="fresh_matched_fork":bad.append("fork_contract")
    if doc.get("recovery_release")!=485753315:bad.append("recovery_parent")
    if type(doc.get("updates_per_arm"))!=int or not 1<=doc["updates_per_arm"]<=4 or doc.get("arms")!=2:bad.append("pilot_bound")
    evidence=doc.get("evidence")
    if not isinstance(evidence,dict):evidence={}
    profile=doc.get("execution_profile","round8_exact")
    if profile not in ("round8_exact","native_reference"):bad.append("execution_profile")
    if profile=="native_reference" and doc.get("engine_commit")!="6db5c58ba9934ed15349f58e2bb8966a5efaa049":bad.append("native_reference_source")
    required=tuple("native_reference_compatibility" if gate=="codex_round8_ack" and profile=="native_reference" else gate for gate in REQUIRED)
    for gate in required:
        receipt=evidence.get(gate)
        if not isinstance(receipt,dict) or receipt.get("verified") is not True or not HEX.fullmatch(str(receipt.get("receipt_sha256",""))) or receipt.get("experiment_digest")!=doc.get("experiment_digest"):
            bad.append(gate)
    return bad

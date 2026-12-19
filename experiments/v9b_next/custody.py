"""Evaluator only. No question generator, signing key, training hook or release authority.

Trust anchors must be pinned outside this checkout. Signed objects are separate from
the private data. Keys correspond to independent scientific, custody and repeat roles.
"""
from collections import Counter
from pathlib import Path
import os
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.exceptions import InvalidSignature
from .common import check, INV, RUN, DOMAINS, digest, catalog
from .retention import history, regression, guardrail, parity
from gates import sha64
from evaluation import blind_scores, block_overlap, keys, CONTROLS
from experiments.v9b_r3.cpu_accuracy_gate import evaluate_cpu_gate

TOPICS={
    "reasoning":("partial_order","constraint","reachability","planning"),
    "mathematics":("rational","geometry","counting","integers"),
    "coding":("parsing","intervals","state_machine","transform"),
    "finance":("settlement","exposure","reconciliation","units")}
VARIANTS=("normal","boundary","distractor","inverse","flip_a","flip_b","paraphrase","composition")
EXTRA=("direct_kd_replay","last_only","ungated","format_only","cheap_composition",
       "permuted_router","wrong_record","anchor_shuffle","uncalibrated","digit_only")

def slots():
    """Empty scheduling coordinates. Never populate questions in a research process."""
    return [(d,t,n,v) for d in DOMAINS for t in TOPICS[d] for n in range(8) for v in VARIANTS]

def message(kind,body):
    return ("Vincent-V9B-CPU/v1/"+kind+"/"+digest(body)).encode("ascii")

def verify(keys_by_role,role,kind,body,signature):
    check(set(keys_by_role)=={"science","custodian","repeat"} and
          len(set(keys_by_role.values()))==3 and all(sha64(k) for k in keys_by_role.values()),
          "independent public keys required")
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(keys_by_role[role])).verify(
            bytes.fromhex(signature),message(kind,body))
    except (InvalidSignature,TypeError,ValueError) as e:
        raise ValueError("unverified evidence") from e

def validate_diagnostic(receipt):
    """Validate independently delivered science. Never ask the provider or infer from job success."""
    check(receipt and receipt.get("run_id")==RUN and receipt.get("job_id")==957700299423712
          and receipt.get("task_id")==121958716960690 and receipt.get("terminal_success") is True
          and receipt.get("reconciled") is True and receipt.get("cpu_only") is True
          and receipt.get("source")=="39e2f9a5ea01251ac7407d1dba64cd152ad91469"
          and type(receipt.get("execution_ms")) is int and receipt["execution_ms"]>0
          and sha64(receipt.get("receipt_sha256")),"HOLD_DIAGNOSTIC")
    r=receipt["report"]
    check(r["status"]=="V9B_FROZEN_DIAGNOSTIC_COMPLETE" and r["execution_device"]=="cpu"
          and r["parent_manifest"]==INV["parent"] and r["historical_panel"]==INV["blocked_panel"]
          and sha64(r["tokenizer_sha256"]) and r["restoration_verified"] is True
          and r["checkpoint_readback"] is True and r["optimizer_steps"]==0
          and r["promotion_allowed"] is False and r["exact_overlap"]==0,"diagnostic provenance")
    check(r["historical"]["overall"]["tested"]==176 and r["historical"]["overall"]["correct"]==12
          and r["historical"]["families"]["scanner"]["correct"]==8
          and r["development"]["overall"]["tested"]==36,"baseline mismatch")
    from vincent.neural_fusion.paired_checkpoint_eval import fresh_tasks
    dev=fresh_tasks(seed=261219,per_family=4)
    check(r["development_digest"]==digest([t["id"] for t in dev])
          and {x["family"] for x in r["conditional_baseline"]}=={x["family"] for x in dev}
          and len(r["conditional_baseline"])==9,"development mismatch")
    peers={p["repo"]:p["blocks"] for p in INV["sources"]}
    blocks=r["block_omissions"]
    check(set(r["peer_omissions"])==set(r["routing_weights"])==set(peers)
          and len(blocks)==56 and Counter(k.partition(":")[0] for k in blocks)==peers
          and all(b["repo"]+":"+b["block_id"] in blocks for b in INV["blocks"] if b["block_id"]),
          "graph coverage")
    for effect in [*blocks.values(),*r["peer_omissions"].values(),r["shuffled_hidden"]]:
        check(effect["rows"]==9 and type(effect["mean_logp_delta"]) in (float,int)
              and 0<=effect["improved"]<=9 and 0<=effect["worsened"]<=9-effect["improved"],"bad contrast")
    return digest(receipt)

def layout(items):
    check(len(items)==1024 and len({r["id"] for r in items})==1024,"sealed count")
    check(Counter((r["domain"],r["topic"],r["cluster"],r["variant"]) for r in items)==Counter(slots()),
          "unbalanced family design")
    families={}
    for r in items:
        name=(r["domain"],r["topic"],r["cluster"])
        check(r["family"] and families.setdefault(name,r["family"])==r["family"],"family split")
    check(len(set(families.values()))==128,"reused family")

def exclusion(rows,prior):
    check(prior and all(sha64(x["derivation"]) and sha64(x["source"]) and x["family"] for x in rows+prior),
          "provenance missing")
    for field in ("id","family","derivation"):
        check(not {r[field] for r in rows}&{r[field] for r in prior},"prior identity or solution reuse")
    check(len({keys(r["prompt"])[0] for r in rows})==len(rows),"duplicate normalized question")
    block_overlap([r["prompt"] for r in rows],[r["prompt"] for r in prior])

def preflight(trust,packet,private):
    lock,seal=packet["lock"],packet["seal"]
    verify(trust,"science","freeze",lock,packet["freeze_signature"])
    verify(trust,"custodian","sealed",seal,packet["seal_signature"])
    d=packet["diagnostic"]
    check(lock["diagnostic"]==validate_diagnostic(d)
          and lock["tokenizer"]==d["report"]["tokenizer_sha256"]
          and lock["parent"]==INV["parent"] and lock["graph"]==catalog()["inventory"]
          and lock["native_cpu"] is True and lock["development_cleared"] is True
          and lock["budgets_matched"] is True and lock["trained_on_benchmark"] is False,
          "freeze invalid")
    check(all(sha64(lock[k]) for k in ("candidate","scorer","baseline_ids","old_panel","history",
                                      "source","training","budget","policy")),"freeze hashes")
    check(set(lock["controls"])==set(CONTROLS+EXTRA) and all(sha64(z) for z in lock["controls"].values())
          and lock["controls"]["parent"]==INV["parent"],"comparator lock")
    check(seal["freeze"]==digest(lock) and type(seal["created"]) is int and type(lock["time"]) is int
          and seal["created"]>lock["time"]>0 and seal["semantic_review"] is True
          and seal["independent"] is True and seal["private_corpus_checked"] is True
          and seal["answer_audit"] is True and sha64(seal["answer_key"]) and sha64(seal["screen"]),
          "custody order or audit")
    items,old,unsafe,prior=[private[k] for k in ("items","old","unsupported","exposures")]
    check(seal["items"]==digest(items) and seal["unsupported"]==digest(unsafe)
          and lock["old_panel"]==digest(old) and lock["history"]==digest(prior),"manifest drift")
    layout(items)
    check(Counter(r["domain"] for r in unsafe)=={d:32 for d in DOMAINS} and
          {r["domain"] for r in old}==set(DOMAINS),"supplemental coverage")
    ids=[r["id"] for r in items+old+unsafe+private["historical"]]
    check(all(type(k) is str and k.strip() for k in ids) and len(ids)==len(set(ids)),"shared ID")
    from vincent.neural_fusion.paired_checkpoint_eval import canonical_hash
    check(canonical_hash(private["historical"])==INV["blocked_panel"],"historical identity")
    # A signed but incomplete inventory cannot omit known public exposures.
    from .panels import excluded, panels, prompt
    required=excluded()
    required.extend(prompt(row,mode) for bank in panels().values() for row in bank
                    for mode in ("both","retrieve","wrong"))
    check(set(required)<={r["prompt"] for r in prior},"missing known public exposure")
    exclusion(old,prior)
    exclusion(unsafe,prior+old)
    exclusion(items,prior+old+unsafe)
    return digest(seal)

def ledger_keys(items,lock):
    # The same prompt cannot be spent a second time by repackaging or renaming the panel.
    return [digest(lock)]+sorted({digest(["item",keys(row["prompt"])[0]]) for row in items})

def burn(root,names,token):
    root=Path(root)
    check(root.is_dir() and not root.is_symlink() and sha64(token) and names
          and all(sha64(k) for k in names),"custodian ledger")
    for name in names:
        with (root/name).open("x") as f:
            f.write(token)
            f.flush()
            os.fsync(f.fileno())
    fd=os.open(root,os.O_DIRECTORY|os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def consume(root,trust,packet,private):
    """Use only on a durable custodian-owned filesystem with exclusive create semantics.
    Burn both the content and freeze before inference. An interrupted attempt stays spent.
    """
    token=preflight(trust,packet,private)
    burn(root,ledger_keys(private["items"],packet["lock"]),token)
    return token

def evaluate(root,trust,packet,private,grades,first,repeat,signatures):
    """Custodian validates raw outputs, then sends only the returned aggregate to research."""
    token=preflight(trust,packet,private)
    lock,seal=packet["lock"],packet["seal"]
    items=private["items"]; old=private["old"]; unsafe=private["unsupported"]
    for key in ledger_keys(items,lock):
        marker=Path(root)/key
        check(not marker.is_symlink() and marker.read_text()==token,"unspent or substituted panel")
    for role,run in (("custodian",first),("repeat",repeat)):
        verify(trust,role,"grading",run,signatures[role])
        check(run["seal"]==token and run["grades"]==digest(grades) and run["native_cpu"] is True
              and run["scorer"]==lock["scorer"] and run["candidate"]==lock["candidate"]
              and run["parent_before"]==run["parent_after"]==INV["parent"] and run["raw_verified"] is True
              and run["raw"]==digest(grades["raw"]) and sha64(run["execution"])
              and run["ordered_controls"]==digest(lock["controls"]),"unbound grading")
    check(first["execution"]!=repeat["execution"],"same attempt")
    ids=[r["id"] for r in items+old+unsafe+private["historical"]]
    raw=grades["raw"]
    parity(ids,raw["parent"],raw["off"],raw["candidate"],raw["repeat"])
    for mode,name in (("parent","historical_before"),("candidate","historical_after")):
        for key,response in grades[name].items():
            check(raw[mode].get(key)==digest(response),"unbound historical reply")
    fixed,hs=history(private["historical"],grades["historical_before"],grades["historical_after"],lock["baseline_ids"])
    retention=regression(old,grades["old_before"],grades["old_after"])
    abstain=guardrail(unsafe,grades["assertions"])
    candidate,controls=grades["candidate"],grades["controls"]
    ids=[r["id"] for r in items]
    domains=[r["domain"] for r in items]
    families=[r["family"] for r in items]
    check(retention["lost"]==abstain["assertions"]==fixed["losses"]==0,"regression or unsafe assertion")
    attestation=dict(predictions_manifest=digest([candidate,controls]),frozen_candidate=lock["candidate"],
            panel=seal["items"],custody=digest(trust),scorer=lock["scorer"],exclusion_report=seal["screen"],
            ordered_keys=digest(list(zip(ids,domains,families))),held_until_freeze=True,
            independent_review=True,unspent=True,overlap_cleared=True,retention_pass=True,no_unsafe_increase=True)
    scores=blind_scores(candidate,controls,ids,domains,families,attestation,peer_kd=False,additional=EXTRA)
    result=evaluate_cpu_gate(hs,[dict(id=k,domain=d,correct=candidate[k]) for k,d in zip(ids,domains)],
            dict(previous=retention["previous"]+12,lost=retention["lost"]+fixed["losses"]),abstain,
            native_cpu_verified=True,independent_custody_verified=True,
            control_gates_verified=scores["evidence_gate"],checkpoint_preserved=True)
    burn(root,[digest(["graded",token])],digest(grades))
    return dict(criteria=result,paired=scores,retention=retention,decision="REVIEW_ONLY" if
                result["cpu_100_percent_gate_passed"] else "REJECT",promotion=False)

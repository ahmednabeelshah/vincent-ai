"""Reviewed private jobs only. Never issues a lease, submits work or changes a grant.

The authenticated coordinator owns an immutable, ACL-protected, read-only
admission record on the approved private volume. It must independently check
signatures, provider cost, exclusivity, expiry and custodian identity before
placing the record. This reader enforces bindings, not external authentication.
"""
import copy
import json
import re
import time
import torch

from bridge.private_v9b_bundle import MANIFEST, sha
from experiments.v9b_engine.resources import require
from experiments.v9b_engine.workload import digest
from experiments.v9b_round5.scope import require_fixture_scope
from . import training, evaluation
from .data import prepare_private
from .lineage import HASH, ROOT, Lineage
from .private import VOLUME

CPU = "research-cpu-v1"
SCOPE = ("free_only_verified","both_registries_idle_at_admission","private_acl_verified",
         "single_writer_lease","durable_volume_verified","storage_budget_verified",
         "owner_reviewed","signature_verified","ci_verified","no_duplicate")


def _read(path, size):
    require_fixture_scope(False)
    require(path.resolve()==path and path.is_file() and 0<path.stat().st_size<=size,
            "missing or unsafe private input")
    with path.open("rb") as f:
        raw = f.read(size+1)
    require(len(raw)<=size, "metadata bound")
    return json.loads(raw)


def validate_grant(doc, name, entry, now):
    require(doc["workload_id"]==CPU and doc["entry"]==entry and doc["purpose"]==name and
            doc["parent"]==MANIFEST and HASH.fullmatch(doc["provider_receipt"]) and
            re.fullmatch("[a-f0-9]{40}",doc["commit"]) and type(doc["ci_run"]) is int and
            doc["ci_run"]>0 and type(doc["contracts_run"]) is int and doc["contracts_run"]>0
            and doc["ci_run"]!=doc["contracts_run"] and
            all(doc[k] is True for k in SCOPE) and
            type(doc["issued"]) is int and type(doc["expires"]) is int and
            doc["issued"]<=now<doc["expires"]<=doc["issued"]+3600,"invalid admission")
    return doc


def admission(root, name):
    require_fixture_scope(False)
    require(name in ("pilot","historical","independent"),"unknown notebook")
    entry = sha(root/"notebooks/research"/("cpu_r6_"+name+".py"))
    path = VOLUME/"round6_admissions"/(entry+".json")
    def check():
        return validate_grant(_read(path,2*1024**2),name,entry,time.time())
    grant = check()
    def lease(folder):
        return folder.parent==ROOT and check()==grant
    return grant, lease


def pilot(volume,root,model,tok,guard):
    require_fixture_scope(False)
    grant,lease = admission(root,"pilot")
    require(volume==VOLUME and grant["data_reviewed"] is True and
            grant["semantic_screen_reviewed"] is True and grant["parity_reviewed"] is True,
            "scientific prerequisites")
    # One pre-reviewed arm, one seed and one stage per source. The authenticated
    # coordinator binds the request and prior head to this notebook before use.
    plan = grant["plan"]
    require(set(plan)=={"arm","seed","target","expected","batch","history","policy"} and
            HASH.fullmatch(plan["expected"]) and grant["plan_digest"]==digest(plan),
            "unregistered plan")
    cur,audit = prepare_private(volume,tok,guard)
    require(cur.fingerprint()==grant["curriculum_sha256"] and audit["external_rows"]==0,
            "curriculum changed")
    outcome = training.run_stage(model,tok,cur,guard,lease,**plan)
    # Private records can be reconstituted by the coordinator from the final
    # committed generation. The notebook exposes only the aggregate summaries.
    outcome.pop("record",None)
    return outcome


def historical(volume,root,model,tok,guard):
    require_fixture_scope(False)
    grant,lease = admission(root,"historical")
    lock = grant["lock"]
    evaluation._custodian().validate_lock(lock)
    require(volume==VOLUME and lock["tokenizer"]==tok.sha256() and
            grant["frozen_before_evaluation"] is True,"candidate not frozen")
    config = grant["config"]
    require(config["protocol"]["parent"]==MANIFEST and
            config["protocol"]["tokenizer"]==tok.sha256(), "wrong model")
    candidate = copy.deepcopy(model,{id(b):b for b in model.buffers()})
    opt = torch.optim.AdamW(candidate.parameters(),lr=1e-5,foreach=False,fused=False)
    with Lineage(ROOT/digest(config),MANIFEST,config,lease=lease) as log:
        head=log.restore(candidate,opt,expected_sha256=lock["candidate"])
        require(head and not head["progress"]["rejected"] and
                head["step"] in training.STAGES and str(head["step"]) in head["progress"]["curve"],
                "terminal stage required")
    del opt
    return evaluation.historical(volume,model,candidate,tok,lock,guard)


def independent(volume,root,model,tok,guard):
    require_fixture_scope(False)
    grant,_ = admission(root,"independent")
    require(volume==VOLUME and all(grant[k] is True for k in (
        "independent_evaluator","one_use_recorded","verified_repeat","historical_passed")),
        "custodian only")
    # Read only an already evaluated bundle. Never create queries from this code.
    key = grant["private_bundle_digest"]
    require(HASH.fullmatch(key), "bundle identity")
    bundle = _read(volume/"round6_custodian"/(key+".json"), 96*1024**2)
    guard()
    require(digest(bundle)==key and bundle["lock"]==grant["lock"] and
            bundle["lock"]["tokenizer"]==tok.sha256(),"frozen bundle drift")
    return evaluation.independent(bundle)


def diagnostic(volume,root,model,tok,guard):
    require_fixture_scope(False)
    cur,audit = prepare_private(volume,tok,guard)
    result = evaluation.diagnose(model,tok,cur,guard)
    # The integration coordinator owns the additional 27 decoder cases.
    # Carry over only the complementary derivative measurements here.
    from .interference import inspect_pair
    from experiments.v9b_engine.resources import available_memory, MIB
    require(available_memory() >= 3200*MIB, "gradient headroom")
    result["gradients"] = [inspect_pair(model,*cur.sample(13,i,adaptive=False),guard)
                           for i in (0,5)]
    result.update(audit=audit,curriculum_sha256=cur.fingerprint())
    return result

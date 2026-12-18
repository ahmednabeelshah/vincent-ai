"""Offline private scientific-verifier service; no provider, candidate or LLM API.

The research principal must not be able to read/write the verifier root, keys,
sealed plans, or evaluation results. Authority keys belong to TWO independent
data/execution approvers: the protected verifier only imports signed evidence.
No signing endpoint or automatic model promotion is provided.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import stat

from vincent.vri.acceptance import AcceptanceLedger, ARMS, CONTROLS, check, digest, sha, validate_plan

SCHEMA = "vincent-private-verifier/1"
MAX_DOCUMENT = 128 * 1024**2


def key_auth(key, role, payload, signature):
    """Authenticate origin; not a substitute for independent human/provider audit."""
    check(role in ("data", "execution") and len(key) == 32, "authority")
    mac = hmac.new(key, (SCHEMA + ":" + role + ":" + digest(payload)).encode(),
                   hashlib.sha256).hexdigest()
    check(isinstance(signature, str) and hmac.compare_digest(mac, signature),
          "invalid authority signature")


def envelope(doc, key, role):
    check(isinstance(doc, dict) and set(doc) == {"payload", "signature"}, "authority envelope")
    key_auth(key, role, doc["payload"], doc["signature"])
    return doc["payload"]


def verify_data(plan, proof):
    validate_plan(plan)
    check(plan["scope"] == "private_actual", "private actual plans only")
    check(proof.get("schema") == SCHEMA and proof.get("plan_id") == digest(plan)
          and proof.get("parser") == plan["parser"], "data audit binding")
    check(all(sha(proof.get(k)) for k in ("rights_receipt", "provenance_receipt",
                 "semantic_split_receipt", "panel_generation_receipt", "parser_source_receipt")),
          "missing independent data review receipts")
    check(all(proof.get(k) is True for k in ("rights_verified", "independence_verified",
          "sealed_panels_verified", "prior_semantics_verified", "parser_verified")),
          "data audit incomplete")
    expected = proof["expected"]
    item_ids = {i for w in plan["waves"] for block in w
                for i in list(block["items"]) + block["retention"]}
    check(isinstance(expected, dict) and set(expected) == item_ids, "expected answers mismatch")
    check(all(isinstance(v, str) and 0 < len(v.encode()) <= 4096 for v in expected.values()),
          "invalid fixed-parser answer")
    return expected


def power_envelope(plan, proof, alpha):
    """Conservative preregistered planning bound under explicit effect assumptions.

    The existing sign-test and paired Hoeffding acceptance gates are untouched.
    Bound type-II errors by a union bound over ten comparisons and both
    statistical conditions. This is planning, not measured power: independence,
    true effect and minimum non-tie/win rate must be independently justified.
    """
    design = proof.get("power_design", {})
    effect, win, nontie = (design.get(k, 0) for k in
                           ("effect", "win_rate", "minimum_nontie_fraction"))
    check(all(type(x) in (int, float) and math.isfinite(x) for x in (effect,win,nontie))
          and plan["min_effect"] < effect <= 1 and .5 < win <= 1 and 0 < nontie <= 1
          and sha(design.get("justification_receipt")), "missing independent power design assumptions")
    tests = 2 * len(CONTROLS)
    local_alpha = alpha / tests
    beta = .20 / (tests * 2)
    mean_n = math.ceil(max(
        ((math.sqrt(2*math.log(1/local_alpha))+math.sqrt(2*math.log(1/beta)))/effect)**2,
        2*math.log(1/beta)/(effect-plan["min_effect"])**2))
    sign_n = math.ceil(((math.sqrt(math.log(1/local_alpha)/2)+
                         math.sqrt(math.log(1/beta)/2))/(win-.5))**2)
    needed = max(mean_n + 1, math.ceil((sign_n + 1)/nontie), plan["minimum_seed_blocks"])
    check(all(len(w) >= needed for w in plan["waves"]), "underpowered independent seed-block design")
    return {"required_blocks_per_wave":needed,"planned_effect":effect,
            "planned_win_rate":win,"minimum_joint_power_bound":.8,
            "assumption_not_evidence":True}


def build_receipt(plan, data_proof, execution):
    """Grade independently parsed outputs, never accept caller-provided verdicts.

    The execution authority independently retrieves registered provider results
    and verifies the frozen parser was executed on actual generated answers.
    It binds the full observation payload, not only a completion flag. The
    verifier must not substitute a different parser or open sealed answers to
    candidate authors. Null parsed results are incorrect by construction.
    """
    expected = verify_data(plan, data_proof)
    check(execution.get("schema") == SCHEMA and execution.get("plan_id") == digest(plan)
          and execution.get("data_proof") == digest(data_proof)
          and execution.get("source") == plan["source"] and execution.get("admission") == plan["admission"]
          and execution.get("parser") == plan["parser"], "execution audit binding")
    check(all(sha(execution.get(k)) for k in ("provider_inventory_receipt", "execution_review_receipt",
          "resource_receipt", "custody_receipt", "continuation_receipt", "parser_execution_receipt")),
          "missing independent execution receipts")
    flags = ("execution_verified", "free_cpu_only", "parent_unchanged",
             "no_external_llm", "exact_restore", "parser_execution_verified",
             "private_actual_verified", "source_review_verified", "provider_registry_verified")
    check(all(execution.get(k) is True for k in flags), "execution audit incomplete")
    native = execution.get("native_parent")
    check(native == dict(state=plan["parent"], coefficients=617426443, banks=27, blocks=56),
          "wrong native parent")
    runs = execution["provider_runs"]
    check(isinstance(runs, dict) and len(runs) > 0 and all(isinstance(k, str) and k.isascii()
          and k.isdecimal() and 0 < int(k) < 2**53 and sha(v) for k,v in runs.items()),
          "missing immutable provider run receipts")
    used_runs = set()
    receipt = dict(plan_id=digest(plan), scope=plan["scope"], source=plan["source"],
         admission=plan["admission"], data_verified=True,
         run_id=execution["coordinator_run"], waves=[],
         **{k: execution[k] for k in flags[:5]})
    check(receipt["run_id"] in runs, "unregistered coordinator")
    check(len(execution["waves"]) == len(plan["waves"]), "wave substitution")
    for planned, observed in zip(plan["waves"], execution["waves"]):
        check(len(planned) == len(observed), "block substitution")
        wave = []
        for block, ev in zip(planned, observed):
            check(ev["seed"] == block["seed"] and ev["panel"] == block["panel"], "panel substitution")
            check(set(ev["arms"]) == set(ARMS), "arm substitution")
            scored = {}
            for name, arm in ev["arms"].items():
                check(set(arm) == {"state", "stable", "replayed", "metrics", "parsed_generated",
                       "parsed_retained", "run_id", "raw_outputs_receipt"}, "observation schema")
                check(arm["run_id"] in runs and sha(arm["raw_outputs_receipt"]),
                      "unbound raw provider output")
                used_runs.add(arm["run_id"])
                check(arm["state"] == block["states"][name], "state substitution")
                def grades(values, ids):
                    check(isinstance(values, dict) and set(values) == set(ids), "parsed item substitution")
                    check(all(v is None or isinstance(v, str) and len(v.encode()) <= 4096
                              for v in values.values()), "invalid parser result")
                    return {i: values[i] == expected[i] for i in ids}
                scored[name] = dict(state=arm["state"], stable=arm["stable"], replayed=arm["replayed"],
                    metrics=arm["metrics"], generated=grades(arm["parsed_generated"], block["items"]),
                    retained=grades(arm["parsed_retained"], block["retention"]))
            wave.append(dict(seed=block["seed"], panel=block["panel"], arms=scored))
        receipt["waves"].append(wave)
    check(used_runs | {receipt["run_id"]} == set(runs), "unused or omitted provider inventory")
    # Bind signed upstream evidence into the immutable signed ledger receipt.
    receipt["data_proof_digest"] = digest(data_proof)
    receipt["execution_proof_digest"] = digest(execution)
    return receipt


def private_root(path):
    check(os.name == "posix" and os.environ.get("GITHUB_ACTIONS") != "true"
          and os.environ.get("VINCENT_CPU_PROFILE") != "github-public", "private service only")
    p = Path(path)
    check(p.is_absolute() and p.resolve() == p, "canonical private root")
    st = p.stat()
    check(stat.S_ISDIR(st.st_mode) and st.st_uid == os.geteuid() and not st.st_mode & 0o077,
          "verifier-only directory required")
    return p


def read_private(path, limit=MAX_DOCUMENT):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        check(stat.S_ISREG(st.st_mode) and st.st_uid == os.geteuid() and not st.st_mode & 0o077
              and st.st_size <= limit and st.st_nlink == 1, "unsafe private evidence file")
        raw = f.read(limit+1)
        check(len(raw) == st.st_size, "private file changed")
        return raw


def run(root, action, plan_id):
    """One invocation per private, owner-reviewed action. No revealing feedback."""
    check(sha(plan_id), "plan ID")
    root = private_root(root)
    old_umask = os.umask(0o077)
    try:
        keys = {name: read_private(root / (name + ".key"), 32)
                for name in ("data", "execution", "ledger")}
        check(all(len(k) == 32 for k in keys.values()) and len(set(keys.values())) == 3,
              "separate trust material required")
        policy = json.loads(read_private(root / "policy.json"))
        check(set(policy) == {"total_cpu_seconds", "total_tokens", "max_attempts"}, "bounded policy")
        plan = json.loads(read_private(root / (plan_id + ".plan.json")))
        check(digest(plan) == plan_id, "plan ID mismatch")
        data = envelope(json.loads(read_private(root / (plan_id + ".data.json"))), keys["data"], "data")
        verify_data(plan, data)
        db = root / "acceptance.sqlite"
        for p in (db, *(root / ("acceptance.sqlite" + x) for x in ("-wal","-shm","-journal"))):
            if p.exists() or p.is_symlink():
                st = p.lstat()
                check(stat.S_ISREG(st.st_mode) and st.st_uid == os.geteuid()
                      and not st.st_mode & 0o077 and st.st_nlink == 1, "unsafe ledger")
        ledger = AcceptanceLedger(db, verifier_key=keys["ledger"], **policy)
        try:
            if action == "reserve":
                ledger.reserve(plan, admission_check=lambda alpha: power_envelope(plan, data, alpha))
            elif action == "finalize":
                execution = envelope(json.loads(read_private(root / (plan_id + ".execution.json"))),
                                     keys["execution"], "execution")
                r = build_receipt(plan, data, execution)
                sig = hmac.new(keys["ledger"], digest(r).encode(), hashlib.sha256).hexdigest()
                ledger.complete(r, sig)
            else:
                raise ValueError("invalid action")
        finally:
            ledger.close()
    finally:
        os.umask(old_umask)
    # Only return an acknowledgement; detailed results and negative findings
    # are retained in PRIVATE verifier custody, not research-controller feedback.
    return {"schema": SCHEMA, "plan_id": plan_id, "action": action, "recorded": True,
            "automatic_promotion": False, "feedback_to_development": False}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=("reserve", "finalize"))
    p.add_argument("plan_id")
    a = p.parse_args()
    try:
        print(json.dumps(run(a.root, a.action, a.plan_id), sort_keys=True))
    except Exception:
        # Don't print panel contents, private paths, or exception arguments.
        raise SystemExit("private verifier HOLD; inspect restricted evidence")


if __name__ == "__main__":
    main()

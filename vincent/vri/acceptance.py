"""Independent, one-use acceptance service. No access from the exploratory VRI loop.

Run only in a separately admitted verifier process. The signer/ledger is not
shared with candidate authors. Public tests use fixtures; they cannot qualify
actual Vincent. HMAC authenticates trusted private verifier receipts, not the
truth of caller-supplied measurements. The verifier must verify provider results,
lineage, data rights, source, numerical parity and execution admission first.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
import sqlite3
from pathlib import Path

SCHEMA = "vincent-integrated-acceptance/1"
CONTROLS = ("parent", "conventional", "matched", "fixed", "random")
ARMS = ("candidate",) + CONTROLS
HEX = re.compile(r"[0-9a-f]{64}")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(x):
    return isinstance(x, str) and HEX.fullmatch(x) is not None


def positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def exact_sign_p(deltas):
    """One-sided exact sign test over independent training-seed/panel blocks."""
    n = sum(d != 0 for d in deltas)
    wins = sum(d > 0 for d in deltas)
    return sum(math.comb(n, i) for i in range(wins, n+1)) / (2**n)


def lower_bound(deltas, alpha):
    """Distribution-free one-sided paired mean CI for independent [-1,1] blocks."""
    return max(-1., sum(deltas)/len(deltas) - math.sqrt(2*math.log(1/alpha)/len(deltas)))


def validate_plan(plan):
    check(plan.get("schema") == SCHEMA, "plan schema")
    check(plan.get("mode") in ("assisted", "autonomous", "adaptive"), "mode")
    check(plan.get("scope") in ("public_fixture", "private_actual"), "scope")
    check(all(sha(plan.get(k)) for k in ("parent", "source", "candidate", "parser",
                                          "train", "development", "calibration",
                                          "admission")), "missing immutable source/data bindings")
    check(len({plan[k] for k in ("train", "development", "calibration")}) == 3, "split reuse")
    prior = plan["prior_semantics"]
    check(isinstance(prior, list) and len(prior)==len(set(prior)) and all(sha(i) for i in prior)
          and len(prior)>0, "missing or duplicate prior semantic inventory")
    caps = plan["budget"]
    check(set(caps)=={"cpu_seconds", "tokens", "peak_rss", "scratch_bytes"}
          and all(positive(v) for v in caps.values()), "resource limits")
    check(type(plan.get("minimum_family")) is int and plan["minimum_family"] >= 25, "family sample size")
    check(type(plan.get("minimum_seed_blocks")) is int and plan["minimum_seed_blocks"] >= 12, "seed power")
    check(0.05 <= plan.get("min_effect",0) <= 1, "effect-size floor")
    check(len(plan["waves"]) == 2, "two fresh confirmations required")
    seeds, panels, items = set(), set(), set(prior)
    for wave in plan["waves"]:
        check(len(wave)>=plan["minimum_seed_blocks"], "too few independent seed blocks")
        for block in wave:
            check(type(block["seed"]) is int and block["seed"] not in seeds, "reused seed")
            seeds.add(block["seed"])
            check(sha(block["panel"]) and block["panel"] not in panels, "reused panel")
            panels.add(block["panel"])
            check(set(block["states"])==set(ARMS) and all(sha(v) for v in block["states"].values())
                  and block["states"]["parent"]==plan["parent"], "unfrozen arm")
            families = block["items"]
            check(isinstance(families, dict) and bool(families) and "ood" in families.values()
                  and "composition" in families.values() and "counterfactual" in families.values(),
                  "missing generalization families")
            check(len(set(block["retention"]))==len(block["retention"]) and len(block["retention"])>=25,
                  "retention sample")
            for f in set(families.values()):
                check(sum(v==f for v in families.values())>=plan["minimum_family"], "family underpowered")
            for item in list(families)+block["retention"]:
                check(sha(item) and item not in items, "semantic contamination or reuse")
                items.add(item)
    return panels, items-set(prior)


class AcceptanceLedger:
    """Transactional reservation and append-only final outcomes; no rollback of spent alpha.

    Store in PRIVATE verifier custody. A crash after reservation burns the panel
    and its alpha. An authenticated terminal receipt can be recovered exactly
    once; a new run cannot reuse those examples or the same candidate commitment.
    """
    def __init__(self, path: Path, *, total_cpu_seconds: float, total_tokens: int,
                 max_attempts: int, verifier_key: bytes):
        check(positive(total_cpu_seconds) and positive(total_tokens)
              and type(max_attempts) is int and max_attempts>0, "session budget")
        check(isinstance(verifier_key, bytes) and len(verifier_key)>=32, "independent key required")
        self.key = verifier_key
        self.db = sqlite3.connect(path, timeout=30, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS policy (id INTEGER PRIMARY KEY CHECK(id=1), body TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS trials (idx INTEGER PRIMARY KEY, plan_id TEXT UNIQUE NOT NULL,
          candidate TEXT UNIQUE NOT NULL, body TEXT NOT NULL, cpu REAL NOT NULL, tokens INTEGER NOT NULL,
          result TEXT, receipt_id TEXT UNIQUE);
        CREATE TABLE IF NOT EXISTS used (kind TEXT NOT NULL, id TEXT NOT NULL, PRIMARY KEY(kind,id));
        """)
        body=json.dumps([total_cpu_seconds,total_tokens,max_attempts,digest(verifier_key.hex())])
        self.db.execute("INSERT OR IGNORE INTO policy VALUES(1,?)",(body,))
        check(self.db.execute("SELECT body FROM policy WHERE id=1").fetchone()[0]==body, "immutable policy")
        self.cpu,self.tokens,self.max_attempts=total_cpu_seconds,total_tokens,max_attempts

    def reserve(self, plan, *, admission_check=None):
        panels, items = validate_plan(plan)
        plan_id=digest(plan)
        self.db.execute("BEGIN IMMEDIATE")
        try:
            count,cpu,tokens=self.db.execute("SELECT count(*),coalesce(sum(cpu),0),coalesce(sum(tokens),0) FROM trials").fetchone()
            check(count<self.max_attempts and cpu+plan["budget"]["cpu_seconds"]<=self.cpu
                  and tokens+plan["budget"]["tokens"]<=self.tokens, "session resource admission denied")
            idx=count+1
            # The independent private verifier may require a preregistered
            # conservative power design under the exact adaptive alpha.
            if admission_check is not None:
                admission_check(0.05/(idx*(idx+1)))
            self.db.execute("INSERT INTO trials(idx,plan_id,candidate,body,cpu,tokens) VALUES(?,?,?,?,?,?)",
                (idx,plan_id,plan["candidate"],json.dumps(plan,sort_keys=True),plan["budget"]["cpu_seconds"],plan["budget"]["tokens"]))
            for i in items:
                check(not self.db.execute("SELECT 1 FROM used WHERE kind='prior' AND id=?",(i,)).fetchone(), "historical development contamination")
            self.db.executemany("INSERT INTO used VALUES(?,?)",[("panel",p) for p in panels]+[("semantic",i) for i in items])
            # Also prevent using old acceptance items as subsequent development/training.
            for i in plan["prior_semantics"]:
                check(not self.db.execute("SELECT 1 FROM used WHERE kind='semantic' AND id=?",(i,)).fetchone(),
                    "acceptance item entered development")
            self.db.executemany("INSERT OR IGNORE INTO used VALUES(?,?)", [("prior",i) for i in plan["prior_semantics"]])
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        return {"plan_id":plan_id,"attempt":idx,"alpha":0.05/(idx*(idx+1)),
                "no_automatic_promotion":True}

    def complete(self, receipt, signature):
        check(isinstance(signature,str) and hmac.compare_digest(signature,
            hmac.new(self.key,digest(receipt).encode(),hashlib.sha256).hexdigest()), "invalid independent verifier signature")
        pid=receipt["plan_id"]
        self.db.execute("BEGIN IMMEDIATE")
        try:
            row=self.db.execute("SELECT idx,body,result,receipt_id FROM trials WHERE plan_id=?",(pid,)).fetchone()
            check(row is not None, "not preregistered")
            idx,body,previous,prior_receipt=row
            rid=digest(receipt)
            if previous is not None:
                check(prior_receipt==rid,"immutable terminal receipt")
                self.db.execute("COMMIT")
                return json.loads(previous)
            result=qualify(json.loads(body),receipt,0.05/(idx*(idx+1)))
            self.db.execute("UPDATE trials SET result=?,receipt_id=? WHERE plan_id=?",
                (json.dumps(result,sort_keys=True),rid,pid))
            self.db.execute("COMMIT")
            return result
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def close(self):
        self.db.close()


def qualify(plan, receipt, alpha):
    """Internal paired qualification. Only AcceptanceLedger authenticates receipts."""
    check(receipt["plan_id"]==digest(plan) and receipt["scope"]==plan["scope"],"receipt identity")
    check(receipt["admission"]==plan["admission"] and receipt["source"]==plan["source"],"execution provenance")
    check(receipt.get("execution_verified") is True and receipt.get("data_verified") is True
          and receipt.get("free_cpu_only") is True and receipt.get("parent_unchanged") is True
          and receipt.get("no_external_llm") is True and receipt.get("exact_restore") is True,
          "unverified execution")
    check(isinstance(receipt.get("run_id"),str) and bool(receipt["run_id"]), "provider run ID")
    reasons=[]; comparisons=[]; cpu=0.;tokens=0
    check(len(receipt["waves"])==2,"missing confirmation")
    for wave_id,(planned, observed) in enumerate(zip(plan["waves"],receipt["waves"])):
        check(len(planned)==len(observed),"missing seed result")
        deltas={c:[] for c in CONTROLS}
        for block, evidence in zip(planned,observed):
            check((block["seed"],block["panel"])==(evidence["seed"],evidence["panel"]), "seed or panel substitution")
            arms=evidence["arms"]
            check(set(arms)==set(ARMS),"missing control")
            for name,arm in arms.items():
                check(arm["state"]==block["states"][name] and arm["stable"] is True
                      and arm["replayed"] is True,"state/reproducibility failure")
                check(set(arm["generated"])==set(block["items"]) and set(arm["retained"])==set(block["retention"])
                      and all(type(x) is bool for x in list(arm["generated"].values())+list(arm["retained"].values())),
                      "paired item mismatch")
                m=arm["metrics"]
                check(all(type(m[k]) is int and m[k]>=0 for k in ("tokens","updates","parameters","active","peak_rss","scratch_bytes"))
                      and all(positive(m[k]) for k in ("cpu_seconds","inference_seconds"))
                      and m["parameters"]>0 and 0<=m["active"]<=m["parameters"],"invalid accounting")
                check(m["peak_rss"]<=plan["budget"]["peak_rss"] and m["scratch_bytes"]<=plan["budget"]["scratch_bytes"],
                      "RAM/scratch admission violated")
                check((name=="parent" and m["updates"]==m["tokens"]==0) or
                      (name!="parent" and min(m["updates"],m["tokens"],m["active"])>0), "invalid training accounting")
                cpu+=m["cpu_seconds"];tokens+=m["tokens"]
            a=arms["candidate"]
            for c in CONTROLS:
                b=arms[c];ma=a["metrics"];mb=b["metrics"]
                if c!="parent":
                    if (ma["tokens"],ma["updates"])!=(mb["tokens"],mb["updates"]):
                        reasons.append("unmatched_training")
                    if abs(ma["cpu_seconds"]-mb["cpu_seconds"])>0.10*mb["cpu_seconds"]:
                        reasons.append("unmatched_cpu")
                if c in ("matched","fixed","random"):
                    if any(abs(ma[k]-mb[k])>0.05*mb[k] for k in ("parameters","active")):
                        reasons.append("unmatched_parameters")
                if any(ok and not a["retained"][i] for i,ok in b["retained"].items()):
                    reasons.append("retention_regression")
                d=sum(int(a["generated"][i])-int(b["generated"][i]) for i in block["items"])/len(block["items"])
                deltas[c].append(d)
                for family in set(block["items"].values()):
                    if sum(int(a["generated"][i])-int(b["generated"][i]) for i,f in block["items"].items() if f==family)<0:
                        reasons.append("family_regression")
        # Bonferroni across all five controls and both independent waves, and
        # summable alpha spending across adaptive attempts. No item pseudo-replication.
        local_alpha=alpha/(2*len(CONTROLS))
        for c,ds in deltas.items():
            mean=sum(ds)/len(ds);p=exact_sign_p(ds);lb=lower_bound(ds,local_alpha)
            if mean<plan["min_effect"] or p>local_alpha or lb<=0:
                reasons.append("insufficient_effect_or_uncertainty")
            comparisons.append(dict(wave=wave_id,control=c,seed_blocks=len(ds),effect=mean,
                paired_lower=lb,sign_p=p,alpha=local_alpha))
    check(cpu<=plan["budget"]["cpu_seconds"] and tokens<=plan["budget"]["tokens"],"aggregate budget violation")
    status="rejected" if reasons else ("scientifically_qualified" if plan["scope"]=="private_actual" else "review_ready_fixture")
    return dict(schema=SCHEMA,status=status,scope=plan["scope"],plan_id=digest(plan),
        reasons=sorted(set(reasons)),comparisons=comparisons,actual_model=plan["scope"]=="private_actual",
        cpu_seconds=cpu,tokens=tokens,automatic_promotion=False,
        feedback_to_development=False,requires_independent_review=True)

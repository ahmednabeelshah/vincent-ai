"""Bounded native residual-search supervisor, development data only.

A service may call tick repeatedly. Each tick restores a disposable engine
from its verified parent, carries out at most one train update, and atomically
commits a locally durable cursor/checkpoint. It never opens acceptance data,
publishes weights, creates credentials, or promotes a model. The caller must
use an independently admitted parent factory, data, free CPU and POSIX disk.
"""
from __future__ import annotations

import fcntl
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile
import uuid

import numpy as np
import torch

from experiments.vincent_b.stream import check
from .scoped_snapshot import baseline, canonical, restore, save, sha
from .growth_controller import evaluate_growth

PARTS = ("train", "dev", "retention")


def bind_plan(cohorts, *, parent, source, tokenizer, seed, arms, steps,
              max_ticks, max_bytes, context, vocab, eos, generation_limit):
    """Freeze a reviewed menu, budgets and disjoint tokenized cohorts.
    IDs and semantic keys are externally supplied; equality checks do not rule
    out paraphrases or historical leakage. No scientific acceptance here.
    """
    check(all(isinstance(v,str) and re.fullmatch("[0-9a-f]{64}",v)
              for v in (parent,source,tokenizer)), "pinned source/parent/tokenizer")
    check(type(seed) is int and 0<=seed<2**32 and type(context) is int
          and 2<=context<=512 and type(vocab) is int and 2<=vocab<=2**20,
          "native config")
    check(type(eos) is int and 0<=eos<vocab and type(generation_limit) is int
          and 1<=generation_limit<context,"fixed generation contract")
    check(type(steps) is int and 1<=steps<=64 and 2<=len(arms)<=8
          and type(max_ticks) is int and len(arms)*(steps+1)<=max_ticks<=1024
          and type(max_bytes) is int and 0<max_bytes<=2**30,"explicit finite budgets")
    checked=[]
    for arm in arms:
        rank,lr=arm["rank"],arm["lr"]
        check(set(arm)=={"rank","lr"} and type(rank) is int and 1<=rank<=64
              and type(lr) in (float,int) and math.isfinite(lr) and 0<lr<=.01,
              "reviewed operator menu")
        checked.append(dict(rank=rank,lr=float(lr)))
    check(len({sha(a) for a in checked})==len(checked),"duplicate arm")
    check(set(cohorts)==set(PARTS),"development splits only")
    ids=set(); semantics=set(); prompts=set(); inputs=set(); rows={}
    for part in PARTS:
        check(1<=len(cohorts[part])<=256,"bounded cohort")
        rows[part]=[]
        for r in cohorts[part]:
            check(set(r)=={"id","semantic","ids","labels"},"row schema")
            i,s,x,y=r["id"],r["semantic"],list(r["ids"]),list(r["labels"])
            check(all(isinstance(v,str) and 1<=len(v)<=512 for v in (i,s)),
                  "row identity")
            check(2<=len(x)==len(y)<=context and all(type(v) is int and 0<=v<vocab for v in x)
                  and all(type(v) is int and (v==-100 or v==w) for v,w in zip(y,x)),
                  "causal token labels")
            k=next((j for j,v in enumerate(y) if v!=-100),len(y))
            check(0<k<len(y) and all(v!=-100 for v in y[k:]),"masked prompt, nonempty target")
            check(k+generation_limit<=context and len(x)-k<=generation_limit
                  and x[-1]==eos and eos not in x[k:-1],"complete target and generation budget")
            p=sha(x[:k]); t=sha(x)
            check(i not in ids and s not in semantics and p not in prompts and t not in inputs,
                  "duplicate/leaked row")
            ids.add(i);semantics.add(s);prompts.add(p);inputs.add(t)
            rows[part].append(dict(id=i,semantic=s,ids=x,labels=y))
    return dict(schema="native-dev-research-1",parent=parent,source=source,
                tokenizer=tokenizer,seed=seed,arms=checked,steps=steps,
                max_ticks=max_ticks,max_bytes=max_bytes,context=context,vocab=vocab,
                eos=eos,generation_limit=generation_limit,
                data=sha(rows)),rows


def _atomic(path, doc):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        try:
            f.write(canonical(doc));f.flush();os.fsync(f.fileno())
            os.replace(tmp,path)
            fd=os.open(path.parent,os.O_DIRECTORY)
            try:os.fsync(fd)
            finally:os.close(fd)
        finally:
            tmp.unlink(missing_ok=True)


def _tensors(row):
    return (torch.tensor([row["ids"]],dtype=torch.long),
            torch.tensor([row["labels"]],dtype=torch.long))


@torch.no_grad()
def _measure(e, rows, guard, plan):
    e.model.eval()
    n=0; loss=0.; correct=0; exact=0
    for row in rows:
        guard()
        x,y=_tensors(row)
        q=e.model(x,labels=y)
        m=y[:,1:]!=-100
        count=int(m.sum())
        v=float(q["loss"])
        check(math.isfinite(v),"nonfinite development loss")
        loss+=v*count;n+=count
        correct+=int(((q["logits"][:,:-1].argmax(-1)==y[:,1:])&m).sum())
        k=next(i for i,v in enumerate(row["labels"]) if v!=-100)
        prefix=x[:,:k].clone()
        generated=[]
        for _ in range(plan["generation_limit"]):
            guard()
            token=int(e.model(prefix)["logits"][0,-1].argmax())
            generated.append(token)
            if token==plan["eos"]:break
            prefix=torch.cat([prefix,torch.tensor([[token]],dtype=torch.long)],dim=1)
        exact+=int(generated==row["ids"][k:])
    return dict(loss=loss/n,teacher_forced_accuracy=correct/n,tokens=n,
                generated_exact=exact/len(rows),questions=len(rows))


class NativeResearch:
    def __init__(self, root, plan, rows, factory, guard):
        self.root=Path(root)
        check(self.root.is_absolute() and self.root.is_dir() and
              self.root==self.root.resolve() and self.root.stat().st_uid==os.geteuid()
              and not self.root.stat().st_mode&0o077,"owner-only persistent POSIX root")
        # Revalidate on entry; not a trust boundary for source or dataset rights.
        p,r=bind_plan(rows,**{k:v for k,v in plan.items() if k not in ("schema","data")})
        check(p==plan,"plan/data drift")
        self.plan,self.rows,self.factory,self.guard=p,r,factory,guard
        self.pin=sha(p)
        self.journal=self.root/"journal.json"

    def _read(self):
        if self.journal.exists():
            check(self.journal.stat().st_size<=2**20,"journal size")
            j=json.loads(self.journal.read_text())
            check(j["plan"]==self.pin,"immutable campaign plan")
        else:
            j=dict(plan=self.pin,ticks=0,current=None,completed=[],status="READY",
                   promotion_allowed=False,scientific_admission=False)
        return j

    def _choose(self,j):
        done={v["arm"] for v in j["completed"]}
        rest=[i for i in range(len(self.plan["arms"])) if i not in done]
        if not rest:return None
        if not j["completed"]:return rest[0]
        # Diagnosis on development loss and retention only. Fixed first arm is
        # the trained control; never access independent acceptance outcomes.
        safe=[v for v in j["completed"] if v["retention_delta"]<=0.02
              and v["retention_after"]["generated_exact"]>=v["retention_before"]["generated_exact"]]
        best=min(safe,key=lambda v:(-v["dev_after"]["generated_exact"],v["dev_after"]["loss"])) if safe else j["completed"][0]
        b=self.plan["arms"][best["arm"]]
        def priority(i):
            a=self.plan["arms"][i]
            if best["dev_delta"]>=0 or not safe:
                return (abs(math.log(a["lr"]/b["lr"])), -a["rank"],i)
            return (abs(a["rank"]-b["rank"]),abs(math.log(a["lr"]/b["lr"])),i)
        return min(rest,key=priority)

    def propose_growth(self, evidence=None, *, verify_evidence=None, now=None):
        """Plan a larger, disposable confirmation arm after a completed campaign.

        This is deliberately not a submit or promotion API. The protected driver
        must independently review/admit the returned plan, allocate a fresh
        private root and obtain the existing execution lease before training.
        """
        with os.fdopen(os.open(self.root/"lock",os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600),"r+b") as lock:
            fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
            j=self._read()
            if j["status"]!="COMPLETE" or j["current"] is not None or len(j["completed"])!=len(self.plan["arms"]):
                return dict(status="HOLD",reason="CAMPAIGN_NOT_COMPLETE",execution_allowed=False,promotion_allowed=False)
            if {v["arm"] for v in j["completed"]}!=set(range(len(self.plan["arms"]))):
                return dict(status="HOLD",reason="CAMPAIGN_JOURNAL_MISMATCH",execution_allowed=False,promotion_allowed=False)
            decision=evaluate_growth(self.plan,evidence,verify_evidence=verify_evidence,now=now)
            if decision["status"]=="PROPOSE_GROWTH":
                kwargs={k:v for k,v in self.plan.items() if k not in ("schema","data")}
                kwargs.update(arms=decision["next_arms"],seed=decision["next_seed"])
                plan,_=bind_plan(self.rows,**kwargs)
                decision.update(next_plan=plan,next_plan_sha256=sha(plan))
            return decision

    def run(self, tickets, *, growth_evidence=None, verify_growth_evidence=None):
        """Run an explicitly bounded number of tickets; resume later on same root."""
        check(type(tickets) is int and 1<=tickets<=self.plan["max_ticks"],"invocation ticket budget")
        for _ in range(tickets):
            j=self.tick()
            if j["status"] in ("COMPLETE","BUDGET_STOP","INTEGRITY_STOP"):break
        if j["status"]=="COMPLETE":
            # Return the proposal in the result only; do not change a committed
            # journal or launch another run. Missing independent evidence HOLDs.
            j=dict(j,growth=self.propose_growth(growth_evidence,verify_evidence=verify_growth_evidence))
        return j

    def tick(self):
        """One resource-guarded ticket. An interrupted attempt burns a ticket.
        Orphan snapshots remain counted against the hard storage budget.
        """
        with os.fdopen(os.open(self.root/"lock",os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600),"r+b") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            j=self._read()
            if j["status"] in ("COMPLETE","BUDGET_STOP","INTEGRITY_STOP"):return j
            if j["ticks"]>=self.plan["max_ticks"]:
                j["status"]="BUDGET_STOP";_atomic(self.journal,j);return j
            self.guard()
            if j["current"] is None:
                arm=self._choose(j)
                if arm is None:
                    j["status"]="COMPLETE";_atomic(self.journal,j);return j
                j["current"]=dict(arm=arm,step=0,checkpoint=None)
            j["ticks"]+=1
            j["status"]="RUNNING"
            _atomic(self.journal,j) # reserve before any training or metrics
            c=j["current"]; a=self.plan["arms"][c["arm"]]
            arm_pin=sha([self.pin,c["arm"]])
            e=None
            try:
                self.guard()
                e=self.factory(a["lr"])
                check(e.opt.lr==a["lr"] and e.model.d_model>=a["rank"],"factory config")
                ref=baseline(e,self.plan["parent"])
                immutable=sha([ref["tensors"],{k:v for k,v in ref["graph"].items() if k!="lr"}])
                check(j.get("parent_reference",immutable)==immutable,"parent drift between arms")
                j["parent_reference"]=immutable
                random.seed(self.plan["seed"]);np.random.seed(self.plan["seed"]);torch.manual_seed(self.plan["seed"])
                e.expand(a["rank"])
                active=[n for n in e.opt.params if n.startswith("unified_residual_0.")]
                check(len(active)==2,"residual scope")
                e.switch("adaptive",active)
                if c["checkpoint"]:
                    z=c["checkpoint"]
                    check(re.fullmatch(r"[0-9a-f]{32}\.snapshot",z["file"]) is not None,"checkpoint basename")
                    cursor=restore(e,ref,self.plan["parent"],arm_pin,self.root/z["file"],z["sha256"],
                                   max_bytes=self.plan["max_bytes"])
                    check(cursor==c["step"]==e.steps,"committed cursor")
                if c["step"]==0:
                    c["dev_before"]=_measure(e,self.rows["dev"],self.guard,self.plan)
                    c["retention_before"]=_measure(e,self.rows["retention"],self.guard,self.plan)
                if c["step"]<self.plan["steps"]:
                    self.guard()
                    x,y=_tensors(self.rows["train"][c["step"]%len(self.rows["train"])])
                    r=e.update(lambda m:m(x,labels=y)["loss"],gradient_ram_bytes=2**20)
                    check(set(e.opt.count)==set(active),"unexpected training scope")
                    used=sum(p.stat().st_size for p in self.root.glob("*.snapshot"))
                    remaining=self.plan["max_bytes"]-used
                    check(remaining>0,"total snapshot budget")
                    file=uuid.uuid4().hex+".snapshot"
                    self.guard()
                    z=save(e,ref,self.plan["parent"],arm_pin,e.steps,self.root/file,
                           max_bytes=remaining)
                    c.update(step=e.steps,checkpoint=dict(z,file=file),last_train_loss=r["loss"])
                else:
                    self.guard()
                    dev=_measure(e,self.rows["dev"],self.guard,self.plan);ret=_measure(e,self.rows["retention"],self.guard,self.plan)
                    c.update(dev_after=dev,retention_after=ret,
                             dev_delta=dev["loss"]-c["dev_before"]["loss"],
                             retention_delta=ret["loss"]-c["retention_before"]["loss"])
                    j["completed"].append(c);j["current"]=None
                    if len(j["completed"])==len(self.plan["arms"]):j["status"]="COMPLETE"
                _atomic(self.journal,j)
                return j
            except Exception:
                # Never commit an in-memory cursor after a failed update/read.
                # External reviewer must inspect before a new campaign.
                old=self._read();old["status"]="INTEGRITY_STOP";_atomic(self.journal,old)
                raise
            finally:
                if e is not None:e.close()

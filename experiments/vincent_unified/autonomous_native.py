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
import stat
import tempfile
import uuid
from contextlib import contextmanager

import numpy as np
import torch

from experiments.vincent_b.stream import check
from .scoped_snapshot import baseline, canonical, restore, save, sha
from .growth_controller import evaluate_growth
from .growth_architecture import architecture as checked_architecture, spec, parameter_count, estimate

PARTS = ("train", "dev", "retention")
MEMORY_SCHEMA = "native-research-memory-v1"
MEMORY_MAX_BYTES = 16 * 1024**2


def _memory_key(plan):
    return sha({"schema": MEMORY_SCHEMA, "plan": sha(plan)})



@contextmanager
def _controller_lock(root, *, shared=False):
    """Open a private, owner-controlled lock without following symlinks."""
    path = Path(root) / "lock"
    try:
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    except OSError as exc:
        raise ValueError("NATIVE_CONTROLLER_LOCK_UNSAFE") from exc
    locked = False
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                or stat.S_IMODE(info.st_mode) & 0o077):
            raise ValueError("NATIVE_CONTROLLER_LOCK_UNSAFE")
        fcntl.flock(fd, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        locked = True
        yield
    finally:
        if locked:
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def bind_plan(cohorts, *, parent, source, tokenizer, seed, arms, steps,
              max_ticks, max_bytes, context, vocab, eos, generation_limit, architecture=None,
              adapter_parameter_budget=None):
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
    arch=checked_architecture(architecture) if architecture is not None else None
    adapter = adapter_parameter_budget is not None
    if adapter:
        check(arch is None and type(adapter_parameter_budget) is int and
              0 < adapter_parameter_budget <= 2**24 and len(arms) == 2 and
              24*steps*adapter_parameter_budget <= max_bytes,
              "matched adapter budget")
    checked=[]
    for arm in arms:
        lr=arm["lr"]
        check(type(lr) in (float,int) and math.isfinite(lr) and 0<lr<=.01,
              "reviewed operator rate")
        if adapter:
            check(set(arm)=={"adapter_weights","lr"} and
                  arm["adapter_weights"] in ("static","contextual"),"adapter arm")
            checked.append(dict(adapter_weights=arm["adapter_weights"],lr=float(lr)))
        elif arch is None:
            rank=arm["rank"]
            check(set(arm)=={"rank","lr"} and type(rank) is int and 1<=rank<=64,
                  "reviewed residual menu")
            checked.append(dict(rank=rank,lr=float(lr)))
        else:
            check(set(arm)=={"growth","lr"},"reviewed architecture menu")
            checked.append(dict(growth=spec(arm["growth"],arch),lr=float(lr)))
    if adapter:
        check([a["adapter_weights"] for a in checked]==["static","contextual"] and
              checked[0]["lr"]==checked[1]["lr"],"matched adapter control")
    if arch is not None:
        check(steps*sum(estimate(a["growth"],arch)["snapshot_tensor_bytes"] for a in checked)<=max_bytes,
              "minimum cumulative growth snapshot budget")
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
    plan=dict(schema="native-dev-adapter-1" if adapter else ("native-dev-research-1" if arch is None else "native-dev-research-2"),parent=parent,source=source,
                tokenizer=tokenizer,seed=seed,arms=checked,steps=steps,
                max_ticks=max_ticks,max_bytes=max_bytes,context=context,vocab=vocab,
                eos=eos,generation_limit=generation_limit,
                data=sha(rows))
    if arch is not None:plan["architecture"]=arch
    if adapter:plan["adapter_parameter_budget"]=adapter_parameter_budget
    return plan,rows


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
def _measure(e, rows, guard, plan, *, paired_reference=False):
    """Measure token loss/accuracy and exact generation, including task-family slices."""
    e.model.eval()
    n=0; loss=0.; correct=0; exact=0
    groups={}
    # Private journal only: bit outcomes preserve pairing without text/tokens.
    exact_outcomes=[]
    overlay_loss_sum=0.
    banks=[]
    if paired_reference:
        from vincent.neural_fusion.expanded_fusion import PeerBlockBank
        banks=[m for m in e.model.modules() if isinstance(m,PeerBlockBank)
               and hasattr(m,"weight_controller")]
        check(bool(banks),"adapter ablation scope")
    for row in rows:
        guard()
        x,y=_tensors(row)
        q=e.model(x,labels=y)
        m=y[:,1:]!=-100
        count=int(m.sum())
        v=float(q["loss"])
        check(math.isfinite(v),"nonfinite development loss")
        row_correct=int(((q["logits"][:,:-1].argmax(-1)==y[:,1:])&m).sum())
        k=next(i for i,v in enumerate(row["labels"]) if v!=-100)
        prefix=x[:,:k].clone()
        generated=[]
        for _ in range(plan["generation_limit"]):
            guard()
            token=int(e.model(prefix)["logits"][0,-1].argmax())
            generated.append(token)
            if token==plan["eos"]:break
            prefix=torch.cat([prefix,torch.tensor([[token]],dtype=torch.long)],dim=1)
        row_exact=int(generated==row["ids"][k:])
        if "adapter_parameter_budget" in plan:
            exact_outcomes.append(row_exact)
        if banks:
            # Disable only the learned residual, preserving the native bank,
            # original gain and all parent parameters. No optimizer mutation.
            guard()
            for bank in banks:bank.weight_controller_ablation=True
            try:
                reference=float(e.model(x,labels=y)["loss"])
                check(math.isfinite(reference),"nonfinite adapter ablation loss")
            finally:
                for bank in banks:bank.weight_controller_ablation=False
            overlay_loss_sum+=(reference-v)*count
        loss+=v*count; n+=count; correct+=row_correct; exact+=row_exact
        family=row["semantic"].split(":",1)[0]
        group=groups.setdefault(family,dict(tokens=0,loss_sum=0.,correct=0,exact=0,questions=0))
        group["tokens"]+=count; group["loss_sum"]+=v*count
        group["correct"]+=row_correct; group["exact"]+=row_exact; group["questions"]+=1
    check(n>0,"empty evaluation cohort")
    by_family={}
    for family,group in sorted(groups.items()):
        by_family[family]=dict(
            loss=group["loss_sum"]/group["tokens"],
            teacher_forced_accuracy=group["correct"]/group["tokens"],
            tokens=group["tokens"],
            generated_exact=group["exact"]/group["questions"],
            questions=group["questions"],
        )
    result=dict(loss=loss/n,teacher_forced_accuracy=correct/n,tokens=n,
                generated_exact=exact/len(rows),questions=len(rows),by_family=by_family)
    if "adapter_parameter_budget" in plan:
        result["exact_outcomes"]=exact_outcomes
    if banks:
        result["overlay_ablation_loss_gain"]=overlay_loss_sum/n
    return result


class NativeResearch:
    def __init__(self, root, plan, rows, factory, guard, *, memory_root=None):
        self.root=Path(root)
        check(self.root.is_absolute() and self.root.is_dir() and
              self.root==self.root.resolve() and self.root.stat().st_uid==os.geteuid()
              and not self.root.stat().st_mode&0o077,"owner-only persistent POSIX root")
        # Revalidate on entry; not a trust boundary for source or dataset rights.
        p,r=bind_plan(rows,**{k:v for k,v in plan.items() if k not in ("schema","data")})
        check(p==plan,"plan/data drift")
        self.plan,self.rows,self.factory,self.guard=p,r,factory,guard
        self.pin=sha(p)
        self.memory_root=Path(memory_root) if memory_root is not None else self.root
        check(self.memory_root.is_absolute() and self.memory_root.is_dir()
              and self.memory_root==self.memory_root.resolve()
              and self.memory_root.stat().st_uid==os.geteuid()
              and not self.memory_root.stat().st_mode&0o077,
              "owner-only persistent research-memory root")
        self.memory_path=self.memory_root/"research-memory.json"
        self.memory_key=_memory_key(p)
        self.journal=self.root/"journal.json"

    def _read(self):
        try:
            fd = os.open(self.journal, os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError:
            return dict(plan=self.pin,ticks=0,current=None,completed=[],status="READY",
                        promotion_allowed=False,scientific_admission=False)
        except OSError as exc:
            raise ValueError("NATIVE_CONTROLLER_JOURNAL_UNSAFE") from exc
        try:
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                    or stat.S_IMODE(info.st_mode) & 0o077 or info.st_size > 2**20):
                raise ValueError("NATIVE_CONTROLLER_JOURNAL_UNSAFE")
            with os.fdopen(fd, "r", encoding="utf-8") as stream:
                fd = -1
                j = json.load(stream)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("NATIVE_CONTROLLER_JOURNAL_INVALID") from exc
        finally:
            if fd >= 0:
                os.close(fd)
        check(isinstance(j, dict) and j.get("plan")==self.pin,
              "immutable campaign plan")
        return j

    def _read_memory_unlocked(self):
        try:
            fd=os.open(self.memory_path,os.O_RDONLY|os.O_NOFOLLOW)
        except FileNotFoundError:
            return dict(schema=MEMORY_SCHEMA,records={})
        except OSError as exc:
            raise ValueError("NATIVE_RESEARCH_MEMORY_UNSAFE") from exc
        try:
            info=os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid!=os.geteuid()
                    or stat.S_IMODE(info.st_mode)&0o077 or info.st_size>MEMORY_MAX_BYTES):
                raise ValueError("NATIVE_RESEARCH_MEMORY_UNSAFE")
            with os.fdopen(fd,"r",encoding="utf-8") as stream:
                fd=-1
                doc=json.load(stream)
        except (UnicodeDecodeError,json.JSONDecodeError) as exc:
            raise ValueError("NATIVE_RESEARCH_MEMORY_INVALID") from exc
        finally:
            if fd>=0: os.close(fd)
        check(isinstance(doc,dict) and set(doc)=={"schema","records"}
              and doc["schema"]==MEMORY_SCHEMA and isinstance(doc["records"],dict)
              and len(doc["records"])<=10000
              and all(re.fullmatch(r"[0-9a-f]{64}",k) and isinstance(v,dict)
                      for k,v in doc["records"].items()),
              "NATIVE_RESEARCH_MEMORY_INVALID")
        return doc

    def _read_memory(self):
        with _controller_lock(self.memory_root,shared=True):
            return self._read_memory_unlocked()

    def _record_memory(self,j):
        entry=dict(
            plan_sha256=self.pin,
            status=j.get("status"),
            ticks=j.get("ticks",0),
            completed=j.get("completed",[]),
            growth_status=(j.get("growth") or {}).get("status"),
            promotion_allowed=False,
            scientific_admission=False,
        )
        with _controller_lock(self.memory_root):
            doc=self._read_memory_unlocked()
            old=doc["records"].get(self.memory_key)
            if old is not None:
                check(old==entry,"NATIVE_RESEARCH_MEMORY_CONFLICT")
                return old
            doc["records"][self.memory_key]=entry
            _atomic(self.memory_path,doc)
        return entry

    def _choose(self,j):
        done={v["arm"] for v in j["completed"]}
        rest=[i for i in range(len(self.plan["arms"])) if i not in done]
        if not rest:return None
        if not j["completed"] or "adapter_parameter_budget" in self.plan:return rest[0]
        # Diagnosis on development loss and retention only. Fixed first arm is
        # the trained control; never access independent acceptance outcomes.
        safe=[v for v in j["completed"] if v["retention_delta"]<=0.02
              and v["retention_after"]["generated_exact"]>=v["retention_before"]["generated_exact"]]
        best=min(safe,key=lambda v:(-v["dev_after"]["generated_exact"],v["dev_after"]["loss"])) if safe else j["completed"][0]
        b=self.plan["arms"][best["arm"]]
        def priority(i):
            a=self.plan["arms"][i]
            arch=self.plan.get("architecture")
            size=lambda arm: parameter_count(arm["growth"],arch) if arch is not None else arm["rank"]
            if best["dev_delta"]>=0 or not safe:
                return (abs(math.log(a["lr"]/b["lr"])), -size(a),i)
            return (abs(size(a)-size(b)),abs(math.log(a["lr"]/b["lr"])),i)
        return min(rest,key=priority)

    def propose_growth(self, evidence=None, *, verify_evidence=None, now=None):
        """Plan a larger, disposable confirmation arm after a completed campaign.

        This is deliberately not a submit or promotion API. The protected driver
        must independently review/admit the returned plan, allocate a fresh
        private root and obtain the existing execution lease before training.
        """
        with _controller_lock(self.root, shared=True):
            j=self._read()
            if j["status"]!="COMPLETE" or j["current"] is not None or len(j["completed"])!=len(self.plan["arms"]):
                return dict(status="HOLD",reason="CAMPAIGN_NOT_COMPLETE",execution_allowed=False,promotion_allowed=False)
            if {v["arm"] for v in j["completed"]}!=set(range(len(self.plan["arms"]))):
                return dict(status="HOLD",reason="CAMPAIGN_JOURNAL_MISMATCH",execution_allowed=False,promotion_allowed=False)
            if "adapter_parameter_budget" in self.plan:
                return dict(status="HOLD",reason="ADAPTER_MATCHED_EVALUATION_REVIEW_REQUIRED",
                            execution_allowed=False,promotion_allowed=False)
            decision=evaluate_growth(self.plan,evidence,verify_evidence=verify_evidence,now=now)
            if decision["status"]=="PROPOSE_GROWTH":
                kwargs={k:v for k,v in self.plan.items() if k not in ("schema","data")}
                kwargs.update(arms=decision["next_arms"],seed=decision["next_seed"])
                plan,_=bind_plan(self.rows,**kwargs)
                decision.update(next_plan=plan,next_plan_sha256=sha(plan))
            return decision

    def review_adapter_candidate(self, comparisons, *, verify_receipt=None, verify_admission=None):
        """Reuse the independent signed native scorecard, never acceptance data in training.

        Two comparisons must use a common panel: learned contextual overlay vs
        matched static overlay and vs immutable parent. This method has no
        publication or activation authority.
        """
        from .native_coding_eval import score_coding_campaign
        def hold(reason):
            return dict(status="HOLD",reason=reason,promotion_allowed=False,
                        execution_allowed=False,scientific_improvement_claim_allowed=False)
        if not callable(verify_receipt) or not callable(verify_admission):
            return hold("INDEPENDENT_VERIFIER_UNAVAILABLE")
        try:
            with _controller_lock(self.root,shared=True):
                j=self._read()
                check("adapter_parameter_budget" in self.plan and j["status"]=="COMPLETE"
                      and j["current"] is None and len(j["completed"])==2,
                      "ADAPTER_CAMPAIGN_NOT_COMPLETE")
                arms={r["arm"]:r for r in j["completed"]}
                check(set(arms)=={0,1} and all(r["step"]==self.plan["steps"] for r in arms.values()),
                      "ADAPTER_CAMPAIGN_CURSOR")
                candidate=arms[1]["checkpoint"]["sha256"]
                static=arms[0]["checkpoint"]["sha256"]
                check(set(comparisons)=={"parent","static"},"ADAPTER_COMPARISONS")
                pins={ "parent": self.plan["parent"], "static": static }
                cards={}
                previous=None
                candidate_metrics=None
                for key in ("parent","static"):
                    item=comparisons[key]
                    manifest=item["manifest"]
                    check(manifest["parent_checkpoint_sha256"]==pins[key]
                          and manifest["candidate_checkpoint_sha256"]==candidate
                          and manifest["tokenizer_sha256"]==self.plan["tokenizer"],
                          "ADAPTER_COMPARISON_LINEAGE")
                    # A signed independent evaluator must verify the exact
                    # source, admission, dataset/split and private custody pins.
                    panel={k:manifest[k] for k in ("source_commit","tokenizer_sha256",
                          "dataset_manifest_sha256","contamination_report_sha256",
                          "runner_image_sha256","evaluator_id","tasks","seeds","limits")}
                    check(previous is None or previous==panel,"ADAPTER_COMPARISON_PANEL_DRIFT")
                    previous=panel
                    card=score_coding_campaign(manifest,item["baseline"],item["candidate"],
                                                verify_receipt=verify_receipt,
                                                verify_admission=verify_admission)
                    if card["status"]!="REVIEW_REQUIRED":return hold(card["reason"])
                    # Count independent tasks, not repeated generation seeds.
                    base={(r["payload"]["task_id"],r["payload"]["seed"]):r["payload"]
                          for r in item["baseline"]}
                    cand={(r["payload"]["task_id"],r["payload"]["seed"]):r["payload"]
                          for r in item["candidate"]}
                    metrics={k:tuple(v[field] for field in ("functional_correct","reasoning_correct",
                              "repair_success","retention_passed","security_critical_findings"))
                             for k,v in cand.items()}
                    check(candidate_metrics is None or candidate_metrics==metrics,
                          "ADAPTER_COMPARISON_CANDIDATE_DRIFT")
                    candidate_metrics=metrics
                    tasks={k[0] for k,v in base.items() if v["split"]=="acceptance"}
                    wins=losses=0
                    for task in tasks:
                        keys=[k for k in base if k[0]==task]
                        old=all(base[k]["functional_correct"] for k in keys)
                        new=all(cand[k]["functional_correct"] for k in keys)
                        wins+=int(new and not old); losses+=int(old and not new)
                    # Conservative one-sided exact paired test; no regression
                    # accepted in any of the existing scorecard domain slices.
                    n=wins+losses
                    p=sum(math.comb(n,i) for i in range(wins,n+1))/2**n if n else 1.
                    if (wins<=losses or p>.05 or not card["candidate_functional_improved_all_core_languages"]
                        or any(r["candidate_functional_correct"]<r["baseline_functional_correct"]
                               or r["candidate_reasoning_correct"]<r["baseline_reasoning_correct"]
                               or r["candidate_repair_success"]<r["baseline_repair_success"]
                               for r in card["by_task_type"].values())
                        or any(base[k]["functional_correct"] and not cand[k]["functional_correct"]
                               for k in base if base[k]["split"]=="retention")):
                        return hold("ADAPTER_INDEPENDENT_SCORECARD_INSUFFICIENT")
                    cards[key]=dict(task_wins=wins,task_losses=losses,paired_p=p,
                                    campaign_sha256=card["campaign_sha256"])
                return dict(status="REVIEW_REQUIRED",reason="MATCHED_SIGNED_ADAPTER_EVIDENCE",
                            candidate_sha256=candidate,comparisons=cards,
                            promotion_allowed=False,execution_allowed=False,
                            scientific_improvement_claim_allowed=False)
        except Exception:
            return hold("ADAPTER_REVIEW_EVIDENCE_INVALID")

    def run(self, tickets, *, growth_evidence=None, verify_growth_evidence=None):
        """Run bounded tickets, resume durable state, and suppress repeated experiments."""
        check(type(tickets) is int and 1<=tickets<=self.plan["max_ticks"],"invocation ticket budget")
        previous=self._read_memory()["records"].get(self.memory_key)
        if previous is not None:
            # A completed campaign may be re-evaluated for a fresh signed
            # growth proposal without touching weights or optimizer state.
            journal=self._read()
            if previous.get("status")=="COMPLETE" and journal.get("status")=="COMPLETE":
                return dict(journal,growth=self.propose_growth(
                    growth_evidence,verify_evidence=verify_growth_evidence))
            return dict(status="RESEARCH_MEMORY_HIT",previous=previous,
                        execution_allowed=False,promotion_allowed=False)
        j=None
        for _ in range(tickets):
            try:
                j=self.tick()
            except BaseException:
                try:
                    failed=self._read()
                    if failed.get("status")=="INTEGRITY_STOP":
                        self._record_memory(failed)
                except Exception:
                    pass
                raise
            if j["status"]=="RESEARCH_MEMORY_HIT":return j
            if j["status"] in ("COMPLETE","BUDGET_STOP","INTEGRITY_STOP"):break
        if j["status"]=="COMPLETE":
            j=dict(j,growth=self.propose_growth(growth_evidence,verify_evidence=verify_growth_evidence))
        if j["status"] in ("COMPLETE","BUDGET_STOP","INTEGRITY_STOP"):
            self._record_memory(j)
        return j

    def tick(self):
        """One resource-guarded ticket; persistent memory prevents campaign replay.
        An interrupted attempt burns a ticket. Orphan snapshots count against budget.
        """
        previous=self._read_memory()["records"].get(self.memory_key)
        if previous is not None:
            return dict(status="RESEARCH_MEMORY_HIT",previous=previous,
                        execution_allowed=False,promotion_allowed=False)
        with _controller_lock(self.root):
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
                check(e.opt.lr==a["lr"],"factory config")
                ref=baseline(e,self.plan["parent"])
                immutable=sha([ref["tensors"],{k:v for k,v in ref["graph"].items() if k!="lr"}])
                check(j.get("parent_reference",immutable)==immutable,"parent drift between arms")
                j["parent_reference"]=immutable
                random.seed(self.plan["seed"]);np.random.seed(self.plan["seed"]);torch.manual_seed(self.plan["seed"])
                if "adapter_parameter_budget" in self.plan:
                    self.guard()
                    probe,_=_tensors(self.rows["dev"][0])
                    e.model.eval()
                    with torch.no_grad():
                        before=e.model(probe)
                    used=sum(p.stat().st_size for p in self.root.glob("*.snapshot"))
                    active=e.configure_adapter_weights(
                        a["adapter_weights"],
                        max_parameters=self.plan["adapter_parameter_budget"],
                        max_snapshot_bytes=(self.plan["max_bytes"]-used
                                            if c["step"]<self.plan["steps"] else self.plan["max_bytes"]),
                    )
                    with torch.no_grad():
                        after=e.model(probe)
                    check(torch.isfinite(before["logits"]).all() and
                          torch.equal(before["logits"],after["logits"]) and
                          torch.equal(before["aux_loss"],after["aux_loss"]) and
                          before["routing_weights"]==after["routing_weights"],
                          "initial adapter parity")
                    del before,after,probe
                elif "architecture" in self.plan:
                    self.guard()
                    used=sum(p.stat().st_size for p in self.root.glob("*.snapshot"))
                    remaining=self.plan["max_bytes"]-used
                    growth=a["growth"]
                    global_width=growth["kind"]=="global_width"
                    # Global-width reconstruction requires the same deterministic
                    # parity probe on every fresh engine, including resume tickets.
                    probe,_=_tensors(self.rows["dev"][0]) if global_width or c["step"]==0 else (None,None)
                    # The first ticket establishes exact disabled-path parity on
                    # the real disposable parent before any optimizer update.
                    if c["step"]==0:
                        e.model.eval()
                        if probe is None:
                            probe,_=_tensors(self.rows["dev"][0])
                        with torch.no_grad():
                            before=e.model(probe)
                    active=e.expand_architecture(
                        growth,self.plan["architecture"],
                        max_snapshot_bytes=remaining if c["step"]<self.plan["steps"] else self.plan["max_bytes"],
                        probe_ids=probe if global_width else None,
                        seed=self.plan["seed"],
                    )
                    check(bool(active),"architecture growth scope")
                    if c["step"]==0:
                        with torch.no_grad():
                            after=e.model(probe)
                        check(torch.isfinite(before["logits"]).all() and
                              torch.equal(before["logits"],after["logits"]) and
                              torch.equal(before["aux_loss"],after["aux_loss"]) and
                              before["routing_weights"]==after["routing_weights"],
                              "initial architecture growth parity")
                        del before,after,probe
                else:
                    check(e.model.d_model>=a["rank"],"factory rank")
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
                    objective=(lambda m:e.adapter_objective(x,y)) if "adapter_parameter_budget" in self.plan else (lambda m:m(x,labels=y)["loss"])
                    r=e.update(objective,gradient_ram_bytes=2**20)
                    if "adapter_parameter_budget" in self.plan:
                        check(bool(e.opt.count) and set(e.opt.count)<=set(active)
                              and set(r["update"]["changed"])==set(active),
                              "unexpected adapter training scope")
                        c["zero_gradient_banks_skipped"]=len(r["update"]["skipped_zero_gradient"])
                    else:
                        check(set(e.opt.count)==set(active),"unexpected training scope")
                    used=sum(p.stat().st_size for p in self.root.glob("*.snapshot"))
                    remaining=self.plan["max_bytes"]-used
                    check(remaining>0,"total snapshot budget")
                    file=uuid.uuid4().hex+".snapshot"
                    self.guard()
                    z=save(e,ref,self.plan["parent"],arm_pin,e.steps,self.root/file,
                           max_bytes=remaining)
                    changed_tensors=sum(bool(value) for value in r["update"]["changed"].values())
                    c.update(
                        step=e.steps, checkpoint=dict(z,file=file),
                        last_train_loss=r["loss"],
                        gradient_global_norm=r["update"]["norm"],
                        gradient_clip_coefficient=r["update"]["coef"],
                        nonzero_gradient_tensors=r["nonzero"],
                        active_parameter_tensors=len(r["update"]["changed"]),
                        changed_parameter_tensors=changed_tensors,
                    )
                else:
                    self.guard()
                    dev=_measure(e,self.rows["dev"],self.guard,self.plan,
                                 paired_reference="adapter_parameter_budget" in self.plan)
                    ret=_measure(e,self.rows["retention"],self.guard,self.plan,
                                 paired_reference="adapter_parameter_budget" in self.plan)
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

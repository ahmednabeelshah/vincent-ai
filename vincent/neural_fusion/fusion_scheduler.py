"""Bounded parallel fusion tasks, with dependency-aware scheduling and verified reuse.
Not a compute submission mechanism. All work functions must be reviewed locally.
"""
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from dataclasses import dataclass
from .fusion_optimization import work_key

@dataclass(frozen=True)
class Task:
    id:str
    stage:str
    inputs:dict
    settings:dict
    dependencies:tuple
    bytes_required:int
    run:object
    verify:object

def execute(tasks,store,*,max_workers=4,byte_budget=1024**3):
    tasks=list(tasks)
    if type(max_workers) is not int or max_workers<1 or type(byte_budget) is not int or byte_budget<1:raise ValueError("Invalid resource bounds")
    nodes={t.id:t for t in tasks}
    if len(nodes)!=len(tasks) or any(not t.id or type(t.bytes_required) is not int or not 0<t.bytes_required<=byte_budget or any(d not in nodes for d in t.dependencies) or len(set(t.dependencies))!=len(t.dependencies) for t in tasks):raise ValueError("Invalid task graph")
    # Validate acyclicity before starting any work.
    remain=set(nodes);resolved=set()
    while remain:
        ready={i for i in remain if set(nodes[i].dependencies)<=resolved}
        if not ready:raise ValueError("Cyclic dependency")
        resolved|=ready;remain-=ready
    pending=set(nodes);done={};keys={};active={};used=0;peak=0;executed=reused=0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        while pending or active:
            for i in sorted(pending):
                t=nodes[i]
                if not all(d in done for d in t.dependencies):continue
                deps={d:done[d] for d in t.dependencies}
                # Include actual dependency receipts, not just parent task IDs.
                key=work_key(stage=t.stage,inputs=t.inputs,settings=t.settings,dependencies=[(keys[d],deps[d]) for d in t.dependencies])
                prior=store.reusable(key,t.verify)
                if prior is not None:
                    done[i]=prior;keys[i]=key;pending.remove(i);reused+=1;continue
                if len(active)>=max_workers or used+t.bytes_required>byte_budget:continue
                f=pool.submit(t.run,deps);active[f]=(i,key);pending.remove(i);used+=t.bytes_required;peak=max(peak,used)
            if not active:
                if pending and not any(set(nodes[i].dependencies)<=done.keys() for i in pending):raise RuntimeError("Unresolvable graph")
                continue
            finished,_=wait(active,return_when=FIRST_COMPLETED)
            for f in finished:
                i,key=active.pop(f);t=nodes[i];used-=t.bytes_required
                result=f.result()
                if t.verify(result) is not True:raise RuntimeError("Artifact verification failed: "+i)
                store.commit(key,result);done[i]=result;keys[i]=key;executed+=1
    return {"receipts":done,"executed":executed,"reused":reused,"peak_reserved_bytes":peak}

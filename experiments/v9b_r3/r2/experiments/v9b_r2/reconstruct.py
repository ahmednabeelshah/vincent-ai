"""Rebuild the static inventory and overlap counts from a pinned checkout and R1."""
from pathlib import Path
from collections import Counter
from itertools import combinations
import csv, hashlib, json, sys, zipfile

BASE = Path(__file__).resolve().parents[2]
SNAPSHOT = "9cebba0f01625e2cf1c9b27747298506d160af6e"
PARENT = "bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661"
FIXED = "99a721b9441baa50dd880fc54cacaaeb18b968a3fa87053931467e31e60b91ec"
ARCHIVE = "22592c26b18602e723b6c2a32f3f16669115dc3a6e836572797ddecc33f9a368"

def check(condition):
    if not condition:
        raise ValueError("lineage or coverage mismatch")

def dump(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def overlap(totals, two, n):
    # Solve the eight mutually exclusive correctness patterns from marginals.
    rows = []
    a,b,c = totals
    ab,ac,bc = two
    for t in range(min(two)+1):
        counts = {"111":t,"110":ab-t,"101":ac-t,"011":bc-t,"100":a-ab-ac+t,
                  "010":b-ab-bc+t,"001":c-ac-bc+t}
        counts["000"] = n-sum(counts.values())
        if min(counts.values())>=0:
            rows.append(counts)
    check(len(rows)==1)
    return rows[0]

def build(root, archive, out):
    sys.path.insert(0,str(root.resolve()))
    from vincent.neural_fusion.fusion_architecture import blueprint
    nf = root/"vincent/neural_fusion"
    paths = [nf/(s+"_LIVE_RECEIPT.json") for s in
             ("ALL_PEER_CPU","V8_PROGRESSIVE","V9_RETENTION","V9B_RECOVERY")]
    check(sha(archive)==ARCHIVE)
    with zipfile.ZipFile(archive) as z:
        inv=json.loads(z.read("Vincent_V9B_R1/experiments/v9b_programs/inventory.json"))
    check(sha(paths[-1])==inv["receipt_sha256"])
    cpu,*live=[json.loads(p.read_text()) for p in paths]
    reports=[x["provider"]["report"] for x in live]
    v8,v9,v9b=reports
    check(all(x["provider"]["result"]=="SUCCESS" and x["provider"]["journal_status"]=="TERMINAL"
              for x in live))
    check(v9b["checkpoint_manifest_sha256"]==inv["manifest"]==PARENT)
    check(v8["checkpoint_manifest_sha256"]==v9["parent_manifest_sha256"] and
          v9["checkpoint_manifest_sha256"]==v9b["parent_manifest_sha256"])
    for r,n in zip(reports,(47,56,56)):
        check(r["task_provenance"]["task_sha256"]==FIXED and r["post_training_blocks"]==n
              and r["post_training_peers"]==27 and r["external_datasets_admitted"]==0)
    q8,q9,qb=[r["quality"]["overall"] for r in reports]
    check(qb["wins_vs_v7"]==qb["regressions_vs_v7"]==0 and qb["v9b_correct"]==12)
    scanner=[r["quality"]["families"]["scanner"][key+"_correct"] for r,key in zip(reports,("v8","v9","v9b"))]
    check(scanner==[9,10,8] and q8["v8_correct"]==9 and q9["v9_correct"]==10)
    pairs=[9-q8["wins_vs_v7"],10-q9["wins_vs_v7"],10-q9["wins_vs_v8"]]
    check(pairs==[12-q8["regressions_vs_v7"],12-q9["regressions_vs_v7"],9-q9["regressions_vs_v8"]])
    hist={"source_commit":SNAPSHOT,"sha256":{p.name:sha(p) for p in paths},"run_ids":[x['provider']['run_id'] for x in live],
          "overall":[q8,q9,qb],"scanner_V7_V8_V9":overlap([8,9,10],pairs,20),
          "other_V7_V8_V9":overlap([4,0,0],[0,0,0],156),"V9B_same_correct_set_as_V7":True}
    bp=blueprint()
    check(cpu["conclusion"]=="success" and cpu["run_id"]==49184897485)
    base=cpu["report"]
    held={x[0] for x in v8["deferred"]}
    check(len(held)==9 and len(v9["deferred"])==0)
    sources=[]; blocks=[]; hashes=[]
    for i,m in enumerate(inv["models"]):
        p=f"P{i+1:02}"; repo=m["repo"]
        check(any(x["repo"]==repo and x["revision"]==m["revision"] for x in bp["models"]))
        records=[r for r in base["source_evidence"] if r["repo"]==repo]
        check(len(records)+1==m["inferred_blocks"] and all(r["revision"]==m["revision"] for r in records))
        sources.append(dict(id=p,repo=repo,revision=m["revision"],architecture=m["architecture"],
                            blocks=len(records)+1,native_teacher_verified=False))
        for j,r in enumerate(records+[None]):
            d=dict(id=f"B{len(blocks)+1:02}",peer=p,repo=repo,ordinal=j,native_effect="UNMEASURED")
            if r:
                k=r["kind"]
                name=r.get("block_id")
                if k=="linear_projection_slice":
                    slot=r["slot"];start=r["row_start"];n=r["row_count"]
                    name=f"rows:{slot}:{start}:{n}"
                    hashes.append(r["sha256"])
                else:
                    name=name or ("layer-61-expert-1" if repo.startswith("MiniMaxAI/") else "layer-3-expert-2")
                    hashes.extend(r["source_hashes"].values())
                [ev]=[x for x in base["details"] if x["repo"]==repo and x["block"]==j]
                check(ev["gradient_norm"]>0 and ev["logit_delta"]>0)
                d.update(wave="initial",kind=k,block_id=name,initial_cpu_grad=ev["gradient_norm"],
                         initial_cpu_logit_l2=ev["logit_delta"],id_basis="source receipt + constructor")
            elif repo not in held:
                size=records[0]["source_shape"][0]
                new=start+n if start+2*n<=size else start-n
                check(new>=0 and new+n<=size and abs(start-new)>=n)
                d.update(wave="V8",kind="linear_projection_slice",block_id=f"rows:{slot}:{new}:{n}",
                         id_basis="derived disjoint window")
            else:
                d.update(wave="V9",kind=records[0]["kind"],block_id=None,id_basis="resolve on verified private graph")
            blocks.append(d)
    check(len(sources)==27 and len(blocks)==56 and len(set(hashes))==len(hashes))
    hist.update(initial_payload_hashes=len(hashes),initial_exact_repeats=0,
                kinds=dict(Counter(x["kind"] for x in blocks)),waves=dict(Counter(x["wave"] for x in blocks)))
    route={frozenset(row["sources"]):row["route"] for row in bp["pair_screen"]}
    check(len(route)==351 and not any(x["direct_merge_authorized"] for x in bp["pair_screen"]))
    inv2=dict(parent=PARENT,blocked_panel=FIXED,sources=sources,blocks=blocks,
              datasets=sorted(x["repo"] for x in inv["datasets"]),archive=ARCHIVE)
    dump(out/"inventory.json",inv2)
    dump(out/"history.json",hist)
    def table(name,rows):
        with (out/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader();w.writerows(rows)
    table("sources.csv",sources);table("blocks.csv",blocks)
    rows=[]
    for level,items in [("peer",sources),("block",blocks)]:
        for x,y in combinations(items,2):
            same=x["repo"]==y["repo"]
            rows.append(dict(level=level,left=x["id"],right=y["id"],
                             relation="within-bank" if same else route[frozenset((x["repo"],y["repo"]))],
                             native_interaction="UNMEASURED"))
    table("pairs.csv",rows)

if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))

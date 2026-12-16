"""Fresh reference binding probes, for development only. No historical labels are returned."""
from .common import ROOT, R3, INV, DOMAINS, check, digest, sha
from itertools import combinations
import json, random, sys, tempfile, zipfile
from pathlib import Path

def panels():
    rng = random.Random(19023)
    keys = rng.sample([a+b+c for a in "AEIOU" for b in "BDGKLMNPRSTW" for c in "AEIOU"], 144)
    vocab = (("pin","cell","flag","cost"),("tag","term","slot","cash"),("mark","unit","item","fund"))
    outs = {}
    for split, names in zip(("cal","A","B"), vocab):
        rows = []
        for g in range(16):
            key, distractor, marker = keys.pop(), keys.pop(), keys.pop()
            noun = names[g//4]
            style = ("Find", "Return", "Read", "Give")[g%4]
            question = f"{style} {noun} {key} for {marker}."
            first, second, other, spare = rng.sample(range(10),4)
            for a in (first, second):
                for b in (other, spare):
                    records = [f"{noun} {key}={a}", f"{noun} {distractor}={b}"]
                    if g%2:
                        records.reverse()
                    rows.append(dict(group=g, domain=DOMAINS[g//4], query=question, records=records,
                                     answer=str(a), contrast=str(second if a==first else first)))
        outs[split] = rows
    return outs

def prompt(row, mode="both"):
    """Only query and fact text are read. A wrong-record control uses the other record."""
    q = row["query"]
    r = row["records"]
    if mode != "both":
        check(mode in ("retrieve","wrong"),"unknown retrieval")
        overlaps = [len(set(q.split()) & set(t.partition("=")[0].split())) for t in r]
        check(len(r)==2 and min(overlaps)<max(overlaps), "ambiguous retrieval")
        r = [r[overlaps.index(max(overlaps) if mode=="retrieve" else min(overlaps))]]
    return "\n".join([*r, q])

def excluded():
    """Reconstruct public exposures only, with the current CPU scorer hash explicitly pinned."""
    from vincent.neural_fusion.paired_checkpoint_eval import build_panels, fresh_tasks, curriculum, make_curriculum
    from vincent.neural_fusion.v8_progressive import training_rows
    from vincent.neural_fusion.v9_retention import traces, transfer
    from native_probe import r1_texts
    from curriculum import build
    from study import inputs
    from followup_data import counterfactual
    from binary_tasks import data
    pins = json.loads((R3/"r2/evidence/git_pins.json").read_text())
    pins["vincent/neural_fusion/paired_checkpoint_eval.py"] = "6aeaacb4bf7f4b147fd8da8da6570c332cb51eac2b36670505e81be2c2479fde"
    check(all(sha((ROOT/k).read_bytes()) == v for k,v in pins.items()),"source mismatch")
    tasks, meta = build_panels([],[])
    check(meta["task_sha256"]==INV["blocked_panel"] and len(tasks)==176, "historical identity")
    prior = [t["prompt"] for t in tasks+fresh_tasks(seed=261219,per_family=4)]
    prior.extend(r["messages"][0]["content"] for r in curriculum()[0]+make_curriculum()[0]+training_rows())
    class Prompts:
        def encode_chat(self,messages,**kw):
            return messages[0]["content"]
    prior.extend(traces(Prompts(),[]))
    class Captured(Exception):
        pass
    def capture(m,t,p):
        check(len(p)==24,"transfer exclusion")
        prior.extend(p)
        raise Captured
    try:
        transfer(None,None,[],generate=capture)
    except Captured:
        pass
    else:
        raise ValueError("missing transfer prompts")
    archive = ROOT/"Vincent_V9B_R1.zip"
    check(sha(archive.read_bytes())==INV["archive"],"R1 archive changed")
    files = ("panels","challenge","second_language","learner","screen","compare","context","holdout")
    with tempfile.TemporaryDirectory() as temp, zipfile.ZipFile(archive) as z:
        check(not any(k in sys.modules for k in files),"fresh interpreter required")
        for name in files:
            (Path(temp)/(name+".py")).write_bytes(z.read("Vincent_V9B_R1/experiments/v9b_programs/"+name+".py"))
        sys.path.insert(0,temp)
        try:
            prior.extend(r1_texts())
        finally:
            sys.path.remove(temp)
            for k in files:
                sys.modules.pop(k,None)
    prior.extend(r["prompt"] for rows in build().values() for r in rows)
    prior.extend(inputs()[2])
    prior.extend(q for n in "CD" for pair in counterfactual(n) for q,_ in pair)
    prior.extend(r[0] for bank in data().values() for r in bank)
    return prior

def screen(banks):
    from evaluation import block_overlap
    prior = excluded()
    queries = [[prompt(r,m) for r in rows for m in ("both","retrieve","wrong")] for rows in banks.values()]
    for a,b in combinations(queries,2):
        block_overlap(a,b)
    allq = sum(queries,[])
    block_overlap(allq, prior)
    return dict(prior=len(prior), exposures=digest(prior), rendered=len(allq),
                unique=len(set(allq)), prompts=digest(allq), private_scan=False, sealed=False)

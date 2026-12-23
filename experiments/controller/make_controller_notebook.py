"""Writes notebooks/research/cpu_research_controller_v1.py for one batch: python3 experiments/controller/make_controller_notebook.py BATCH
(from the repository root). Binds the source digest and the ledger hash; a new batch number gives a new review digest."""
import hashlib
import json
import re
import sys
from pathlib import Path

TEMPLATE = "notebooks/research/cpu_native_folded_noise_v1.py"
OUT = "notebooks/research/cpu_research_controller_v1.py"
LEDGER = "research/cumulative/segments.jsonl"


def main(batch: int) -> None:
    t = Path(TEMPLATE).read_text()
    head = t[:t.index("SEGMENT=1")].replace(t.split("\n")[1], "# Research controller, one batch (free CPU): registered units in order, ledger in the candidate volume. Parent read only; nothing promoted.")
    dirs = json.loads(re.search(r"^DIRS=(.*)$", t, re.M).group(1))
    rows = []
    for d in dirs:
        for f in Path(d).glob("*.py"):
            b = f.read_bytes()
            rows.append((f.as_posix(), hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest()))
    rows.sort()
    digest = hashlib.sha256("\n".join(p + " " + h for p, h in rows).encode()).hexdigest()
    body = f'''BATCH={batch}
BUDGET_SECONDS=36000
MAX_UNITS=5
ADOPT=[{{"kind":"chain","arm":"control","seed":1,"expect":0,"milestone":250}}]
SOURCE_FILES={len(rows)}
SOURCE_DIGEST="{digest}"
LEDGER_SHA256="{hashlib.sha256(Path(LEDGER).read_bytes()).hexdigest()}"
DIRS={json.dumps(dirs, separators=(",", ":"))}
start=time.monotonic()
name="RESEARCH_CONTROLLER_CPU_V1"
status=name+"_HOLD"
metrics={{"batch":BATCH}}
try:
    if os.getenv("GITHUB_ACTIONS")=="true" or os.getenv("VINCENT_CPU_PROFILE")=="github-public":
        raise ValueError("private job")
    root=next(p.resolve() for p in (Path.cwd(),*Path.cwd().parents)
              if (p/"experiments/vincent_unified/unified_native_child.py").is_file())
    rows=[]
    for d in DIRS:
        for f in (root/d).glob("*.py"):
            if f.is_symlink() or not f.resolve().is_relative_to(root):
                raise ValueError("source path")
            b=f.read_bytes()
            h=hashlib.sha1(b"blob "+str(len(b)).encode()+bytes((0,))+b,usedforsecurity=False).hexdigest()
            rows.append((f.relative_to(root).as_posix(),h))
    rows.sort()
    digest=hashlib.sha256("\\n".join(p+" "+h for p,h in rows).encode()).hexdigest()
    ledger=root/"research/cumulative/segments.jsonl"
    if len(rows)!=SOURCE_FILES or digest!=SOURCE_DIGEST or hashlib.sha256(ledger.read_bytes()).hexdigest()!=LEDGER_SHA256:
        raise ValueError("source binding")
    sys.path.insert(0,str(root))
    from vincent.learning_control import chain_plan, controller, cumulative
    env=dict(os.environ,OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",NUMBA_NUM_THREADS="4",NUMBA_THREADING_LAYER="workqueue",
             OPENBLAS_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
    metrics.update(controller.run_batch(cumulative.DEDICATED_VOLUME/cumulative.CAMPAIGN_ID/"controller_v1",chain_plan.load(ledger),
        budget_s=BUDGET_SECONDS-(time.monotonic()-start),max_units=MAX_UNITS,source_verified=1,batch=BATCH,adopt=ADOPT,
        runner=lambda unit,deadline,expect:controller.run_child(unit,deadline,root,env,expect)))
    status=name+("_HOLD_HALTED" if metrics["halted"] else "_COMPLETE")
except Exception as exc:
    status=name+"_HOLD_"+type(exc).__name__
metrics["elapsed_s"]=round(time.monotonic()-start,3)
metrics={{k:(int(v) if isinstance(v,bool) else v) for k,v in metrics.items() if isinstance(v,(int,float))}}
dbutils.notebook.exit(json.dumps({{"status":status,"execution_device":"cpu","quality_claim_allowed":False,
    "promotion_allowed":False,"quality_gate":{{"status":status,"result":metrics}}}},sort_keys=True,allow_nan=False))'''
    s = head + body
    compile(s.replace("# MAGIC", "#"), OUT, "exec")
    Path(OUT).write_text(s)
    print(len(rows), digest[:16], "Vincent-Review: " + OUT + " " + hashlib.sha256(s.encode()).hexdigest())


if __name__ == "__main__":
    main(int(sys.argv[1]))

"""Generate the two private Databricks notebooks for the actual-model learning-core experiment, and check them.

    python -m experiments.vincent_unified.make_unified_notebooks            # write both notebooks
    python -m experiments.vincent_unified.make_unified_notebooks --check    # fail if committed notebooks are stale

Each notebook pins every repository source file the private child can import by git blob SHA-1, refuses to run on GitHub
Actions, and runs the child in a subprocess with a hard deadline. The pins are computed from the real import closure, so a
change to any imported module makes the committed notebook stale and --check fails.
"""
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = "experiments/vincent_unified/make_unified_notebooks.py"
ENTRY = "experiments.vincent_unified.unified_native_child"
IMPORTS = [ENTRY, "experiments.vincent_unified.unified_native", "experiments.v9b_round7_pilot.admit",
           "experiments.v9b_round7_pilot.runtime", "bridge.private_v9b_bundle", "experiments.v9b_engine.resources",
           "vincent.neural_fusion.expanded_fusion", "vincent.neural_fusion.paired_checkpoint_eval",
           "experiments.v9b_r3.cpu_runtime", "vincent.learning_core.cycle", "vincent.learning_core.train",
           "vincent.learning_core.encoding", "vincent.learning_core.tasks"]
SPECS = {
    "baseline": dict(path="notebooks/research/cpu_unified_actual_baseline.py", token="UNIFIED_ACTUAL_BASELINE",
                     doc="Private actual-parent read-only baseline on the verified learning-core panel. Zero optimizer steps.",
                     config=dict(per_family=6, max_len=140, max_seconds=7200)),
    "scoped": dict(path="notebooks/research/cpu_unified_actual_scoped.py", token="UNIFIED_ACTUAL_SCOPED",
                   doc="Private actual-parent lm_head-scoped matched acquisition: direct vs verified scratch2. In-memory only, no checkpoint written.",
                   config=dict(per_family=6, n_train=1200, n_replay=200, steps=600, bs=256, lr=0.0003, kl=1.0,
                               seeds=[0, 1], max_len=140, max_seconds=13500)),
}


def blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def import_closure() -> dict:
    """Repository files loaded by importing everything the child can import, hashed as git blobs."""
    sys.path.insert(0, str(ROOT))
    for name in IMPORTS:
        importlib.import_module(name)
    real = os.path.realpath(ROOT)
    files = set()
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if f and os.path.isabs(f) and os.path.realpath(f).startswith(real + os.sep):
            files.add(os.path.relpath(os.path.realpath(f), real).replace(os.sep, "/"))
    files = {p for p in files if p.startswith(("bridge/", "experiments/", "vincent/")) and p != GENERATOR}
    return {p: blob_sha1((ROOT / p).read_bytes()) for p in sorted(files)}


TEMPLATE = '''# Databricks notebook source
# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu

# COMMAND ----------

# MAGIC %uv pip install numpy==2.2.6 numba==0.61.2 llvmlite==0.44.0 safetensors==0.7.0 packaging==25.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

"""@DOC@"""
import hashlib,json,os,resource,subprocess,sys,tempfile,time
from pathlib import Path
PINS=@PINS@
CONFIG=@CONFIG@
MODE="@MODE@"
TOKEN="@TOKEN@"
start=time.monotonic()
metrics=dict(actual_model=False,optimizer_steps=0,remote_bytes_written=0,stage="SOURCE",
    promotion_allowed=False,quality_claim_allowed=False,config=CONFIG,pinned_files=len(PINS))
def require(ok,msg):
    if not ok:raise ValueError(msg)
try:
    require(os.getenv("GITHUB_ACTIONS")!="true" and os.getenv("VINCENT_CPU_PROFILE")!="github-public","private job")
    root=next(p for p in (Path.cwd(),*Path.cwd().parents)
              if (p/"experiments/vincent_unified/unified_native_child.py").is_file())
    for name,pin in PINS.items():
        f=root/name
        require(f.is_file() and not f.is_symlink() and f.resolve().is_relative_to(root.resolve()),"source path")
        b=f.read_bytes()
        require(hashlib.sha1(b"blob "+str(len(b)).encode()+bytes((0,))+b,usedforsecurity=False).hexdigest()==pin,"source binding")
    binding=hashlib.sha1(json.dumps(PINS,sort_keys=True).encode(),usedforsecurity=False).hexdigest()
    metrics["source_binding"]=binding
    with tempfile.TemporaryDirectory(prefix="vincent-unified-native-",dir="/tmp") as tmp:
        scratch=Path(tmp)
        (scratch/"config.json").write_text(json.dumps(CONFIG))
        deadline=start+CONFIG["max_seconds"]
        require(deadline-time.monotonic()>60,"session deadline")
        metrics["stage"]="CHILD"
        try:
            subprocess.run([sys.executable,"-m","experiments.vincent_unified.unified_native_child",tmp,MODE,binding,str(deadline)],
                           cwd=root,check=True,timeout=deadline-time.monotonic(),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        finally:
            partial=scratch/(MODE+".partial.jsonl")
            if partial.is_file() and not partial.is_symlink() and partial.stat().st_size<4*1024**2:
                metrics["partial"]=[json.loads(x) for x in partial.read_text().splitlines()]
            receipt=scratch/(MODE+".json")
            if receipt.is_file() and not receipt.is_symlink() and receipt.stat().st_size<4*1024**2:
                child=json.loads(receipt.read_text())
                metrics["child_status"]=child.get("status")
                metrics["child_stage"]=child.get("stage")
                metrics["child_error_type"]=child.get("error_type")
                metrics["optimizer_steps"]=child.get("optimizer_steps",0)
                if child.get("status")=="COMPLETE":
                    metrics.update(actual_model=child["actual_model"],parent_unchanged=child["parent_unchanged"],
                                   full_parameters=child["full_parameters"],tokenizer_sha256=child["tokenizer_sha256"],
                                   result=child["result"])
        require(metrics.get("child_status")=="COMPLETE" and metrics.get("parent_unchanged") is True,"child receipt")
    status=TOKEN+"_COMPLETE"
except Exception as exc:
    status=TOKEN+"_HOLD_"+metrics["stage"]+"_"+type(exc).__name__
metrics.update(elapsed_s=time.monotonic()-start,
    peak_rss_bytes=max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)*1024)
dbutils.notebook.exit(json.dumps(dict(status=status,execution_device="cpu",
    quality_claim_allowed=False,promotion_allowed=False,
    quality_gate=dict(status=status,result=metrics)),sort_keys=True,allow_nan=False))
'''


def render(mode: str, pins: dict) -> str:
    spec = SPECS[mode]
    return (TEMPLATE.replace("@DOC@", spec["doc"]).replace("@PINS@", json.dumps(pins, sort_keys=True, separators=(",", ":")))
            .replace("@CONFIG@", json.dumps(spec["config"], sort_keys=True)).replace("@MODE@", mode).replace("@TOKEN@", spec["token"]))


def main(argv=None) -> int:
    check = "--check" in (argv if argv is not None else sys.argv[1:])
    pins = import_closure()
    bad = []
    for mode, spec in SPECS.items():
        text = render(mode, pins)
        path = ROOT / spec["path"]
        if check:
            if not path.is_file() or path.read_text() != text:
                bad.append(spec["path"])
        else:
            path.write_text(text)
    if bad:
        print(json.dumps({"stale": bad}))
        return 1
    print(json.dumps({"pinned_files": len(pins), "notebooks": [s["path"] for s in SPECS.values()], "checked": check}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

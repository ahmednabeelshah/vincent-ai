"""Run a bounded CPU-native trial cycle on an authorized local checkpoint."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vincent.optimization_engine.native_frontier import NativeQueue, cycle, digest, load_panels, file_digest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--manifest-sha",required=True)
    p.add_argument("--panels",type=Path,required=True)
    p.add_argument("--panels-sha",required=True)
    p.add_argument("--state",type=Path,required=True)
    p.add_argument("--submission",type=Path)
    p.add_argument("--seconds",type=int,required=True)
    p.add_argument("--cpu-threads",type=int,default=1)
    p.add_argument("--verified-free-cpu",action="store_true",required=True)
    a=p.parse_args()
    ckpt=a.checkpoint.resolve()
    state=a.state.resolve()
    if ckpt==state or ckpt in state.parents:
        p.error("state must be outside immutable checkpoint")
    if file_digest(ckpt/"provenance_manifest.json")!=a.manifest_sha:
        p.error("checkpoint manifest mismatch")
    panels=load_panels(a.panels,a.panels_sha)
    identity=digest(["native-frontier-v1",a.manifest_sha,a.panels_sha])
    q=NativeQueue(state,identity)
    if a.submission:
        for obj in json.loads(a.submission.read_text()):
            q.submit(obj["config"],obj["source"])
    q.replenish()
    print(json.dumps(cycle(q,ckpt,a.manifest_sha,panels,seconds=a.seconds,cpu_threads=a.cpu_threads),sort_keys=True))
if __name__=="__main__":
    main()

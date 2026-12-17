"""Use standard public Linux CPU admission without importing model dependencies."""
import json
import os
import resource
from experiments.v9b_engine import resources as r
assert r.cpu_profile()=="github-public"
available=r.available_memory()
limit=min(1<<30,r.budget("github-public",available))
for bound in resource.getrlimit(resource.RLIMIT_AS):
    if bound!=resource.RLIM_INFINITY:limit=min(limit,bound)
assert limit>r.memory()["virtual"]+(256<<20)
resource.setrlimit(resource.RLIMIT_AS,(limit,limit))
affinity=sorted(os.sched_getaffinity(0))
assert affinity
os.sched_setaffinity(0,affinity[:1])
print("DEPTH_RESOURCE "+json.dumps({"available":available,"limit":limit,"cores":1}),flush=True)
from experiments.vincent_unified.learning_transfer.depth import main
main()
print("DEPTH_MEMORY "+json.dumps(r.memory()),flush=True)

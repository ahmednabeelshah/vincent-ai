"""Small stdlib-only public test admission; no native model or third-party packages."""
import argparse
import json
import os
import resource
import runpy
import sys
from experiments.v9b_engine import resources as r

p=argparse.ArgumentParser()
p.add_argument("suite",choices=("contracts","experiment"))
a=p.parse_args()
assert r.cpu_profile()=="github-public"
available=r.available_memory()
ceiling=r.budget("github-public",available)
limit=min(1<<30,ceiling)
soft,hard=resource.getrlimit(resource.RLIMIT_AS)
for bound in (soft,hard):
    if bound!=resource.RLIM_INFINITY:
        limit=min(limit,bound)
assert limit>r.memory()["virtual"]+(256<<20)
resource.setrlimit(resource.RLIMIT_AS,(limit,limit))
affinity=sorted(os.sched_getaffinity(0))
assert affinity
os.sched_setaffinity(0,affinity[:1])
print("LEARNING_RESOURCE "+json.dumps({"available":available,"limit":limit,"cores":1,"profile":"github-public"}),flush=True)
from experiments.vincent_unified.learning_acquisition import composition, gates
if a.suite=="contracts":
    composition.contracts()
    gates.contracts()
else:
    sys.argv=[sys.argv[0]]
    composition.main()
print("LEARNING_MEMORY "+json.dumps(r.memory()),flush=True)

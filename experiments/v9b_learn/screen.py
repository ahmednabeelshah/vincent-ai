"""Public exclusion and split integrity check. Run separately from training."""
import json, sys
from pathlib import Path
from experiments.v9b_next.panels import excluded, panels, prompt
from experiments.v9b_next.common import digest, cpu, catalog
from .tasks import panel, manifest
from evaluation import block_overlap

def main(dest):
    cpu()
    prior=excluded()
    prior.extend(prompt(r,m) for bank in panels().values() for r in bank
                 for m in ('both','retrieve','wrong'))
    summaries=[]
    for f in [0,1]:
        split=manifest(f)
        texts=[r.prompt for name in split for r in panel(name,f)]
        block_overlap(texts,prior)
        summaries.append(dict(fold=f,split=split,n=len(texts)))
    with dest.open('x') as file:
        json.dump(dict(identity=catalog(),development=summaries,
                       prior=digest(prior),prior_count=len(prior),private_clearance=False,
                       sealed_access=False),file,indent=2,sort_keys=True)
if __name__=='__main__':
    main(Path(sys.argv[1]))

"""Targeted source-schema regression; no repeated learning."""
import os,random,time,json,copy
from collections import Counter
from experiments.v9b_round5.hardware import start
from experiments.v9b_engine.resources import require,memory
def main():
    require(os.getenv("GITHUB_ACTIONS")=="true" and os.getenv("GITHUB_REF")=="refs/heads/research/round7-deep-neural-intelligence" and os.getenv("VINCENT_CPU_PROFILE")=="github-public","fixture only")
    t=time.monotonic();print("R7FIX_HOST",json.dumps(start()),flush=True)
    from .semantics import VARIANTS,verify
    f,v=VARIANTS["research.cost_flip"]
    rng=random.Random(7515);counts=Counter();attacks=Counter();false=Counter()
    for split,n in (("train",128),("validation",32)):
        for _ in range(n):
            r=f.generate(rng,split,v.name).to_dict()
            counts[verify(r)[0]]+=1
            if split!="train":continue
            for mode in ("answer","reference","prompt","id","side_type","return_type"):
                q=copy.deepcopy(r)
                if mode=="side_type":q["meta"]["params"]["trades"][0][0]="1"
                elif mode=="return_type":q["meta"]["params"]["trades"][0][1]=1
                else:q[mode]+=" invalid"
                attacks[mode]+=1;false[mode]+=int(verify(q)[0]=="verified")
    print("R7FIX_RESULT",json.dumps(dict(scope="targeted_cost_flip",counts=dict(counts),attacks=dict(attacks),false_admits=dict(false),private_admission=False,promotion=False)),flush=True)
    require(counts=={"verified":160} and not any(false.values()),"repair gate")
    print("R7FIX_COST",json.dumps(dict(seconds=time.monotonic()-t,**memory())),flush=True)
if __name__=="__main__":main()

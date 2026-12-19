import json,os,time,sys,unittest
from experiments.v9b_round5.hardware import start
from experiments.v9b_engine.resources import require,memory
def main(mode):
    require(os.getenv("GITHUB_ACTIONS")=="true" and os.getenv("GITHUB_REF")=="refs/heads/research/round7-deep-neural-intelligence" and os.getenv("VINCENT_CPU_PROFILE")=="github-public","public fixture only")
    t=time.monotonic();print("R7R_HOST",json.dumps(start()),flush=True)
    if mode=="semantic":
        r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName("experiments.v9b_round7_revision.test_contract"))
        require(r.wasSuccessful() and r.testsRun==3,"contracts")
        from .structured import run
    elif mode=="retention":
        from .retention import run
    else:raise ValueError("mode")
    print("R7R_RESULT",json.dumps(run(),allow_nan=False),flush=True)
    print("R7R_COST",json.dumps(dict(seconds=time.monotonic()-t,**memory())),flush=True)
if __name__=="__main__":main(*sys.argv[1:])

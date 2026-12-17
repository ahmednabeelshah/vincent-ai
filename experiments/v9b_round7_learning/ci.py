import json,os,time,unittest,sys
from experiments.v9b_round5.hardware import start
from experiments.v9b_engine.resources import require,memory

def main(mode):
    require(os.getenv("GITHUB_ACTIONS")=="true" and os.getenv("GITHUB_REF")=="refs/heads/research/round7-deep-neural-intelligence" and os.getenv("VINCENT_CPU_PROFILE")=="github-public","public fixture only")
    t=time.monotonic()
    print("R7L_HOST",json.dumps(start()),flush=True)
    if mode=="contracts":
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName("experiments.v9b_round7_learning.test_contract"))
        require(result.wasSuccessful() and result.testsRun==4,"contract failure")
        from .semantic_screen import run
    elif mode=="retention":
        from .retention_screen import run
    elif mode=="dispatch":
        from .dispatch import run
    else: raise ValueError("mode")
    print("R7L_RESULT",json.dumps(run(),allow_nan=False),flush=True)
    print("R7L_COST",json.dumps(dict(seconds=time.monotonic()-t,**memory())),flush=True)
if __name__=="__main__": main(*sys.argv[1:])

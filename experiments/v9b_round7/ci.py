import json,os,time,unittest
from experiments.v9b_round5.hardware import start
from experiments.v9b_engine.resources import require,memory

def main():
    require(os.getenv("GITHUB_ACTIONS")=="true" and os.getenv("GITHUB_REF")=="refs/heads/research/round7-deep-neural-intelligence" and os.getenv("VINCENT_CPU_PROFILE")=="github-public","isolated public runner only")
    t=time.monotonic()
    print("R7_HOST",json.dumps(start()),flush=True)
    tests=unittest.defaultTestLoader.loadTestsFromName("experiments.v9b_round7.test_cooperation")
    r=unittest.TextTestRunner(verbosity=2).run(tests)
    require(r.wasSuccessful() and r.testsRun==3,"contract failed")
    from .screen import compare
    print("R7_SCREEN",json.dumps(compare(),allow_nan=False),flush=True)
    print("R7_COST",json.dumps({"seconds":time.monotonic()-t,**memory()}))
if __name__=="__main__":
    main()

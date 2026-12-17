import json,os,time,unittest
from experiments.v9b_round5.hardware import start
from experiments.v9b_engine.resources import require,memory
def main():
    require(os.getenv("GITHUB_ACTIONS")=="true" and os.getenv("GITHUB_REF")=="refs/heads/research/round7-deep-neural-intelligence" and os.getenv("VINCENT_CPU_PROFILE")=="github-public","public fixture only")
    t=time.monotonic()
    print("R7_NATIVE_HOST",json.dumps(start()),flush=True)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName("experiments.v9b_round7_native.test_contract"))
    require(result.wasSuccessful() and result.testsRun==2,"contract failed")
    from .screen import compare
    print("R7_NATIVE_SCREEN",json.dumps(compare(),allow_nan=False),flush=True)
    print("R7_NATIVE_COST",json.dumps({"seconds":time.monotonic()-t,**memory()}))
if __name__=="__main__":
    main()

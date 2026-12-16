"""CPU-only entry point for the exact private V9B parent; run inside authorized artifact environment."""
import argparse,json,os
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--volume",type=Path,required=True)
    parser.add_argument("--threads",type=int,default=2,choices=range(1,9))
    parser.add_argument("--max-seconds",type=int,default=7200)
    a=parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    from experiments.v9b_r3.frozen_parent_diagnostic import run
    result=run(device="cpu",volume=a.volume,max_seconds=a.max_seconds,threads=a.threads)
    if result.get("execution_device")!="cpu": raise RuntimeError("Non-CPU result")
    print(json.dumps(result,sort_keys=True,allow_nan=False))

if __name__=="__main__": main()

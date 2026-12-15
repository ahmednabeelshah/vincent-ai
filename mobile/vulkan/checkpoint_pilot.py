"""Bounded real-model CPU/Vulkan parity pilot, not the original V10 quality evaluation."""
import argparse
import json
import resource
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from private_checkpoint import inventory,restore,V10_MANIFEST
from vk_backend import Vulkan

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--build",type=Path,default=Path.home()/".cache/vincent-vulkan")
    p.add_argument("--inventory-only",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.resolve().is_relative_to(args.checkpoint.resolve()):
        raise ValueError("Output must not modify the private checkpoint")
    info,_,_=inventory(args.checkpoint)
    receipt={"status":"CHECKPOINT_VERIFIED_ONLY","checkpoint":info,
             "full_evaluation_complete":False,"quality_acceptance":False,"promotion_allowed":False}
    if not args.inventory_only:
        import torch
        from model_bridge import VincentVulkanMode
        torch.set_num_threads(2)
        # On-device memory is shared. Fail early rather than risk OOM.
        meminfo=Path("/proc/meminfo").read_text()
        available=int(next(l.split()[1] for l in meminfo.splitlines() if l.startswith("MemAvailable:")))*1024
        if available<3*1024**3:raise RuntimeError("Require at least 3 GiB reported available RAM for bounded pilot")
        model,tok,info=restore(args.checkpoint)
        if len(model.peer_ids)!=27 or info["blocks"]!=56:raise ValueError("V10 scope drift")
        cases=[]
        with Vulkan(args.build) as vk,torch.inference_mode():
            for ids in ([1,2],[1,2,3,4]):
                x=torch.tensor([ids],dtype=torch.long)
                start=time.monotonic(); expected=model(x)["logits"]; cpu_seconds=time.monotonic()-start
                start=time.monotonic()
                with VincentVulkanMode(vk) as mode:
                    actual=model(x)["logits"]
                gpu_seconds=time.monotonic()-start
                torch.testing.assert_close(actual,expected,rtol=5e-4,atol=1e-4)
                if not torch.equal(actual.argmax(-1),expected.argmax(-1)):
                    raise ValueError("Greedy-token mismatch")
                if not mode.linear_calls or not mode.attention_calls:raise ValueError("Missing GPU offload")
                cases.append(dict(tokens=len(ids),max_abs_error=float((actual-expected).abs().max()),
                                  linear_calls=mode.linear_calls,attention_calls=mode.attention_calls,
                                  cpu_seconds=cpu_seconds,hybrid_seconds=gpu_seconds))
            receipt.update(status="V10_REAL_CHECKPOINT_SHORT_FORWARD_PARITY",device=vk.device,
                           hardware=vk.device_type in (1,2),dispatches=vk.dispatches,
                           cache=vk.cache_stats(),cases=cases,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x") as f:json.dump(receipt,f,indent=2,allow_nan=False)
    print(json.dumps(receipt,indent=2))
if __name__=="__main__":main()

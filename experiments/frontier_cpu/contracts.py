"""Pure component contracts. No weights, no tool execution, no provider calls."""
from __future__ import annotations
import hashlib, json, math
from pathlib import Path, PurePosixPath

class ContractError(ValueError):
    pass

def unique_object(pairs):
    out={}
    for key,value in pairs:
        if key in out:
            raise ContractError("duplicate_json_key")
        out[key]=value
    return out

def response_schema(paths):
    if not paths or len(set(paths))!=len(paths):
        raise ContractError("invalid_allowlist")
    for name in paths:
        p=PurePosixPath(name)
        if p.is_absolute() or str(p)!=name or ".." in p.parts or name in ("",".") or "\\" in name:
            raise ContractError("unsafe_path")
    return {"type":"object","required":["files"],"additionalProperties":False,
            "properties":{"files":{"type":"object","minProperties":1,"additionalProperties":False,
                "properties":{name:{"type":"string","minLength":1} for name in sorted(paths)}}}}

def validate_response(envelope, root, allowed, max_bytes=12000):
    """Return candidate source strings only; never write or execute model output."""
    response_schema(allowed)
    if not isinstance(envelope,dict) or not isinstance(envelope.get("message"),dict):
        raise ContractError("missing_message")
    content=envelope["message"].get("content")
    if not isinstance(content,str):
        raise ContractError("missing_content")
    if len(content.encode())>len(allowed)*max_bytes*6+4096:
        raise ContractError("response_too_large")
    try:
        data=json.loads(content,object_pairs_hook=unique_object)
    except json.JSONDecodeError:
        raise ContractError("invalid_json") from None
    if not isinstance(data,dict) or "files" not in data:
        raise ContractError("missing_files")
    if set(data)!={"files"} or not isinstance(data["files"],dict) or not data["files"]:
        raise ContractError("invalid_files")
    root=Path(root).resolve(strict=True)
    if not set(data["files"])<=set(allowed):
        raise ContractError("unapproved_path")
    for name,src in data["files"].items():
        p=root
        for part in PurePosixPath(name).parts:
            p=p/part
            if p.is_symlink():
                raise ContractError("symlink_component")
        if not p.is_file() or not p.resolve().is_relative_to(root):
            raise ContractError("not_existing_scoped_file")
        if not isinstance(src,str) or not src.strip() or len(src.encode())>max_bytes:
            raise ContractError("invalid_source")
        if name.endswith(".py"):
            try: compile(src,name,"exec")
            except (SyntaxError,ValueError): raise ContractError("invalid_python_syntax") from None
    return data["files"]

def safe_diagnostic(envelope, root, allowed):
    try:
        result=validate_response(envelope,root,allowed)
    except ContractError as exc:
        return {"accepted":False,"stage":str(exc)}
    return {"accepted":True,"stage":"validated_candidate_not_executed","file_count":len(result),
            "source_bytes":sum(len(x.encode()) for x in result.values())}

def feasibility(*, weight_bytes, active_read_bytes, resident_bytes, address_limit, runtime_bytes,
                disk_free, disk_reserve, target_tps, bandwidth_bytes_s, hit_ratio, mapped_whole):
    """Scenario calculator. active_read_bytes must be measured or explicitly hypothetical;
    no claim that active parameter count predicts actual read traffic."""
    ints=(weight_bytes,active_read_bytes,resident_bytes,address_limit,runtime_bytes,disk_free,disk_reserve)
    if any(type(x)!=int or x<0 for x in ints) or not weight_bytes or not active_read_bytes or active_read_bytes>weight_bytes or resident_bytes>weight_bytes:
        raise ValueError("invalid byte counts")
    if any(not math.isfinite(x) for x in (target_tps,bandwidth_bytes_s,hit_ratio)) or target_tps<=0 or bandwidth_bytes_s<=0 or not 0<=hit_ratio<=1:
        raise ValueError("invalid rate")
    # Assume caller supplies feasible working-set hit ratio; never imply it is established by capacity.
    miss_bytes=active_read_bytes*(1-hit_ratio)
    required=miss_bytes*target_tps
    mapped_bytes=(weight_bytes if mapped_whole else resident_bytes)+runtime_bytes
    return {"address_ok":mapped_bytes<=address_limit,"disk_ok":weight_bytes+disk_reserve<=disk_free,
            "resident_ok":resident_bytes+runtime_bytes<=address_limit,
            "required_storage_bytes_s":required,"transfer_only_tps":bandwidth_bytes_s/miss_bytes if miss_bytes else None,
            "minimum_required_hit_ratio":max(0.0,1-bandwidth_bytes_s/(active_read_bytes*target_tps)),
            "target_transfer_feasible":required<=bandwidth_bytes_s,"estimate_only":True,
            "non_transfer_compute_excluded":True}

def main():
    from sys import argv
    from time import perf_counter
    import unittest
    from experiments.frontier_cpu import test_contracts
    start=perf_counter()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(test_contracts))
    data={"schema_version":1,"component_only":True,"tests":result.testsRun,"failures":len(result.failures),
          "errors":len(result.errors),"success":result.wasSuccessful(),"elapsed_seconds":perf_counter()-start,
          "model_weights_downloaded":False,"gpu_used":False,"paid_compute_usd":0}
    Path(argv[1]).write_text(json.dumps(data,indent=2)+"\n")
    raise SystemExit(0 if result.wasSuccessful() else 1)

if __name__=="__main__":
    main()

import json
import pytest
import torch
from safetensors.torch import save_file,load_file
from vincent.neural_fusion.checkpoint_writer import write_checkpoint,file_sha
from vincent.neural_fusion.fusion_architecture import merge_gate

def fixture(root,rev,value):
    root.mkdir()
    file=root/"model.safetensors"
    save_file({"a":torch.tensor([value,2.]),"b":torch.tensor([3.,4.])},str(file))
    idx=root/"model.safetensors.index.json"
    idx.write_text(json.dumps({"weight_map":{"a":file.name,"b":file.name}}))
    return {"path":root,"revision":rev,"representation":"dense_unquantized","index_sha256":file_sha(idx),"shards":{file.name:file_sha(file)}}

def evidence():
    return {"revisions":["a"*40,"b"*40],**{k:True for k in ("common_ancestry_verified","tokenizer_verified","tensor_schema_verified","tensor_semantics_verified","expert_alignment_verified","numeric_format_verified","training_rights_verified","independent_validation_protocol_ready")}}

def test_roundtrip(tmp_path):
    a=fixture(tmp_path/"a","a"*40,1.);b=fixture(tmp_path/"b","b"*40,5.)
    out=tmp_path/"out"
    r=write_checkpoint([a,b],out,[1,1],evidence(),max_tensor_bytes=8,max_shard_bytes=8)
    assert r["tensor_count"]==2 and len(r["shard_sha256"])==2 and r["exact_duplicate_inputs"]==1
    i=json.loads((out/"model.safetensors.index.json").read_text())["weight_map"]
    assert torch.equal(load_file(str(out/i["a"]))["a"],torch.tensor([3.,2.]))
    assert not r["standalone_runtime_verified"]
    with pytest.raises(FileExistsError):write_checkpoint([a,b],out,[1,1],evidence())

def test_reject_unverified_corruption_and_bounds(tmp_path):
    a=fixture(tmp_path/"a","a"*40,1.);b=fixture(tmp_path/"b","b"*40,5.)
    out=tmp_path/"out"
    with pytest.raises(ValueError):write_checkpoint([a,b],out,[1,1],{})
    with pytest.raises(ValueError):write_checkpoint([a,b],out,[1,1],evidence(),max_tensor_bytes=4)
    with pytest.raises(ValueError):write_checkpoint([a,dict(b,representation="mxfp4")],out,[1,1],evidence())
    b["shards"]["model.safetensors"]="0"*64
    with pytest.raises(ValueError):write_checkpoint([a,b],out,[1,1],evidence())
    assert not out.exists()

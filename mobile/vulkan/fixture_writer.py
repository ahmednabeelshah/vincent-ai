"""Small synthetic fixture writer only; never used to save real checkpoints."""
import json
import struct
import sys
from pathlib import Path
from private_checkpoint import sha

def write_fixture(model,tok,root):
    import torch
    if sys.byteorder!="little" or not all(p.startswith("fixture/") for p in model.peer_ids):
        raise ValueError("Synthetic little-endian fixture only")
    root=Path(root)
    root.mkdir(exist_ok=False)
    state=model.state_dict()
    if sum(t.numel()*t.element_size() for t in state.values())>8*1024**2:
        raise ValueError("Synthetic fixture size cap")
    types={torch.float32:"F32",torch.int8:"I8",torch.int64:"I64"}
    entries={"__metadata__":{"format":"pt","schema":model.config["schema"]}}
    chunks=[];offset=0
    for name,t in sorted(state.items()):
        if t.dtype not in types:raise ValueError("Unsupported fixture dtype")
        raw=t.detach().cpu().contiguous().numpy().tobytes()
        entries[name]={"dtype":types[t.dtype],"shape":list(t.shape),"data_offsets":[offset,offset+len(raw)]}
        offset+=len(raw);chunks.append(raw)
    h=json.dumps(entries,separators=(",",":")).encode()
    h+=b" "*((-len(h))%8)
    shard="model-00001.safetensors"
    with (root/shard).open("xb") as f:
        f.write(struct.pack("<Q",len(h)));f.write(h)
        for raw in chunks:f.write(raw)
    (root/"config.json").write_text(json.dumps(model.config,sort_keys=True))
    (root/"model.safetensors.index.json").write_text(json.dumps({"metadata":{"total_size":offset},"weight_map":{k:shard for k in state}}))
    tok.save(root/"tokenizer.json")
    manifest=dict(schema=model.config["schema"],source_backbone=None,peer_count=len(model.peer_ids),
                  peer_ids=list(model.peer_ids),tensor_count=len(state),payload_bytes=offset,
                  shard_sha256={shard:sha(root/shard)},index_sha256=sha(root/"model.safetensors.index.json"),
                  config_sha256=sha(root/"config.json"),tokenizer_file_sha256=sha(root/"tokenizer.json"),
                  extra_provenance={"synthetic_fixture_only":True})
    (root/"provenance_manifest.json").write_text(json.dumps(manifest,sort_keys=True))

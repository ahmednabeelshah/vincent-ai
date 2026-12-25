"""Range-only Safetensors ingestion and isolated DeepSeek/Qwen expert adapters."""
from __future__ import annotations
import hashlib, json, re, urllib.error, urllib.request
from dataclasses import dataclass
from typing import Dict, Mapping, Sequence, Tuple
import torch

class RangeReadError(RuntimeError):
    pass

@dataclass(frozen=True)
class TensorDescriptor:
    name: str
    dtype: str
    shape: Tuple[int, ...]
    start: int
    end: int

@dataclass(frozen=True)
class SafetensorsIndex:
    tensors: Dict[str, TensorDescriptor]
    data_start: int
    total_size: int

@dataclass(frozen=True)
class ExtractedTensor:
    name: str
    dtype: str
    shape: Tuple[int, ...]
    data: bytes
    sha256: str
    byte_range: Tuple[int, int]

_DTYPE_BYTES = {"BOOL":1,"U8":1,"I8":1,"I16":2,"U16":2,"F16":2,"BF16":2,
 "I32":4,"U32":4,"F32":4,"I64":8,"U64":8,"F64":8,"F8_E4M3":1,
 "F8_E4M3FN":1,"F8_E5M2":1,"F8_E8M0":1,"F8_E8M0FNU":1}
_CONTENT_RANGE = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$")

class HTTPRangeSource:
    """Require exact HTTP 206 responses; never fall back to a full-object GET."""
    def __init__(self, url: str, *, timeout: float=30.0, headers: Mapping[str,str]|None=None,
                 max_range_bytes: int=128*1024*1024):
        if not url.startswith(("https://","http://")): raise ValueError("Only HTTP(S) sources are supported")
        self.url, self.timeout, self.headers = url, timeout, dict(headers or {})
        self.max_range_bytes, self.size, self.bytes_read = max_range_bytes, None, 0
    def read(self, start: int, length: int) -> bytes:
        if start < 0 or length <= 0 or length > self.max_range_bytes: raise RangeReadError("Invalid or over-budget range")
        end=start+length-1
        headers={**self.headers,"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"}
        req=urllib.request.Request(self.url,headers=headers,method="GET")
        try:
            with urllib.request.urlopen(req,timeout=self.timeout) as response:
                if response.status != 206: raise RangeReadError(f"Range ignored (HTTP {response.status}); full downloads forbidden")
                m=_CONTENT_RANGE.match(response.headers.get("Content-Range",""))
                if not m or tuple(map(int,m.groups()[:2])) != (start,end): raise RangeReadError("Incorrect or missing Content-Range")
                total=int(m.group(3))
                if self.size is not None and total != self.size: raise RangeReadError("Remote object size changed")
                if response.headers.get("Content-Encoding","identity") != "identity":
                    raise RangeReadError("Encoded range response is not byte-identical")
                content_length=response.headers.get("Content-Length")
                if content_length is not None and int(content_length) != length:
                    raise RangeReadError("Incorrect Content-Length for requested range")
                self.size=total
                data=response.read(length+1)
        except urllib.error.HTTPError as exc: raise RangeReadError(f"HTTP range failed: {exc.code}") from exc
        except urllib.error.URLError as exc: raise RangeReadError(f"HTTP range failed: {exc.reason}") from exc
        if len(data) != length: raise RangeReadError("Truncated or oversized range response")
        self.bytes_read += length
        return data

class MemoryRangeSource:
    """In-memory fixture that records exactly how many bytes were read."""
    def __init__(self,data:bytes): self.data,self.size,self.bytes_read,self.ranges=bytes(data),len(data),0,[]
    def read(self,start:int,length:int)->bytes:
        if start<0 or length<=0 or start+length>self.size: raise RangeReadError("Out-of-bounds range")
        self.bytes_read+=length; self.ranges.append((start,length)); return self.data[start:start+length]

def read_safetensors_index(source, *, max_header_bytes:int=100*1024*1024)->SafetensorsIndex:
    """Validate header JSON, dtype/shape byte counts, offsets and non-overlap."""
    prefix=source.read(0,8); header_len=int.from_bytes(prefix,"little")
    if not 0<header_len<=max_header_bytes or 8+header_len>source.size: raise RangeReadError("Invalid Safetensors header length")
    try: header=json.loads(source.read(8,header_len).decode("utf-8"))
    except (UnicodeDecodeError,json.JSONDecodeError) as exc: raise RangeReadError("Malformed Safetensors JSON header") from exc
    if not isinstance(header,dict): raise RangeReadError("Safetensors header must be an object")
    data_bytes=source.size-8-header_len; descs={}; intervals=[]
    for name,item in header.items():
        if name=="__metadata__":
            if not isinstance(item,dict): raise RangeReadError("Invalid __metadata__")
            continue
        if not isinstance(item,dict): raise RangeReadError(f"Invalid descriptor: {name}")
        dtype,shape,offsets=item.get("dtype"),item.get("shape"),item.get("data_offsets")
        if dtype not in _DTYPE_BYTES or not isinstance(shape,list) or not isinstance(offsets,list) or len(offsets)!=2:
            raise RangeReadError(f"Unsupported or malformed descriptor: {name}")
        if any(not isinstance(d,int) or d<0 for d in shape): raise RangeReadError(f"Invalid shape: {name}")
        start,end=offsets
        if not isinstance(start,int) or not isinstance(end,int) or start<0 or end<start or end>data_bytes:
            raise RangeReadError(f"Out-of-bounds offsets: {name}")
        n=1
        for d in shape: n*=d
        if n*_DTYPE_BYTES[dtype] != end-start: raise RangeReadError(f"Shape/dtype byte count mismatch: {name}")
        descs[name]=TensorDescriptor(name,dtype,tuple(shape),start,end)
        if end>start: intervals.append((start,end,name))
    intervals.sort()
    for a,b in zip(intervals,intervals[1:]):
        if b[0]<a[1]: raise RangeReadError(f"Overlapping payloads: {a[2]} and {b[2]}")
    return SafetensorsIndex(descs,8+header_len,source.size)

def extract_axis0(source,index:SafetensorsIndex,name:str,start:int,stop:int)->ExtractedTensor:
    """Read one contiguous expert slice on axis 0, not the whole shard."""
    if name not in index.tensors: raise KeyError(f"Tensor missing from shard header: {name}")
    d=index.tensors[name]
    if not d.shape or start<0 or stop<=start or stop>d.shape[0]: raise ValueError("Invalid axis-0 slice")
    row=1
    for dim in d.shape[1:]: row*=dim
    length=(stop-start)*row*_DTYPE_BYTES[d.dtype]
    absolute=index.data_start+d.start+start*row*_DTYPE_BYTES[d.dtype]
    payload=source.read(absolute,length); shape=(stop-start,)+d.shape[1:]
    return ExtractedTensor(name,d.dtype,shape,payload,hashlib.sha256(payload).hexdigest(),(absolute,absolute+length-1))

def extract_named_tensor(source,index,name):
    d=index.tensors[name]
    if not d.shape: raise ValueError("Scalar tensors are unsupported")
    return extract_axis0(source,index,name,0,d.shape[0])

def extract_indexed_tensor(name: str, weight_map: Mapping[str, str], shard_handles):
    """Extract a named tensor from its independently mapped shard."""
    shard=weight_map.get(name)
    if not isinstance(shard,str) or shard not in shard_handles:
        raise RangeReadError(f"Missing authorized range handle for {name}")
    source,index=shard_handles[shard]
    return extract_named_tensor(source,index,name)

def resolve_weight_shards(weight_map:Mapping[str,str],names:Sequence[str])->Dict[str,str]:
    out={}
    for name in names:
        shard=weight_map.get(name)
        if not isinstance(shard,str) or not shard or shard in (".","..") or "/" in shard or "\\" in shard:
            raise RangeReadError(f"Missing or unsafe shard mapping: {name}")
        out[name]=shard
    return out

# Exact E2M1 lookup and low-nibble-first ordering from DeepSeek's official inference/convert.py.
_FP4=(0.,.5,1.,1.5,2.,3.,4.,6.,0.,-.5,-1.,-1.5,-2.,-3.,-4.,-6.)
def decode_scale_bytes(raw:bytes,dtype:str,shape:Tuple[int,int])->torch.Tensor:
    b=torch.frombuffer(bytearray(raw),dtype=torch.uint8).clone()
    if dtype in ("F8_E4M3","F8_E4M3FN"): v=b.view(torch.float8_e4m3fn).float()
    elif dtype in ("F8_E8M0","F8_E8M0FNU"): v=b.view(torch.float8_e8m0fnu).float()
    elif dtype=="F32": v=torch.frombuffer(bytearray(raw),dtype=torch.float32).clone()
    else: raise ValueError(f"Unsupported DeepSeek scale dtype: {dtype}")
    if v.numel()!=shape[0]*shape[1]: raise ValueError("Scale payload shape mismatch")
    v=v.reshape(shape).contiguous()
    if not torch.isfinite(v).all() or (v<=0).any(): raise ValueError("Scales must be finite and positive")
    return v

def decode_deepseek_fp4(packed:bytes,scales:torch.Tensor,*,out_dim:int,in_dim:int)->torch.Tensor:
    """Decode packed E2M1, low nibble for even K, scale per 32 K values."""
    if out_dim<=0 or in_dim<=0 or in_dim%32 or len(packed)!=out_dim*in_dim//2: raise ValueError("Invalid FP4 dimensions/payload")
    if tuple(scales.shape)!=(out_dim,in_dim//32) or not torch.isfinite(scales).all() or (scales<=0).any():
        raise ValueError("Invalid FP4 scale matrix")
    b=torch.frombuffer(bytearray(packed),dtype=torch.uint8).clone()
    codes=torch.stack((b&15,b>>4),dim=-1).reshape(out_dim,in_dim).long()
    vals=torch.tensor(_FP4,dtype=torch.float32)[codes].reshape(out_dim,in_dim//32,32)
    result=(vals*scales.float().unsqueeze(-1)).reshape(out_dim,in_dim).contiguous()
    if not torch.isfinite(result).all(): raise ValueError("Decoded FP4 is non-finite")
    return result

def extract_deepseek_expert_projection(weight_map, shard_handles, *, layer:int, expert_id:int,
        projection:str, out_dim:int, in_dim:int, tensor_prefix:str="layers",
        expert_container:str="ffn", scale_suffix:str|None=None):
    """Read official V4 flat checkpoint keys and independently mapped scale shards."""
    if layer<0 or expert_id<0 or projection not in ("w1","w2","w3") or expert_container not in ("ffn","mlp"):
        raise ValueError("Invalid DeepSeek selector")
    weight=f"{tensor_prefix}.{layer}.{expert_container}.experts.{expert_id}.{projection}.weight"
    base=weight.removesuffix(".weight")
    candidates=[base+scale_suffix] if scale_suffix else [base+".scale",base+".weight_scale_inv"]
    present=[name for name in candidates if name in weight_map]
    if len(present)!=1: raise RangeReadError(f"Expected exactly one official scale key for {weight}, found {present}")
    scale=present[0]
    for name,shape,dtypes in ((weight,(out_dim,in_dim//2),("I8",)),
        (scale,(out_dim,in_dim//32),("F8_E4M3","F8_E4M3FN","F8_E8M0","F8_E8M0FNU"))):
        shard=weight_map.get(name)
        if not isinstance(shard,str) or shard not in shard_handles: raise RangeReadError(f"Missing shard handle for {name}")
        _,ix=shard_handles[shard]
        desc=ix.tensors.get(name)
        if desc is None or desc.shape!=shape or desc.dtype not in dtypes: raise ValueError(f"Unexpected DeepSeek descriptor: {name}")
    return extract_indexed_tensor(weight,weight_map,shard_handles),extract_indexed_tensor(scale,weight_map,shard_handles)


def decode_deepseek_expert(weight_map, shard_handles, *, layer:int, expert_id:int,
        hidden_size:int=5120, intermediate_size:int=2304, tensor_prefix:str="layers", expert_container:str="ffn", scale_suffix:str|None=None):
    specs={"w1":(intermediate_size,hidden_size,"gate_proj.weight"),
           "w3":(intermediate_size,hidden_size,"up_proj.weight"),
           "w2":(hidden_size,intermediate_size,"down_proj.weight")}
    tensors,receipts={},{}
    for proj,(out_dim,in_dim,slot) in specs.items():
        packed,scale=extract_deepseek_expert_projection(weight_map,shard_handles,layer=layer,
            expert_id=expert_id,projection=proj,out_dim=out_dim,in_dim=in_dim,tensor_prefix=tensor_prefix,
            expert_container=expert_container,scale_suffix=scale_suffix)
        decoded=decode_deepseek_fp4(packed.data,decode_scale_bytes(scale.data,scale.dtype,(out_dim,in_dim//32)),
                                    out_dim=out_dim,in_dim=in_dim)
        tensors[slot]=decoded
        receipts[slot]={"packed_sha256":packed.sha256,"scale_sha256":scale.sha256,
          "decoded_fp32_sha256":hashlib.sha256(decoded.numpy().tobytes()).hexdigest(),
          "logical_coefficients":decoded.numel()}
    return tensors,receipts



def extract_qwen4_expert(weight_map, shard_handles, *, layer:int, expert_id:int,
        num_experts:int=256, hidden_size:int=2048, intermediate_size:int=512):
    """Extract fused gate/up and down even when index maps place them in different shards."""
    prefix=f"model.language_model.layers.{layer}.mlp.experts"
    gate,down=f"{prefix}.gate_up_proj",f"{prefix}.down_proj"
    expected={gate:(num_experts,2*intermediate_size,hidden_size),
              down:(num_experts,hidden_size,intermediate_size)}
    for name,shape in expected.items():
        shard=weight_map.get(name)
        if not isinstance(shard,str) or shard not in shard_handles: raise RangeReadError(f"Missing Qwen4 shard handle: {name}")
        _,ix=shard_handles[shard]
        if name not in ix.tensors or ix.tensors[name].shape!=shape: raise ValueError(f"Unexpected Qwen4 tensor shape: {name}")
    gs,ds=weight_map[gate],weight_map[down]
    gsrc,gix=shard_handles[gs]; dsrc,dix=shard_handles[ds]
    return (extract_axis0(gsrc,gix,gate,expert_id,expert_id+1),
            extract_axis0(dsrc,dix,down,expert_id,expert_id+1))



def extracted_to_torch(item:ExtractedTensor)->torch.Tensor:
    dtypes={"BF16":torch.bfloat16,"F16":torch.float16,"F32":torch.float32,"F64":torch.float64,"I8":torch.int8,"U8":torch.uint8}
    if item.dtype not in dtypes: raise ValueError(f"Unsupported Qwen4 dtype: {item.dtype}")
    t=torch.frombuffer(bytearray(item.data),dtype=dtypes[item.dtype]).clone()
    n=1
    for d in item.shape: n*=d
    if t.numel()!=n: raise ValueError("Extracted tensor byte count mismatch")
    return t.reshape(item.shape).contiguous()

def split_qwen4_expert(gate_up:torch.Tensor,down:torch.Tensor,*,hidden_size:int=2048,intermediate_size:int=512):
    if gate_up.ndim==3 and gate_up.shape[0]==1: gate_up,down=gate_up[0],down[0]
    if tuple(gate_up.shape)!=(2*intermediate_size,hidden_size): raise ValueError("Qwen4 fused gate/up shape mismatch")
    if tuple(down.shape)!=(hidden_size,intermediate_size): raise ValueError("Qwen4 down shape mismatch")
    gate,up=gate_up.chunk(2,dim=0)
    out={"gate_proj.weight":gate.contiguous(),"up_proj.weight":up.contiguous(),"down_proj.weight":down.contiguous()}
    if not all(torch.isfinite(t).all() for t in out.values()): raise ValueError("Qwen4 tensor non-finite")
    return out


def swiglu_expert_forward(x:torch.Tensor,gate:torch.Tensor,up:torch.Tensor,down:torch.Tensor,*,swiglu_limit:float=0.0)->torch.Tensor:
    """Reference SwiGLU expert math; DeepSeek V4.1 clamps gate/up before SiLU."""
    if x.ndim<1 or gate.ndim!=2 or up.shape!=gate.shape or down.ndim!=2:
        raise ValueError("Invalid SwiGLU expert dimensions")
    if gate.shape[1]!=x.shape[-1] or down.shape[1]!=gate.shape[0]:
        raise ValueError("SwiGLU expert matrix dimensions do not compose")
    if not torch.isfinite(torch.tensor(float(swiglu_limit))) or swiglu_limit<0:
        raise ValueError("Invalid SwiGLU clamp")
    g=torch.nn.functional.linear(x,gate)
    u=torch.nn.functional.linear(x,up)
    if swiglu_limit>0:
        g=g.clamp(max=swiglu_limit)
        u=u.clamp(min=-swiglu_limit,max=swiglu_limit)
    return torch.nn.functional.linear(torch.nn.functional.silu(g)*u,down)

@dataclass(frozen=True)
class CandidateBank:
    candidate_id:str
    source_model:str
    source_revision:str
    parent_manifest_sha256:str
    tensors:Dict[str,torch.Tensor]
    tensor_hashes:Dict[str,str]
    semantic_coefficients:int
    promotable:bool=False

def build_isolated_candidate(*,candidate_id:str,source_model:str,source_revision:str,
                             tensors:Dict[str,torch.Tensor],parent_manifest:bytes|None=None,
                             parent_manifest_sha256:str|None=None)->CandidateBank:
    if not all((candidate_id,source_model,source_revision)) or not tensors:
        raise ValueError("Candidate requires identity, pinned source and tensors")
    if parent_manifest is not None:
        digest=hashlib.sha256(parent_manifest).hexdigest()
        if parent_manifest_sha256 is not None and parent_manifest_sha256 != digest:
            raise ValueError("Parent manifest bytes do not match supplied digest")
    else:
        digest=parent_manifest_sha256
        if not isinstance(digest,str) or not re.fullmatch(r"[0-9a-f]{64}",digest):
            raise ValueError("Candidate requires a verified immutable parent-manifest digest")
    copied,hashes,count={},{},0
    for name,value in tensors.items():
        if not isinstance(value,torch.Tensor) or not value.numel() or not torch.isfinite(value).all():
            raise ValueError(f"Invalid candidate tensor: {name}")
        t=value.detach().cpu().clone().contiguous(); copied[name]=t
        domain=f"{t.dtype}:{tuple(t.shape)}:".encode()
        hashes[name]=hashlib.sha256(domain+t.view(torch.uint8).numpy().tobytes()).hexdigest()
        count+=t.numel()
    return CandidateBank(candidate_id,source_model,source_revision,digest,
                         copied,hashes,count,False)

@dataclass(frozen=True)
class TokenByteAlignment:
    source_indices:torch.Tensor
    target_indices:torch.Tensor
    overlap_bytes:torch.Tensor
    total_bytes:int

@dataclass(frozen=True)
class TokenActivationPairs:
    source:torch.Tensor
    target:torch.Tensor
    sample_weights:torch.Tensor
    row_ids:Tuple[str,...]
    total_bytes:int

def align_token_byte_spans(source_pieces:Sequence[bytes],target_pieces:Sequence[bytes])->TokenByteAlignment:
    """Align different tokenizer segmentations by exact UTF-8 byte overlap, never token IDs."""
    if not source_pieces or not target_pieces or any(not isinstance(x,bytes) or not x for x in (*source_pieces,*target_pieces)):
        raise ValueError("Token byte pieces must be non-empty byte strings")
    source_text=b"".join(source_pieces); target_text=b"".join(target_pieces)
    if source_text!=target_text: raise ValueError("Source and target tokenizers do not reconstruct identical bytes")
    def spans(pieces):
        out=[]; pos=0
        for i,piece in enumerate(pieces):
            out.append((pos,pos+len(piece),i)); pos+=len(piece)
        return out
    a,b=spans(source_pieces),spans(target_pieces)
    i=j=0; si=[]; ti=[]; overlap=[]
    while i<len(a) and j<len(b):
        start=max(a[i][0],b[j][0]); end=min(a[i][1],b[j][1])
        if end>start:
            si.append(a[i][2]); ti.append(b[j][2]); overlap.append(end-start)
        if a[i][1]<=b[j][1]: i+=1
        if b[j][1]<=a[i-1][1] if i else False: j+=1
        elif j<len(b) and (i==len(a) or b[j][1]<=a[i][1]): j+=1
    if sum(overlap)!=len(source_text) or not overlap:
        raise ValueError("Token byte alignment left uncovered content")
    return TokenByteAlignment(torch.tensor(si,dtype=torch.long),torch.tensor(ti,dtype=torch.long),
        torch.tensor(overlap,dtype=torch.float32),len(source_text))

def align_token_activations(source_pieces:Sequence[bytes],target_pieces:Sequence[bytes],
        source_hidden:torch.Tensor,target_hidden:torch.Tensor,*,example_id:str)->TokenActivationPairs:
    """Build byte-overlap-weighted paired hidden rows for one example.

    Split examples into train/held-out sets before calling this function. Returned row
    IDs are unique token-overlap rows, but share the supplied example_id prefix.
    """
    if source_hidden.ndim!=2 or target_hidden.ndim!=2:
        raise ValueError("Token hidden states must be rank-2")
    if source_hidden.shape[0]!=len(source_pieces) or target_hidden.shape[0]!=len(target_pieces):
        raise ValueError("Tokenizer pieces and hidden-state rows differ")
    a=align_token_byte_spans(source_pieces,target_pieces)
    src=source_hidden.index_select(0,a.source_indices.to(source_hidden.device))
    tgt=target_hidden.index_select(0,a.target_indices.to(target_hidden.device))
    ids=tuple(f"{example_id}:{i}" for i in range(len(a.overlap_bytes)))
    return TokenActivationPairs(src,tgt,a.overlap_bytes.to(src.device),ids,a.total_bytes)


@dataclass(frozen=True)
class BridgeFit:
    weight:torch.Tensor
    bias:torch.Tensor
    train_mse:float
    heldout_mse:float
    heldout_cosine:float
    solver:str

def fit_paired_bridge(source:torch.Tensor,target:torch.Tensor,*,train_count:int,train_ids:Sequence[str],
                      heldout_ids:Sequence[str],ridge:float=1e-4,
                      sample_weights:torch.Tensor|None=None)->BridgeFit:
    if source.ndim!=2 or target.ndim!=2 or source.shape[0]!=target.shape[0]: raise ValueError("Paired activations must be rank 2")
    if source.shape[0]!=len(train_ids)+len(heldout_ids) or train_count!=len(train_ids): raise ValueError("Activation rows and IDs mismatch")
    if set(train_ids)&set(heldout_ids) or len(set(train_ids))!=len(train_ids) or len(set(heldout_ids))!=len(heldout_ids):
        raise ValueError("Calibration/held-out IDs must be unique and disjoint")
    if train_count<2 or not heldout_ids or ridge<=0: raise ValueError("Insufficient paired samples or invalid ridge")
    if not torch.isfinite(source).all() or not torch.isfinite(target).all(): raise ValueError("Activations must be finite")
    weights=torch.ones(source.shape[0],dtype=torch.float64) if sample_weights is None else sample_weights.detach().cpu().double()
    if weights.ndim!=1 or weights.numel()!=source.shape[0] or not torch.isfinite(weights).all() or (weights<=0).any():
        raise ValueError("Calibration sample weights must be finite and positive")
    x,y=source[:train_count].double(),target[:train_count].double()
    wt=weights[:train_count]; root=wt.sqrt()
    xm=(x*wt[:,None]).sum(0)/wt.sum(); ym=(y*wt[:,None]).sum(0)/wt.sum()
    xc,yc=x-xm,y-ym
    xw,yw=xc*root[:,None],yc*root[:,None]
    if train_count<=x.shape[1]:
        gram=xw@xw.T+ridge*torch.eye(train_count,dtype=x.dtype)
        alpha=torch.linalg.solve(gram,yw)
        w=alpha.T@xw
        solver="dual"
    else:
        gram=xw.T@xw+ridge*torch.eye(x.shape[1],dtype=x.dtype)
        w=torch.linalg.solve(gram,xw.T@yw).T
        solver="primal"
    b=ym-xm@w.T
    pred_train=x@w.T+b; pred_test=source[train_count:].double()@w.T+b
    truth_train,truth_test=target[:train_count].double(),target[train_count:].double()
    train_weights=wt/wt.sum(); heldout_weights=weights[train_count:]/weights[train_count:].sum()
    train_mse=((pred_train-truth_train).square().mean(1)*train_weights).sum().item()
    heldout_mse=((pred_test-truth_test).square().mean(1)*heldout_weights).sum().item()
    root_test=heldout_weights.sqrt()[:,None]
    cosine=torch.nn.functional.cosine_similarity((pred_test*root_test).flatten(),(truth_test*root_test).flatten(),dim=0).item()
    return BridgeFit(w.float().contiguous(),b.float().contiguous(),train_mse,heldout_mse,cosine,solver)

def build_matched_experiment_spec(*,dataset_manifest:bytes,evaluation_panel:bytes,
                                  prompt_manifest:bytes,seeds:Sequence[int],token_budget:int,max_cpu_hours:float,
                                  parent_manifest:bytes|None=None,parent_manifest_sha256:str|None=None):
    if not all((dataset_manifest,evaluation_panel,prompt_manifest)):
        raise ValueError("Missing immutable experiment manifests")
    if parent_manifest is not None:
        parent_sha=hashlib.sha256(parent_manifest).hexdigest()
        if parent_manifest_sha256 is not None and parent_manifest_sha256!=parent_sha:
            raise ValueError("Parent manifest bytes/digest mismatch")
    else:
        parent_sha=parent_manifest_sha256
        if not isinstance(parent_sha,str) or not re.fullmatch(r"[0-9a-f]{64}",parent_sha):
            raise ValueError("Pinned parent manifest digest required")
    if not seeds or len(set(seeds))!=len(seeds) or token_budget<=0 or max_cpu_hours<=0:
        raise ValueError("Invalid experiment budget")
    h=lambda b:hashlib.sha256(b).hexdigest()
    return {"parent_sha256":parent_sha,"dataset_sha256":h(dataset_manifest),
      "evaluation_sha256":h(evaluation_panel),"prompt_sha256":h(prompt_manifest),"seeds":list(seeds),
      "token_budget":token_budget,"max_cpu_hours":max_cpu_hours,"baseline":"27-bank-reference",
      "candidate":"28-bank-isolated-candidate","promotion_enabled":False,"hardware":"authorized-free-cpu-only",
      "required_metrics":["native_intelligence_score","task_accuracy","retention_score","routing_agreement",
        "routing_load_skew","interference_score","cpu_hours","wall_seconds","peak_rss_bytes"]}

def evaluate_matched_metrics(baseline:Dict[str,float],candidate:Dict[str,float],*,
    accuracy_tolerance:float=0.,retention_tolerance:float=0.,interference_tolerance:float=0.,
    routing_skew_tolerance:float=0.):
    required={"native_intelligence_score","task_accuracy","retention_score","routing_agreement",
      "routing_load_skew","interference_score","cpu_hours","wall_seconds","peak_rss_bytes"}
    if required-baseline.keys() or required-candidate.keys(): return {"verdict":"INCOMPLETE","promotion_enabled":False}
    checks={"native_intelligence_noninferior":candidate["native_intelligence_score"]>=baseline["native_intelligence_score"],
      "task_accuracy_noninferior":candidate["task_accuracy"]>=baseline["task_accuracy"]-accuracy_tolerance,
      "retention_noninferior":candidate["retention_score"]>=baseline["retention_score"]-retention_tolerance,
      "routing_agreement_noninferior":candidate["routing_agreement"]>=baseline["routing_agreement"],
      "routing_load_skew_noninferior":candidate["routing_load_skew"]<=baseline["routing_load_skew"]+routing_skew_tolerance,
      "interference_noninferior":candidate["interference_score"]<=baseline["interference_score"]+interference_tolerance,
      "cpu_hours_improved":candidate["cpu_hours"]<baseline["cpu_hours"],
      "wall_time_not_regressed":candidate["wall_seconds"]<=baseline["wall_seconds"],
      "peak_rss_not_regressed":candidate["peak_rss_bytes"]<=baseline["peak_rss_bytes"]}
    return {"verdict":"PASS" if all(checks.values()) else "REJECT","checks":checks,
      "promotion_enabled":False,"independent_review_and_checkpoint_CAS_required":True}

"""RTX evaluation-only continuation. No training or quality threshold changes."""
from contextlib import contextmanager, nullcontext
from collections import defaultdict
import hashlib, json, math, os, time, types
from pathlib import Path

FILES=("candidate_replies.jsonl","base_replies.jsonl","candidate_losses.jsonl","base_losses.jsonl")
EXPECTED=dict(zip(FILES,(480,246,0,0)))
MODES=("scalar","resident_scalar","resident_batch2")
TOL=1e-4

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def parse_records(raw, path):
    if raw and not raw.endswith(b"\n"):
        raise RuntimeError("partial evaluation row; refuse to overwrite")
    rows = {}
    for line in raw.splitlines():
        row = json.loads(line)
        item = row.get("item")
        loss = path.name.endswith("losses.jsonl")
        value = row.get("loss" if loss else "text")
        valid = (type(value) in (int, float) and math.isfinite(value)) if loss else isinstance(value, str)
        if not isinstance(item, str) or not item or item in rows or not valid:
            raise RuntimeError("invalid or duplicate evaluation row")
        rows[item] = value
    if len(rows) > 480:
        raise RuntimeError("unexpected record count")
    return rows


def read_records(path):
    raw = path.read_bytes() if path.exists() else b""
    return raw, parse_records(raw, path)


def journal_records(path):
    raw, rows = read_records(path)
    payloads = [raw]
    for chunk in sorted(path.with_suffix(".chunks").glob("*.jsonl")):
        payload = chunk.read_bytes()
        if chunk.stem != digest(payload):
            raise RuntimeError("evaluation chunk checksum mismatch")
        added = parse_records(payload, path)
        if set(rows) & set(added):
            raise RuntimeError("duplicate evaluation item across chunks")
        rows.update(added)
        payloads.append(payload)
    if len(rows) > 480:
        raise RuntimeError("unexpected record count")
    return b"".join(payloads), rows


def write_chunk(path, rows):
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    parse_records(payload, path)
    directory = path.with_suffix(".chunks")
    directory.mkdir(exist_ok=True)
    target = directory / (digest(payload) + ".jsonl")
    try:
        with target.open("xb") as file:
            file.write(payload)
    except FileExistsError:
        pass
    if target.read_bytes() != payload:
        raise RuntimeError("evaluation chunk readback mismatch")


def choose(results,kind):
    baseline=sum(results[a]["scalar"][kind+"_seconds"] for a in ("candidate","base"))
    choices=[(baseline,"scalar")]
    for mode in MODES[1:]:
        if all(results[a][mode][kind+"_pass"] for a in ("candidate","base")):
            sec=sum(results[a][mode][kind+"_seconds"] for a in ("candidate","base"))
            if sec<baseline*.95:
                choices.append((sec,mode))
    return min(choices)[1]

@contextmanager
def resident(rt):
    import torch
    from torch.nn import functional as F
    modules=(rt.embed,rt.head)
    old=[(m.weight,m.forward) for m in modules]
    flags=(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
    try:
        if any(w.device.type!="cpu" or w.dtype!=torch.float32 or w.requires_grad for w,_ in old):
            raise RuntimeError("expected frozen FP32 CPU endpoints")
        if rt.embed.max_norm is not None or rt.head.bias is not None:
            raise RuntimeError("unexpected endpoint structure")
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        for m,(w,_) in zip(modules,old):
            m.weight=torch.nn.Parameter(w.detach().to(rt.device,copy=True),requires_grad=False)
        def emb(m,ids):
            return F.embedding(ids.to(m.weight.device),m.weight,m.padding_idx,m.max_norm,m.norm_type,m.scale_grad_by_freq,m.sparse)
        def head(m,h):
            return F.linear(h.to(device=m.weight.device,dtype=m.weight.dtype),m.weight,m.bias)
        rt.embed.forward=types.MethodType(emb,rt.embed)
        rt.head.forward=types.MethodType(head,rt.head)
        rt.guard()
        yield
    finally:
        for m,(w,forward) in zip(modules,old):
            m.weight=w
            m.forward=forward
        torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32=flags
        torch.cuda.empty_cache()

def probes(es,tok,nba):
    if es.manifest.get("split")!="validation":
        raise RuntimeError("parity probes require validation split")
    groups=defaultdict(list)
    for it in es.items():
        ids=tok.apply_chat_template(nba.messages_for(it),tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False)
        groups[len(ids)].append(it)
    pairs=[v[:2] for _,v in sorted(groups.items()) if len(v)>=2]
    if len(pairs)<2:
        raise RuntimeError("not enough validation pairs")
    return pairs[0]+pairs[-1]

def run(*,rt,model,tok,nba,qd,data,kwargs,root,out,selected,max_new,write_json,progress,state,guard,eval_set_dir):
    import torch
    import numpy as np
    from vincent.quant.training.batched_loss import eval_same_length_losses
    if rt.device.type!="cuda" or "RTX PRO 6000" not in torch.cuda.get_device_name(rt.device) or rt.loss_impl!="chunked":
        raise RuntimeError("RTX and original chunked loss required")
    path=out/"rtx_evaluation_execution_v1.json"
    prior=json.loads(path.read_text()) if path.exists() else None
    bind={"checkpoint":selected["manifest_sha256"],"max_new_tokens":max_new,"version":1}
    initial={}
    for name in FILES:
        raw,rows=read_records(out/name)
        if prior:
            v=prior["initial"][name]
            if len(raw)<v["bytes"] or digest(raw[:v["bytes"]])!=v["sha256"] or len(rows)<v["rows"]:
                raise RuntimeError("preserved scalar recording changed")
            initial[name]=v
        else:
            if len(rows)!=EXPECTED[name]:
                raise RuntimeError("unexpected existing row count; audit before acceleration")
            initial[name]={"bytes":len(raw),"sha256":digest(raw),"rows":len(rows)}
    if prior and prior["binding"]!=bind:
        raise RuntimeError("evaluation execution binding mismatch")
    val=qd.load_eval_set(Path(root)/"data/quant/eval/frozen_validation_v1")
    items=probes(val,tok,nba)
    refs=[nba.reference_messages(i) for i in items]
    def gen(m):
        before=rt.generation_truncated
        v=rt.v5_generate(model,tok,m,max_new)
        if rt.generation_truncated!=before:
            raise RuntimeError("generation timeout; refusing partial reply")
        return v
    def loss(m):
        return rt.v5_eval_loss(model,*data.encode_chat(tok,m,None,kwargs))
    def call(mode,kind,ms):
        if mode=="resident_batch2":
            return eval_same_length_losses(rt,model,[data.encode_chat(tok,m,None,kwargs) for m in ms],max_batch_size=2)
        return [(gen if kind=="gen" else loss)(m) for m in ms]
    def timed(mode,kind,ms):
        rt.guard();torch.cuda.synchronize()
        started=time.perf_counter()
        v=call(mode,kind,ms)
        torch.cuda.synchronize();rt.guard()
        return v,time.perf_counter()-started
    results={}
    for arm in ("candidate","base"):
        results[arm]={}
        with model.disable_adapter() if arm=="base" else nullcontext():
            b,tb=timed("scalar","loss",refs)
            results[arm]["scalar"]={"loss_seconds":tb,"loss_pass":True}
            with resident(rt):
                for mode in MODES[1:]:
                    l,tl=timed(mode,"loss",refs)
                    err=float(np.max(np.abs(np.asarray(l,dtype=np.float64)-np.asarray(b,dtype=np.float64))))
                    results[arm][mode]={"loss_seconds":tl,"loss_pass":math.isfinite(err) and err<=TOL,"loss_max_abs_error":err}
        print("RTX validation preflight",arm,json.dumps(results[arm]),flush=True)
    plan={"gen":"scalar","loss":choose(results,"loss")}
    if prior:
        old=prior["plan"]
        if old.get("gen") != "scalar":
            raise RuntimeError("prior generation mode requires separate parity review")
        if set(old)!={"gen","loss"} or any(old[k] not in MODES or (k == "loss" and not all(results[a][old[k]]["loss_pass"] for a in results)) for k in old):
            raise RuntimeError("prior evaluation mode no longer passes parity")
        plan=old
    if not prior:
        write_json(path,{"binding":bind,"initial":initial,"plan":plan,"validation":results,"note":"Prior scalar replies retained; probe parity is not universal bitwise equivalence."})
    state["rtx_eval_preflight"]={"plan":plan,"validation":results,"initial":initial}
    print("RTX evaluation plan",json.dumps(plan),flush=True)
    _=guard.test
    test=qd.load_eval_set(eval_set_dir)
    items=list(test.items())
    ids={i.id for i in items}
    if len(items)!=480 or len(ids)!=480:
        raise RuntimeError("frozen test size mismatch")
    def record(name,kind,arm):
        p=out/name
        _,done=journal_records(p)
        if not set(done)<=ids:
            raise RuntimeError("record ID outside frozen test")
        pending=[i for i in items if i.id not in done]
        mode=plan[kind]
        window=16 if mode=="resident_batch2" else 1
        state.setdefault("evaluation_progress",{})[name]=len(done)
        progress(name,len(done),480)
        if not pending:
            return done
        with (model.disable_adapter() if arm=="base" else nullcontext()),(resident(rt) if mode!="scalar" else nullcontext()):
            for start in range(0,len(pending),window):
                batch=pending[start:start+window]
                ms=[(nba.messages_for if kind=="gen" else nba.reference_messages)(i) for i in batch]
                values=call(mode,kind,ms)
                if len(values)!=len(batch) or any(not isinstance(v,str) if kind=="gen" else not math.isfinite(float(v)) for v in values):
                    raise RuntimeError("invalid evaluation output")
                records=[{"item":it.id,"text":v} if kind=="gen" else {"item":it.id,"loss":float(v)}
                         for it,v in zip(batch,values)]
                write_chunk(p, records)
                done.update((it.id,v) for it,v in zip(batch,values))
                state["evaluation_progress"][name]=len(done)
                if len(done)%16==0 or len(done)==480:
                    progress(name,len(done),480)
        return done
    record(FILES[0],"gen","candidate")
    record(FILES[1],"gen","base")
    lc=record(FILES[2],"loss","candidate")
    lb=record(FILES[3],"loss","base")
    return lc,lb

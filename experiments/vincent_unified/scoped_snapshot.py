"""Lossless parent-referenced snapshots for Unified's adaptive training scope.

The caller reconstructs a verified immutable parent with the same graph and
expansion ranks. Save changed weights and moments, every optimizer clock, new
parameters, all RNG states and a committed data cursor. Untouched parent
bytes are checked and referenced, never approximated. This is a local POSIX
format, not a claim of live provider quota, publication, or science approval.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import re
import tempfile

import numpy as np
import torch

from experiments.vincent_b.stream import check, digest, view
from .snapshot import identity
from .rng_custody import validate_registry, torch_state
from .engine import valid_range
from .mode_contract import Tensor, scope

SCHEMA = "unified-parent-reference-1"
HEADER_MAX = 4 * 1024**2
MAX_BYTES = 16 * 1024**3
ID = re.compile("[0-9a-f]{64}")


def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def sha(x):
    return hashlib.sha256(canonical(x)).hexdigest()


def tuple_tree(x):
    return tuple(tuple_tree(v) for v in x) if isinstance(x,list) else x


def rng_read(streams):
    validate_registry(streams)
    legacy = np.random.get_state()
    row = dict(global_python=random.getstate(),global_torch=torch.get_rng_state().tolist(),
               global_numpy=[legacy[0],legacy[1].tolist(),*legacy[2:]],named={})
    check(len(streams)<=32 and len({id(v) for v in streams.values()})==len(streams),
          "RNG stream inventory")
    for key,s in streams.items():
        check(isinstance(key,str) and re.fullmatch("[a-zA-Z0-9_-]{1,64}",key),"RNG name")
        if isinstance(s,random.Random):
            value = ["python",s.getstate()]
        elif isinstance(s,torch.Generator) and s.device.type=="cpu":
            value = ["torch",s.get_state().tolist()]
        elif isinstance(s,np.random.Generator) and isinstance(s.bit_generator,np.random.PCG64):
            value = ["pcg64",s.bit_generator.state]
        else:
            raise ValueError("unsupported named RNG")
        row["named"][key]=value
    return row


def rng_restore(row, streams):
    validate_registry(streams)
    check(set(row)=={"global_python","global_numpy","global_torch","named"} and
          set(row["named"])==set(streams),"RNG schema")
    # Setup validation instances before applying to the real streams.
    py=random.Random(); py.setstate(tuple_tree(row["global_python"]))
    tr=torch.Generator(); tr.set_state(torch_state(row["global_torch"]))
    n=row["global_numpy"]
    check(len(n)==5 and n[0]=="MT19937" and len(n[1])==624 and
          all(type(v) is int and 0<=v<2**32 for v in n[1]),"numpy RNG state")
    legacy=(n[0],np.asarray(n[1],dtype=np.uint32),*n[2:])
    np.random.RandomState().set_state(legacy)
    for key,(kind,v) in row["named"].items():
        s=streams[key]
        if kind=="python" and isinstance(s,random.Random):
            random.Random().setstate(tuple_tree(v))
        elif kind=="torch" and isinstance(s,torch.Generator) and s.device.type=="cpu":
            torch.Generator().set_state(torch_state(v))
        elif kind=="pcg64" and isinstance(s,np.random.Generator) and isinstance(s.bit_generator,np.random.PCG64):
            np.random.PCG64().state=v
        else:
            raise ValueError("named RNG mismatch")
    random.setstate(py.getstate())
    torch.set_rng_state(tr.get_state())
    np.random.set_state(legacy)
    for key,(kind,v) in row["named"].items():
        s=streams[key]
        if kind=="python": s.setstate(tuple_tree(v))
        elif kind=="torch": s.set_state(torch_state(v))
        else: s.bit_generator.state=v


def baseline(e,parent):
    """Capture only from a newly restored, untouched, verified native parent."""
    e.ready()
    check(bool(ID.fullmatch(parent)) and e.steps==0 and not e.ranks and not getattr(e,"growth_specs",()) and not e.opt.count,
          "verified fresh base required")
    return json.loads(canonical(dict(parent=parent,graph=identity(e,parent,"0"*64),
                tensors={n:digest(p) for n,p in e.opt.params.items()})))


def _validate_ref(e, ref, parent):
    check(ref["parent"]==parent and set(ref)=={"parent","graph","tensors"},"parent reference")
    ids=identity(e,parent,"0"*64)
    base=ref["graph"]
    for k in ids:
        if k not in ("ranks","parameters","growth_specs"):
            check(canonical(ids[k])==canonical(base[k]),"base graph")
    expected=[n for n,shape in base["parameters"]]
    current_parameters=dict(ids["parameters"])
    check(not base["ranks"] and not base.get("growth_specs") and set(expected)==set(ref["tensors"]) and
          all(current_parameters.get(name)==shape for name,shape in base["parameters"]) and
          all(ID.fullmatch(x) for x in ref["tensors"].values()),"base tensor inventory")


def _saved(e,ref,clocks):
    return [n for n in e.opt.params if n in clocks or n not in ref["tensors"]]


def _check_clocks(e,steps,clocks):
    check(type(steps) is int and 0<=steps<10**12 and isinstance(clocks,dict) and
          set(clocks)<=set(e.opt.params) and bool(steps)==bool(clocks) and
          all(type(v) is int and 0<v<=steps for v in clocks.values()),"clock coverage")


def _scope(e, mode, active):
    inv=[Tensor(n,p.numel(),n in e.fast) for n,p in e.opt.params.items()]
    names=set(scope(inv,mode,active))
    check(list(n for n in e.opt.params if n in names)==active,"active scope")


def _header(e,ref,parent,plan,cursor,streams):
    _validate_ref(e,ref,parent)
    check(type(cursor) is int and 0<=cursor<10**12,"committed cursor")
    _check_clocks(e,e.steps,e.opt.count)
    saved=_saved(e,ref,e.opt.count)
    for n,p in e.opt.params.items():
        if n not in saved:
            check(digest(p)==ref["tensors"][n],"unclocked parent mutation")
    return dict(schema=SCHEMA,identity=identity(e,parent,plan),reference=sha(ref),
                saved=saved,clocks=dict(e.opt.count),steps=e.steps,mode=e.mode,
                active=list(e.active),rng=rng_read(streams),cursor=cursor)


def _size(e,doc):
    return len(canonical(doc))+1+sum(e.opt.params[n].nbytes*(3 if n in doc["clocks"] else 1)
                                     for n in doc["saved"])


def save(e,ref,parent,plan,cursor,dest,*,max_bytes,streams=None):
    e.ready()
    streams={} if streams is None else streams
    check(type(max_bytes) is int and 0<max_bytes<=MAX_BYTES,"explicit storage budget")
    doc=_header(e,ref,parent,plan,cursor,streams)
    _scope(e,doc["mode"],doc["active"])
    raw=canonical(doc)+b"\n"
    size=_size(e,doc)
    check(len(raw)<=HEADER_MAX and size<=max_bytes,"snapshot storage budget")
    h=hashlib.sha256()
    dest=Path(dest)
    with tempfile.NamedTemporaryFile(dir=dest.parent) as f:
        def append(data):
            check(f.write(data)==len(data),"short snapshot write")
            h.update(data)
        append(raw)
        for n in doc["saved"]:
            p=e.opt.params[n]
            check(valid_range(p),"nonfinite weight")
            append(view(p))
            if n in doc["clocks"]:
                m,v=e.opt.read(n)
                check(valid_range(m) and valid_range(v,True),"invalid moments")
                append(view(m));append(view(v))
                del m,v
        check(f.tell()==size,"snapshot length")
        f.flush();os.fsync(f.fileno())
        os.link(f.name,dest)
        fd=os.open(dest.parent,os.O_DIRECTORY)
        try: os.fsync(fd)
        finally: os.close(fd)
    return dict(sha256=h.hexdigest(),bytes=size,stored_tensors=len(doc["saved"]),
                referenced_tensors=len(e.opt.params)-len(doc["saved"]),
                steps=e.steps,cursor=cursor)


@torch.no_grad()
def restore(e,ref,parent,plan,src,expected,*,max_bytes,streams=None):
    """Restore only onto a fresh parent, with all named expansions recreated.
    Any failed read poisons the engine; discard it. No partial continuation.
    """
    e.ready()
    check(not e.steps and not e.opt.count,"fresh state required")
    e.busy=True
    streams={} if streams is None else streams
    check(isinstance(expected,str) and ID.fullmatch(expected),"trusted external pin")
    check(type(max_bytes) is int and 0<max_bytes<=MAX_BYTES,"explicit storage budget")
    _validate_ref(e,ref,parent)
    for n,v in ref["tensors"].items():
        check(digest(e.opt.params[n])==v,"wrong restored parent")
    with os.fdopen(os.open(src,os.O_RDONLY|os.O_NOFOLLOW),"rb") as f:
        length=os.fstat(f.fileno()).st_size
        check(0<length<=max_bytes,"snapshot size")
        raw=f.readline(HEADER_MAX)
        check(raw.endswith(b"\n"),"snapshot header")
        doc=json.loads(raw)
        check(canonical(doc)+b"\n"==raw and
              set(doc)=={"schema","identity","reference","saved","clocks","steps","mode",
                         "active","rng","cursor"} and doc["schema"]==SCHEMA and
              canonical(doc["identity"])==canonical(identity(e,parent,plan)) and
              doc["reference"]==sha(ref),"snapshot lineage")
        _check_clocks(e,doc["steps"],doc["clocks"])
        check(doc["saved"]==_saved(e,ref,doc["clocks"]) and length==_size(e,doc) and
              type(doc["cursor"]) is int and 0<=doc["cursor"]<10**12,"snapshot coverage")
        _scope(e,doc["mode"],doc["active"])
        # Full authentication before applying any bytes. Then rehash applied data.
        f.seek(0)
        check(hashlib.file_digest(f,"sha256").hexdigest()==expected,"snapshot integrity")
        f.seek(0)
        h=hashlib.sha256(f.read(len(raw)))
        def read(t, variance=False):
            b=view(t)
            check(f.readinto(b)==len(b) and valid_range(t,variance),"snapshot tensor")
            h.update(b)
            return t
        for n in doc["saved"]:
            p=read(e.opt.params[n])
            if n in doc["clocks"]:
                m,v=read(torch.empty_like(p)),read(torch.empty_like(p),True)
                e.opt.write(n,doc["clocks"][n],m,v)
                del m,v
        check(not f.read(1) and h.hexdigest()==expected,"snapshot integrity")
    try:
        e.busy=False
        e.switch(doc["mode"],doc["active"])
        rng_restore(doc["rng"],streams)
        e.steps=doc["steps"]
        e.ready()
    except BaseException:
        e.busy=True
        raise
    return doc["cursor"]

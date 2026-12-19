"""Bounded, lossless transport for a development-only NativeResearch campaign.

No network/provider, private credential, or scientific acceptance API. The
caller must hold an independently approved exclusive custody lease and pin
the returned whole-file SHA in a protected compare-and-swap registry. The
capsule includes every orphan snapshot so restarts cannot reset byte budgets.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile

SCHEMA = "vincent-native-campaign-capsule-1"
MAX_HEADER = 2 * 1024**2
MAX_CAPSULE = 1024**3 + 4*1024**2
CHUNK = 1024**2
SNAP = re.compile(r"[0-9a-f]{32}\.snapshot")
HEX = re.compile("[0-9a-f]{64}")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(doc):
    return json.dumps(doc,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def valid_pin(x):
    return isinstance(x,str) and HEX.fullmatch(x) is not None


def private_dir(p):
    p=Path(p)
    require(p.is_absolute() and p.resolve()==p and p.is_dir(),"canonical private root")
    st=p.stat()
    require(st.st_uid==os.geteuid() and not st.st_mode&0o077,"private root permissions")
    return p


def fsync_dir(p):
    fd=os.open(p,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def open_safe(p):
    f=os.fdopen(os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),"rb")
    try:
        st=os.fstat(f.fileno())
        require(stat.S_ISREG(st.st_mode) and st.st_uid==os.geteuid()
                and not st.st_mode&0o077 and st.st_nlink==1,"unsafe campaign object")
        return f
    except BaseException:
        f.close()
        raise


def file_info(p,limit):
    with open_safe(p) as f:
        n=os.fstat(f.fileno()).st_size
        require(0<n<=limit,"campaign object bound")
        h=hashlib.file_digest(f,"sha256").hexdigest()
        require(os.fstat(f.fileno()).st_size==n,"campaign object changed")
    return dict(name=p.name,bytes=n,sha256=h)


def validate_journal(raw,entries,plan,tick,max_snapshots):
    require(len(raw)<=MAX_HEADER,"journal bound")
    doc=json.loads(raw)
    require(doc.get("plan")==plan and type(doc.get("ticks")) is int
            and doc["ticks"]==tick and 1<=tick<=1024
            and doc.get("promotion_allowed") is False
            and doc.get("scientific_admission") is False
            and doc.get("status") in ("RUNNING","COMPLETE","BUDGET_STOP","INTEGRITY_STOP"),
            "campaign journal binding")
    require(isinstance(doc.get("completed"),list) and len(doc["completed"])<=8,
            "campaign completed arms")
    current=doc.get("current")
    require(current is None or isinstance(current,dict),"campaign cursor")
    by_name={e["name"]:e for e in entries}
    require(len(by_name)==len(entries) and "journal.json" in by_name,"entry inventory")
    snapshots=[e for e in entries if e["name"]!="journal.json"]
    require(len(snapshots)<=1024 and sum(e["bytes"] for e in snapshots)<=max_snapshots,
            "total snapshot budget")
    arms=doc["completed"]+([current] if current is not None else [])
    require(all(isinstance(x,dict) and type(x.get("arm")) is int and 0<=x["arm"]<8
                and type(x.get("step")) is int and 0<=x["step"]<=64 for x in arms)
            and len({x["arm"] for x in arms})==len(arms),"arm inventory")
    for a in arms:
        c=a.get("checkpoint")
        if c is None:
            require(a["step"]==0 and a is current,"missing checkpoint")
            continue
        require(isinstance(c,dict) and isinstance(c.get("file"),str)
                and SNAP.fullmatch(c["file"]) and c["file"] in by_name
                and c.get("sha256")==by_name[c["file"]]["sha256"]
                and c.get("bytes")==by_name[c["file"]]["bytes"]
                and c.get("cursor")==a["step"]==c.get("steps"),"checkpoint reference")
    return doc


def validate_header(doc,plan,expected_previous,limit):
    require(set(doc)=={"schema","plan","previous","tick","max_snapshot_bytes","files"}
            and doc["schema"]==SCHEMA and doc["plan"]==plan
            and doc["previous"]==expected_previous and valid_pin(plan)
            and (expected_previous is None or valid_pin(expected_previous)),"capsule lineage")
    require(type(doc["tick"]) is int and 1<=doc["tick"]<=1024
            and type(doc["max_snapshot_bytes"]) is int
            and 0<doc["max_snapshot_bytes"]<=limit<=1024**3,"capsule budget")
    items=doc["files"]
    require(isinstance(items,list) and 1<=len(items)<=1025,"capsule inventory")
    names=[]
    for e in items:
        require(isinstance(e,dict) and set(e)=={"name","bytes","sha256"}
                and isinstance(e["name"],str)
                and (SNAP.fullmatch(e["name"]) or e["name"]=="journal.json")
                and type(e["bytes"]) is int and e["bytes"]>0
                and valid_pin(e["sha256"]),"capsule entry")
        names.append(e["name"])
    require(names==sorted(set(names)),
            "canonical unique names")
    require("journal.json" in names and sum(e["bytes"] for e in items
            if e["name"]!="journal.json")<=doc["max_snapshot_bytes"]
            and next(e["bytes"] for e in items if e["name"]=="journal.json")<=MAX_HEADER,
            "capsule data budget")


def pack(root, dest, *, plan, previous, max_snapshot_bytes):
    root=private_dir(root)
    dest=Path(dest)
    require(dest.is_absolute() and dest.parent.resolve()==dest.parent
            and dest.parent!=root and not dest.is_relative_to(root),"separate capsule destination")
    private_dir(dest.parent)
    require(type(max_snapshot_bytes) is int and 0<max_snapshot_bytes<=1024**3,
            "explicit storage limit")
    with os.fdopen(os.open(root/"lock",os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600),"r+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        paths=list(root.iterdir())
        require(all(SNAP.fullmatch(p.name) for p in paths if p.name.endswith(".snapshot")),
                "unrecognized snapshot")
        names=sorted(p.name for p in paths if p.name=="journal.json" or SNAP.fullmatch(p.name))
        require(1<=len(names)<=1025 and "journal.json" in names,"campaign files")
        entries=[file_info(root/n,MAX_HEADER if n=="journal.json" else max_snapshot_bytes)
                 for n in names]
        with open_safe(root/"journal.json") as f:
            raw=f.read(MAX_HEADER+1)
        j=json.loads(raw)
        header=dict(schema=SCHEMA,plan=plan,previous=previous,tick=j["ticks"],
                    max_snapshot_bytes=max_snapshot_bytes,files=entries)
        validate_header(header,plan,previous,max_snapshot_bytes)
        validate_journal(raw,entries,plan,j["ticks"],max_snapshot_bytes)
        b=canonical(header)+b"\n"
        require(len(b)<=MAX_HEADER,"manifest bound")
        h=hashlib.sha256()
        with tempfile.NamedTemporaryFile(dir=dest.parent) as out:
            out.write(b);h.update(b)
            for e in entries:
                with open_safe(root/e["name"]) as f:
                    n=0;fh=hashlib.sha256()
                    while chunk:=f.read(CHUNK):
                        n+=len(chunk);require(n<=e["bytes"],"campaign object grew")
                        out.write(chunk);h.update(chunk);fh.update(chunk)
                    require(n==e["bytes"] and fh.hexdigest()==e["sha256"],"campaign object changed")
            out.flush();os.fsync(out.fileno())
            size=out.tell()
            require(size<=MAX_CAPSULE,"capsule overall bound")
            os.link(out.name,dest)  # no overwrite
            fsync_dir(dest.parent)
        return dict(sha256=h.hexdigest(),bytes=size,tick=j["ticks"],
                    snapshots=len(entries)-1,plan=plan,previous=previous)


def unpack(src,dest,*,expected,plan,previous,expected_tick,max_snapshot_bytes):
    src=Path(src);dest=Path(dest)
    require(valid_pin(expected) and type(expected_tick) is int and
            type(max_snapshot_bytes) is int and 0<max_snapshot_bytes<=1024**3,"trusted restore pin")
    private_dir(dest.parent)
    require(dest.is_absolute() and not dest.exists() and not dest.is_symlink(),"fresh restore root")
    with open_safe(src) as f:
        size=os.fstat(f.fileno()).st_size
        require(0<size<=MAX_CAPSULE,"capsule bound")
        require(hashlib.file_digest(f,"sha256").hexdigest()==expected,"capsule integrity")
        f.seek(0);raw=f.readline(MAX_HEADER)
        require(raw.endswith(b"\n"),"capsule header")
        doc=json.loads(raw)
        require(canonical(doc)+b"\n"==raw,"canonical header")
        validate_header(doc,plan,previous,max_snapshot_bytes)
        require(doc["tick"]==expected_tick and len(raw)+sum(e["bytes"] for e in doc["files"])==size,
                "capsule cursor/size")
        dest.mkdir(mode=0o700,exist_ok=False)
        try:
            h=hashlib.sha256(raw);journal=None
            for e in doc["files"]:
                n=e["bytes"];fh=hashlib.sha256()
                # Journal is the commit marker: publish it only after all snapshot bytes.
                if e["name"]=="journal.json":
                    journal=f.read(n);require(len(journal)==n,"short journal")
                    fh.update(journal);h.update(journal)
                else:
                    with os.fdopen(os.open(dest/e["name"],os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"wb") as out:
                        while n:
                            b=f.read(min(CHUNK,n));require(bool(b),"short snapshot")
                            out.write(b);fh.update(b);h.update(b);n-=len(b)
                        out.flush();os.fsync(out.fileno())
                require(fh.hexdigest()==e["sha256"],"entry integrity")
            require(not f.read(1) and h.hexdigest()==expected,"capsule integrity")
            j=validate_journal(journal,doc["files"],plan,expected_tick,max_snapshot_bytes)
            with os.fdopen(os.open(dest/"journal.json",os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"wb") as out:
                out.write(journal);out.flush();os.fsync(out.fileno())
            fsync_dir(dest);fsync_dir(dest.parent)
            for e in doc["files"]:
                require(file_info(dest/e["name"],MAX_HEADER if e["name"]=="journal.json"
                    else max_snapshot_bytes)==e,"restored bytes")
            return j
        except BaseException:
            shutil.rmtree(dest)
            raise

"""Read-only private-host admission probe. Does not create accounts or train.

Run as the proposed unprivileged researcher identity on an owner-controlled
persistent Linux host. Root must install a protected externally reviewed
admission document. Different UIDs are necessary but NOT proof of independent
people, administrator separation, cost, or scientific admission.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import stat
import time

GIB=1024**3
ROLES=("worker","verifier","data_authority","execution_authority")
PERSISTENT={"ext4","xfs","btrfs","zfs"}
PIN=re.compile("[0-9a-f]{64}")


def require(ok,message):
    if not ok:raise ValueError(message)


def pinned(x):
    return isinstance(x,str) and PIN.fullmatch(x) is not None


def validate_grant(doc,now):
    require(set(doc)=={"schema","issued_unix","expires_unix","roles","plan_sha256",
        "source_sha256","data_review_sha256","resource_review_sha256",
        "acl_review_sha256","custody_review_sha256","free_only_review_sha256",
        "snapshot_budget_bytes","threads","wall_seconds"} and
        doc["schema"]=="vincent-private-host-preflight-1","host grant schema")
    require(all(pinned(doc[k]) for k in ("plan_sha256","source_sha256","data_review_sha256",
        "resource_review_sha256","acl_review_sha256","custody_review_sha256",
        "free_only_review_sha256")),"review evidence pins")
    require(type(doc["issued_unix"]) is int and type(doc["expires_unix"]) is int
        and doc["issued_unix"]<=now<doc["expires_unix"]<=doc["issued_unix"]+86400,
        "grant expired or excessive duration")
    require(type(doc["snapshot_budget_bytes"]) is int and 0<doc["snapshot_budget_bytes"]<=GIB
        and type(doc["threads"]) is int and 1<=doc["threads"]<=4
        and type(doc["wall_seconds"]) is int and 1<=doc["wall_seconds"]<=2100,"finite resource bounds")
    rs=doc["roles"]
    require(isinstance(rs,dict) and set(rs)==set(ROLES),"distinct role inventory")
    for r in rs.values():
        require(set(r)=={"uid","root"} and type(r["uid"]) is int and r["uid"]>0
                and isinstance(r["root"],str) and Path(r["root"]).is_absolute(),"role identity")
    require(len({r["uid"] for r in rs.values()})==4,"distinct non-root UIDs")
    dirs=[Path(r["root"]) for r in rs.values()]
    require(len(set(dirs))==4 and not any(x.is_relative_to(y) for x in dirs for y in dirs if x!=y),
            "isolated nonnested role roots")
    return doc


def mount_type(path,mountinfo):
    """Require an actual local persistent filesystem, reject overlay/FUSE/tmpfs."""
    path=Path(path)
    candidates=[]
    def decode(x):
        return re.sub(r"\\([0-7]{3})",lambda m:chr(int(m.group(1),8)),x)
    for line in mountinfo.splitlines():
        left,sep,right=line.partition(" - ")
        if not sep:continue
        p=left.split();q=right.split()
        if len(p)<6 or not q:continue
        point=Path(decode(p[4]))
        if path.is_relative_to(point):
            candidates.append((len(point.parts),q[0]))
    require(bool(candidates),"mount inventory missing")
    depth=max(x[0] for x in candidates)
    kinds={k for d,k in candidates if d==depth}
    require(len(kinds)==1,"ambiguous mount")
    return next(iter(kinds))


def trusted_ancestors(path):
    # Root-owned paths only, not /tmp or a user-controlled writable parent.
    for p in path.parents:
        st=p.stat()
        require(p.resolve()==p and st.st_uid==0 and stat.S_ISDIR(st.st_mode)
                and not st.st_mode&0o022,"untrusted parent directory")


def read_grant(path):
    p=Path(path)
    require(p.is_absolute() and p.resolve()==p,"canonical grant file")
    trusted_ancestors(p)
    with os.fdopen(os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),"rb") as f:
        st=os.fstat(f.fileno())
        require(stat.S_ISREG(st.st_mode) and st.st_uid==0 and not st.st_mode&0o022
                and st.st_nlink==1 and 0<st.st_size<=16384,"root-protected grant")
        raw=f.read(16385)
        require(len(raw)==st.st_size,"grant changed")
        return json.loads(raw)


def role_access(roles,identity,facts):
    require(identity==roles["worker"]["uid"] and identity!=0,"worker identity")
    for name in ROLES:
        f=facts[name]
        require(f["owner"]==roles[name]["uid"] and f["directory"] and f["canonical"]
                and f["private_mode"],"role directory ownership/mode")
        if name=="worker":
            require(f["read"] and f["write"] and f["search"],"worker access")
        else:
            require(not(f["read"] or f["write"] or f["search"]),"authority directory accessible to worker")


def inspect(path):
    require(os.name=="posix" and Path("/proc/self/status").is_file()
            and os.environ.get("GITHUB_ACTIONS")!="true"
            and os.environ.get("VINCENT_CPU_PROFILE")!="github-public","private Linux host only")
    g=validate_grant(read_grant(path),int(time.time()))
    identity=os.geteuid()
    require(os.getuid()==identity and os.getgid()==os.getegid(),"no setuid worker")
    status=dict(line.split(":",1) for line in Path("/proc/self/status").read_text().splitlines() if ":" in line)
    require(int(status["CapEff"],16)==0 and status["NoNewPrivs"].strip()=="1",
            "unprivileged no-new-privileges worker required")
    facts={}
    mi=Path("/proc/self/mountinfo").read_text()
    for name,r in g["roles"].items():
        p=Path(r["root"]);trusted_ancestors(p)
        st=p.lstat()
        facts[name]=dict(owner=st.st_uid,directory=stat.S_ISDIR(st.st_mode),
            canonical=p.resolve()==p,private_mode=not st.st_mode&0o077,
            read=os.access(p,os.R_OK),write=os.access(p,os.W_OK),search=os.access(p,os.X_OK))
        require(mount_type(p,mi) in PERSISTENT,"persistent local POSIX filesystems required")
    role_access(g["roles"],identity,facts)
    # Enforce current memory and cgroup limits through the existing resource probe.
    from experiments.v9b_engine.resources import available_memory
    root=Path(g["roles"]["worker"]["root"])
    disk=shutil.disk_usage(root).free;mem=available_memory()
    require(disk>=12*GIB+g["snapshot_budget_bytes"] and mem>=6*GIB,"live host capacity")
    require(len(os.sched_getaffinity(0))>=g["threads"],"CPU affinity")
    q=Path("/sys/fs/cgroup/cpu.max")
    if q.is_file():
        a,b=q.read_text().split()
        require(a=="max" or int(a)>=g["threads"]*int(b),"CPU cgroup quota")
    return dict(status="HOST_TECHNICAL_PREFLIGHT_PASS",persistent_posix=True,
        distinct_uids=4,authority_access_denied=True,available_memory_bytes=mem,
        scratch_disk_free_bytes=disk,threads=g["threads"],
        independently_protected_verifier_proven=False,scientific_admission=False,
        actual_training_allowed=False,promotion_allowed=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("grant")
    a=p.parse_args()
    try:r=inspect(a.grant)
    except (OSError,ValueError,KeyError,TypeError) as exc:
        # No host paths, identities or approval contents in ordinary logs.
        r=dict(status="HOST_TECHNICAL_PREFLIGHT_HOLD",error_type=type(exc).__name__,
               scientific_admission=False,actual_training_allowed=False,promotion_allowed=False)
    print(json.dumps(r,sort_keys=True))
    return 0 if r["status"].endswith("_PASS") else 1


if __name__=="__main__":raise SystemExit(main())

"""Public Linux ACL integration probe, ran as disposable numeric test UID only."""
import json
import os
from pathlib import Path
import sys
from autonomous_host import role_access, ROLES, trusted_ancestors

base=Path(sys.argv[1])
assert os.geteuid()==23001 and os.getuid()==23001
status=dict(line.split(":",1) for line in Path("/proc/self/status").read_text().splitlines() if ":" in line)
assert status["NoNewPrivs"].strip()=="1" and int(status["CapEff"],16)==0
roles={n:dict(uid=23001+i,root=str(base/n)) for i,n in enumerate(ROLES)}
facts={}
for n,r in roles.items():
    p=Path(r["root"]);trusted_ancestors(p);st=p.lstat()
    facts[n]=dict(owner=st.st_uid,directory=p.is_dir(),canonical=p.resolve()==p,
        private_mode=not st.st_mode&0o077,read=os.access(p,os.R_OK),
        write=os.access(p,os.W_OK),search=os.access(p,os.X_OK))
    if n!="worker":
        try:
            (p/"synthetic.txt").read_bytes()
            raise AssertionError("read permitted")
        except PermissionError:pass
        try:
            with (p/"forbidden.txt").open("xb") as f:f.write(b"forbidden")
            raise AssertionError("write permitted")
        except PermissionError:pass
role_access(roles,os.geteuid(),facts)
with (base/"worker"/"permitted.txt").open("xb") as f:f.write(b"synthetic")
print("ACTUAL_OS_ACL_FIXTURE",json.dumps(dict(worker_nonroot=True,no_new_privileges=True,
    distinct_uids=4,authority_read_denials=3,authority_write_denials=3,
    public_synthetic=True,actual_private_identity_verified=False,scientific_admission=False)))

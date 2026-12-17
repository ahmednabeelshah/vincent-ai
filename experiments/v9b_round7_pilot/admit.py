"""Authenticated owner-grant checks. No self-issued grants or compute submission."""
import hashlib,json,time,re,os
from pathlib import Path
from experiments.v9b_round7_origin.admission import blockers
VOLUME=Path("/Volumes/workspace/default/vincent_checkpoints")
PARENT_ID="d5a2caae655187f9d485d38d72ac397cac5a9629e378fd66b9b6b0f1a865af30"
RECOVERY_SOURCE="6db5c58ba9934ed15349f58e2bb8966a5efaa049"
def require(ok,msg):
    if not ok:raise ValueError(msg)
def sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def digest(doc):
    return hashlib.sha256(json.dumps(doc,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def private():
    require(os.getenv("GITHUB_ACTIONS")!="true" and os.getenv("VINCENT_CPU_PROFILE")!="github-public" and VOLUME.is_dir(),"private executor")
def grant_checks(g,entry_sha,kind,now):
    require(g.get("approval_type")=="owner-databricks-secret-acl-v1" and g.get("kind")==kind and g.get("entry_sha256")==entry_sha,"entry admission")
    require(type(g.get("issued")) is int and type(g.get("expires")) is int and g["issued"]<=now<g["expires"]<=g["issued"]+7200,"expired admission")
    require(all(g.get(k) is True for k in ("free_only_verified","owner_reviewed","private_acl_verified","single_writer_verified","both_registries_idle_at_admission","ci_verified")),"owner evidence")
    require(bool(re.fullmatch("[a-f0-9]{40}",g.get("source",""))),"source commit")
    if kind=="pilot":
        require(not blockers(g["plan"]) and g["plan"]["entry_commit"]==g["source"],"scientific admission")
        require(g["plan"]["parent_manifest_digest"]==PARENT_ID and g["plan"]["updates_per_arm"]==4,"fixed parent and pilot")
        # Separate source binding, no silent use of an unreviewed implementation.
        require(g.get("native_recovery_source")==RECOVERY_SOURCE and g.get("exact_adapter_verified") is True,"engine integration")
        require(type(g.get("conservative_forecast_s")) in (float,int) and 0<g["conservative_forecast_s"]<=2100,"forecast")
        require(6*1024**3<=g["github_admission"]["remaining_transfer_bytes"]<=10*1024**3,"transfer bound")
        require(g["volume_admission"]["remaining_bytes"]>=2*1024**3,"volume capacity")
    return True
def open_grant(dbutils,entry,kind):
    private();key="round7-"+kind+"-admission"
    def read():return json.loads(dbutils.secrets.get("vincent-backup",key))
    g=read();pin=sha(entry);grant_checks(g,pin,kind,time.time());start=time.monotonic()
    def lease():
        require(time.monotonic()-start<2400 and read()==g,"lease or time bound")
        grant_checks(g,pin,kind,time.time())
    return g,lease
def private_file(relative,expected,limit=32*1024**2):
    require(isinstance(relative,str) and not relative.startswith("/") and ".." not in Path(relative).parts,"private path")
    p=VOLUME/relative
    require(p.is_file() and not any(x.is_symlink() for x in (p,*p.parents) if x==VOLUME or VOLUME in x.parents)
            and 0<p.stat().st_size<=limit and sha(p)==expected,"private file identity")
    return p

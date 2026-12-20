"""POSIX-backed content-addressed checkpoint store and single-writer leases."""
import fcntl, hashlib, json, os, secrets, stat, time
from pathlib import Path

def _secure_dir(path):
    p=Path(path)
    if not p.is_absolute() or p != p.resolve() or p.is_symlink(): raise ValueError("CUSTODY_ROOT_NOT_CANONICAL")
    p.mkdir(parents=True,exist_ok=True,mode=0o700)
    s=p.stat()
    if not stat.S_ISDIR(s.st_mode) or s.st_uid!=os.geteuid() or stat.S_IMODE(s.st_mode)&0o077: raise ValueError("CUSTODY_ROOT_PERMISSIONS")
    return p

def _atomic(path,data):
    tmp=path.with_name(path.name+".tmp-"+secrets.token_hex(8))
    fd=os.open(tmp,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    try:
        with os.fdopen(fd,"wb") as f: f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
        d=os.open(path.parent,os.O_RDONLY)
        try: os.fsync(d)
        finally: os.close(d)
    finally:
        try: tmp.unlink()
        except FileNotFoundError: pass

class CheckpointCAS:
    def __init__(self,root): self.root=_secure_dir(Path(root)); self.objects=_secure_dir(self.root/"objects")
    def put(self,data):
        if type(data) is not bytes or not data: raise ValueError("INVALID_CHECKPOINT_BYTES")
        key=hashlib.sha256(data).hexdigest(); folder=_secure_dir(self.objects/key[:2]); path=folder/key[2:]
        if path.exists():
            if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest()!=key: raise ValueError("CAS_CORRUPTION")
            return key
        _atomic(path,data)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=key: raise ValueError("CAS_READBACK_MISMATCH")
        return key
    def get(self,key):
        if type(key) is not str or len(key)!=64 or any(c not in "0123456789abcdef" for c in key): raise ValueError("INVALID_CAS_DIGEST")
        p=self.objects/key[:2]/key[2:]
        if p.is_symlink() or not p.is_file(): raise FileNotFoundError("CAS_OBJECT_MISSING")
        b=p.read_bytes()
        if hashlib.sha256(b).hexdigest()!=key: raise ValueError("CAS_CORRUPTION")
        return b

class ExecutionLease:
    def __init__(self,root,name,ttl_seconds=900,clock=None):
        self.root=_secure_dir(Path(root))
        if not name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_." for c in name): raise ValueError("INVALID_LEASE_NAME")
        if type(ttl_seconds) is not int or not 10<=ttl_seconds<=86400: raise ValueError("INVALID_LEASE_TTL")
        self.name,self.ttl,self.clock=name,ttl_seconds,clock or time.time
        self.path=self.root/(name+".lease"); self.fd=self.token=None
    def acquire(self,owner):
        if not owner or self.fd is not None: raise ValueError("INVALID_LEASE_OWNER")
        fd=os.open(self.path,os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600)
        try: fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: os.close(fd); raise RuntimeError("EXECUTION_LEASE_HELD") from None
        now=int(self.clock()); token=secrets.token_hex(24)
        row={"schema":"vincent-execution-lease-v1","owner":owner,"token_sha256":hashlib.sha256(token.encode()).hexdigest(),"issued_at":now,"expires_at":now+self.ttl,"pid":os.getpid()}
        _atomic(self.path,json.dumps(row,sort_keys=True,separators=(",",":")).encode())
        self.fd,self.token=fd,token
        return {"lease_id":self.name,"token":token,"issued_at":now,"expires_at":now+self.ttl}
    def _read(self): return json.loads(self.path.read_text("utf-8"))
    def renew(self,token):
        if self.fd is None or not secrets.compare_digest(token or "",self.token or ""): raise ValueError("LEASE_TOKEN_MISMATCH")
        row=self._read(); now=int(self.clock())
        if now>=row["expires_at"]: raise RuntimeError("LEASE_EXPIRED")
        row["issued_at"],row["expires_at"]=now,now+self.ttl
        _atomic(self.path,json.dumps(row,sort_keys=True,separators=(",",":")).encode())
        return row["expires_at"]
    def release(self,token):
        if self.fd is None or not secrets.compare_digest(token or "",self.token or ""): raise ValueError("LEASE_TOKEN_MISMATCH")
        if self._read()["token_sha256"]!=hashlib.sha256(self.token.encode()).hexdigest(): raise RuntimeError("LEASE_CUSTODY_MISMATCH")
        _atomic(self.path,b'{"released":true}')
        fcntl.flock(self.fd,fcntl.LOCK_UN); os.close(self.fd); self.fd=self.token=None

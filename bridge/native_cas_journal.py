"""Native Journal + CAS custody, opt-in; no production or provider activation.

A private caller must supply a freshly admitted FilesStore (or explicitly
approved backend) and an independent, exclusive root registry. POSIX fixtures
cannot establish provider capacity or an actual-model continuation.
"""
from pathlib import Path
import os
import shutil
import sqlite3
import tempfile

from bridge import checkpoint_cas_v2 as cas
from experiments.v9b_engine.checkpoint import Journal
from safetensors import SafetensorError
from experiments.v9b_engine.workload import tensors


class RootRegistry:
    """Durable CAS root pins on an independently protected POSIX filesystem.

    No mutable 'latest' pointer or deletes. An atomic expected-root append
    prevents divergent continuation and duplicate commitment. For real runs
    the owner must admit persistent, private SQLite storage and writer ACL.
    Do not assume Databricks FUSE supports SQLite/WAL or POSIX locking.
    """
    def __init__(self, root, *, binding, parent, source):
        root = Path(root)
        cas.check(root.is_absolute() and root.resolve()==root and root.is_dir()
              and root.stat().st_uid==os.geteuid() and not root.stat().st_mode & 0o077,
              "exclusive private registry root")
        cas.check(cas.valid_id(binding) and cas.valid_id(parent) and cas.SOURCE.fullmatch(source),
                  "registry lineage")
        self.lineage=(binding,parent,source)
        db=root/"roots.sqlite"
        for f in (db, *(root/("roots.sqlite"+x) for x in ("-wal","-shm","-journal"))):
            if f.exists() or f.is_symlink():
                cas.check(f.is_file() and not f.is_symlink() and f.stat().st_uid==os.geteuid()
                          and not f.stat().st_mode & 0o077 and f.stat().st_nlink==1,"unsafe root registry")
        # Creating the complete DB under a protected umask avoids exposing root pins.
        old=os.umask(0o077)
        try:
            self.db=sqlite3.connect(db,timeout=30,isolation_level=None)
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.executescript("""
            CREATE TABLE IF NOT EXISTS lineage(id INTEGER PRIMARY KEY CHECK(id=1),
                binding TEXT NOT NULL,parent TEXT NOT NULL,source TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS roots(step INTEGER PRIMARY KEY,
                root TEXT UNIQUE NOT NULL, previous TEXT);
            """)
            self.db.execute("INSERT OR IGNORE INTO lineage VALUES(1,?,?,?)",self.lineage)
            cas.check(self.db.execute("SELECT binding,parent,source FROM lineage").fetchone()==self.lineage,
                      "foreign root registry")
        finally:
            os.umask(old)

    def pins(self):
        return self.db.execute("SELECT step,root FROM roots ORDER BY step DESC").fetchall()

    def append(self, step, key, previous):
        cas.check(type(step) is int and step>0 and cas.valid_id(key)
                  and (previous is None or cas.valid_id(previous)), "invalid root pin")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            known=self.db.execute("SELECT root,previous FROM roots WHERE step=?",(step,)).fetchone()
            if known is not None:
                cas.check(known==(key,previous),"conflicting checkpoint root")
            else:
                latest=self.db.execute("SELECT step,root FROM roots ORDER BY step DESC LIMIT 1").fetchone()
                cas.check((latest is None and previous is None) or
                          (latest is not None and latest[1]==previous and latest[0]<step),
                          "root admission changed")
                self.db.execute("INSERT INTO roots VALUES(?,?,?)",(step,key,previous))
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        cas.check(self.db.execute("SELECT root,previous FROM roots WHERE step=?",(step,)).fetchone()==
                  (key,previous),"registry readback")

    def close(self):
        self.db.close()


def upper_envelope(tr):
    """Conservative logical bound before local save. Actual CAS charges exact bytes."""
    sizes=[p.nbytes for p in tr.params.values()]
    cas.check(bool(sizes) and all(type(n) is int and n>0 for n in sizes),"native parameter inventory")
    # Include all potential optimizer moments, headers, clocks, metadata and RNG.
    logical=3*sum(sizes)+16*1024**2+1024*len(sizes)
    # Worst tensor extent objects plus per-shard headers and native metadata.
    objects=3*sum(((n+cas.CHUNK-1)//cas.CHUNK) for n in sizes)+2*len(sizes)+16
    manifest=2*1024**2+objects*200
    return logical,objects,manifest


class CASJournal(Journal):
    """Opt-in durable native Journal, retaining all previous immutable remote roots.

    Restoration from a corrupted latest root can select a verified older root;
    further publication is then forbidden until separately reviewed rollback.
    Only a registered, fully verified remote root is authoritative after crash.
    """
    def __init__(self,path,binding,*,parent,source,store,budget,registry,lease_check,
                 expected_buffers,keep=2):
        super().__init__(path,binding,keep=keep)
        cas.check(registry.lineage==(binding,parent,source) and callable(lease_check)
                  and cas.valid_id(expected_buffers), "native registry/lease/buffer binding")
        # A FilesStore uses its independently admitted mutable budget exactly.
        cas.check(not hasattr(store,"budget") or store.budget is budget,"foreign admission budget")
        self.parent,self.source,self.store,self.budget=parent,source,store,budget
        self.registry,self.lease_check,self.expected_buffers=registry,lease_check,expected_buffers
        self.previous=None
        self.rollback=False
        self.publications=[]
        self.restored=False
        self.poisoned=False

    def require_lease(self):
        cas.admit(self.lock is not None and self.lease_check() is True, "private lease unavailable")

    def buffer_check(self,tr):
        # SegmentedTrainer wraps JournalTrainer; plain native Trainer has .m.
        model=getattr(getattr(tr,"trainer",tr),"m",None)
        cas.check(model is not None and tensors(model.named_buffers())==self.expected_buffers,
                  "immutable parent buffers changed")

    def restore(self,tr):
        self.require_lease()
        self.buffer_check(tr)
        cas.check(not self.restored and not tr.completed and not tr.opt.count,
                  "fresh native restore required")
        # Never silently select a stale local generation left before pinning.
        # Caller uses a fresh private scratch root on interruption.
        cas.check(not self.generations(),"use fresh local journal with protected root pins")
        pins=self.registry.pins()
        if not pins:
            result=super().restore(tr)
            self.restored=True
            return result
        failed=[]
        for step,key in pins:
            candidate=None
            try:
                candidate,doc=cas.restore(self.store,key,self.path,binding=self.identity,
                    parent=self.parent,source=self.source,budget=self.budget)
            except cas.Integrity:
                failed.append(key)
                continue
            # Provider/capacity failures propagate, never label them corruption.
            try:
                cas.check(doc["step"]==step,"registered step mismatch")
                self.verify(tr,candidate)
            except (ValueError, TypeError, KeyError, OSError, SafetensorError):
                shutil.rmtree(candidate)  # newly restored local copy only
                failed.append(key)
                continue
            result=super().restore(tr)
            self.buffer_check(tr)
            self.previous=key
            self.rollback=bool(failed)
            self.restored=True
            return result
        raise cas.Integrity("no native verified pinned checkpoint")

    def save(self,tr,metadata,*,fault=None):
        self.require_lease()
        cas.admit(self.restored and not self.rollback and not self.poisoned,"restore or independently reviewed rollback required")
        self.buffer_check(tr)
        logical,objects,manifest=upper_envelope(tr)
        cas.admit(self.budget.storage>=logical+manifest and self.budget.objects>=objects and
                  self.budget.manifest>=manifest and self.budget.transfer>=3*logical+4*manifest and
                  self.budget.scratch>=2*logical and shutil.disk_usage(self.path).free>=2*logical,
                  "native publication/restore envelope not admitted")
        current=self.registry.pins()
        cas.check((current[0][1] if current else None)==self.previous,"registry advanced")
        # Any failure from local save through durable pin forbids advancing this
        # in-memory trainer. Reopen a fresh trainer from the last committed pin.
        self.poisoned=True
        try:
            generation=super().save(tr,metadata,fault=fault)
            self.verify(tr,generation)
            actual=sum(p.stat().st_size for p in generation.iterdir())
            cas.admit(actual<=logical and actual<=self.budget.scratch,"native save exceeded envelope")
            self.budget.scratch-=actual
            # A separate scratch restore is mandatory before durable registration.
            # All remotely committed objects are immutable; scratch is disposable.
            with tempfile.TemporaryDirectory(dir=self.path,prefix=".cas-proof-") as tmp:
                self.require_lease()
                key,restored,receipt=cas.publish_and_restore(self.store,generation,Path(tmp),
                    binding=self.identity,parent=self.parent,source=self.source,
                    previous=self.previous,budget=self.budget)
                self.verify(tr,restored)
                self.require_lease()
                self.buffer_check(tr)
                self.registry.append(tr.completed,key,self.previous)
        except BaseException:
            tr.bad=True
            raise
        self.previous=key
        self.poisoned=False
        self.publications.append(dict(step=tr.completed,root=key,**receipt))
        return generation

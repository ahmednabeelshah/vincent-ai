"""CPU-only durable native-weight frontier prototype. No automatic publication.

Inputs are pinned, locally authorized token panels. Never synthesize training data
or count queue submissions as completed experiments. Each trial restores the
same candidate independently and updates trainable native parameters in RAM.
"""
from __future__ import annotations
import hashlib
import json
import math
import sqlite3
import time
from pathlib import Path

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def validate_config(config):
    if set(config) != {"lr", "steps", "scope", "seed"}:
        raise ValueError("unknown hypothesis fields")
    if isinstance(config["lr"], bool) or not isinstance(config["lr"], (int, float)) or not 0 < config["lr"] <= .001:
        raise ValueError("invalid learning rate")
    if type(config["steps"]) is not int or not 1 <= config["steps"] <= 256:
        raise ValueError("invalid training steps")
    if config["scope"] not in ("head", "all_trainable") or type(config["seed"]) is not int or not 0 <= config["seed"] < 2**32:
        raise ValueError("invalid scope/seed")

class NativeQueue:
    """SQLite transactions provide durable dedup and exclusive per-trial claims.
    Interrupted claims are explicit holds, never silently counted or retried.
    Use one executor per SQLite database on a filesystem supporting locks.
    """
    def __init__(self, path, identity):
        self.identity = identity
        self.db = sqlite3.connect(path, timeout=30)
        self.db.execute("CREATE TABLE IF NOT EXISTS trials (id TEXT PRIMARY KEY, identity TEXT, config TEXT, source TEXT, status TEXT, result TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS generation_cursor (identity TEXT PRIMARY KEY, cursor INTEGER NOT NULL)")
        self.db.commit()
    def submit(self, config, source):
        validate_config(config)
        if not isinstance(source, str) or not source or len(source) > 128:
            raise ValueError("invalid source label")
        config = dict(config)
        config["lr"] = float(config["lr"])
        key = digest([self.identity, config])
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO trials VALUES (?,?,?,?,?,NULL)",
                            (key, self.identity, json.dumps(config, sort_keys=True), source, "PENDING"))
        return key
    def claim(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            row = self.db.execute("SELECT id,config FROM trials WHERE identity=? AND status='PENDING' ORDER BY rowid LIMIT 1", (self.identity,)).fetchone()
            if row:
                self.db.execute("UPDATE trials SET status='RUNNING' WHERE id=?", (row[0],))
            self.db.commit()
            return (row[0], json.loads(row[1])) if row else None
        except BaseException:
            self.db.rollback()
            raise
    def finish(self, key, result):
        status = result["status"]
        if status not in ("PASS", "REJECTED", "INCONCLUSIVE", "HOLD"):
            raise ValueError("invalid receipt")
        with self.db:
            changed = self.db.execute("UPDATE trials SET status=?,result=? WHERE id=? AND identity=? AND status='RUNNING'",
                                      (status,json.dumps(result,allow_nan=False,sort_keys=True),key,self.identity)).rowcount
            if changed != 1:
                raise ValueError("missing exclusive claim")
    def replenish(self, limit=100):
        if type(limit) is not int or not 1 <= limit <= 10000:
            raise ValueError("bounded submission block")
        rows = self.db.execute("SELECT config,status,result FROM trials WHERE identity=? AND result IS NOT NULL", (self.identity,)).fetchall()
        # Exploit validated positive outcomes and explore a deterministic lattice.
        winners = [json.loads(c) for c,s,r in rows if s=="PASS"]
        candidates = []
        for c in winners:
            for mult in (.8,1.2):
                candidates.append(dict(c,lr=min(.001,c["lr"]*mult)))
        prior = self.db.execute("SELECT cursor FROM generation_cursor WHERE identity=?", (self.identity,)).fetchone()
        cursor = prior[0] if prior else 0
        before = self.db.total_changes
        for c in candidates:
            self.submit(c,"internal-result-guided")
            if self.db.total_changes-before >= limit: return self.db.total_changes-before
        # Mixed-radix generation permits incremental million-scale enumeration
        # without materializing or revisiting the earlier lattice.
        size = 10000*32*2*61
        while cursor < size and self.db.total_changes-before < limit:
            seed, rem=divmod(cursor,32*2*61)
            step, rem=divmod(rem,2*61)
            scope, i=divmod(rem,61)
            self.submit(dict(lr=10**(-6+i/20),steps=8*(step+1),scope=("head","all_trainable")[scope],seed=seed),"internal-exploration")
            cursor+=1
        added=self.db.total_changes-before
        with self.db:
            self.db.execute("INSERT INTO generation_cursor VALUES (?,?) ON CONFLICT(identity) DO UPDATE SET cursor=MAX(cursor,excluded.cursor)",(self.identity,cursor))
        return added
    def readiness(self, config):
        """Exploration gate only. No independent evidence or promotion claimed."""
        validate_config(config)
        comparable=[]
        for raw, result in self.db.execute("SELECT config,result FROM trials WHERE identity=? AND result IS NOT NULL",(self.identity,)):
            c=json.loads(raw)
            if all(c[k]==config[k] for k in ("lr","steps","scope")):
                comparable.append((c["seed"],json.loads(result)))
        measured=[r for _,r in comparable if r.get("actual_model") is True and r.get("completed_updates")==config["steps"]]
        # Conservative first gate: every measured replicate agrees, at least five
        # independent seeded training trajectories. Formal held-out statistics
        # and frozen-candidate validation are separate and still required.
        ready=len(measured)>=5 and len(measured)==len(comparable) and all(r.get("status")=="PASS" and r.get("forgetting_count")==0 for r in measured)
        return dict(status="READY_FOR_INDEPENDENT_VALIDATION" if ready else "HOLD",replicates=len(measured),promotion_allowed=False)
    def summary(self):
        return dict(self.db.execute("SELECT status,count(*) FROM trials WHERE identity=? GROUP BY status",(self.identity,)).fetchall())

def load_panels(path, expected_sha):
    if file_digest(path) != expected_sha:
        raise ValueError("panel digest mismatch")
    panels = json.loads(Path(path).read_text())
    if set(panels) != {"train","development","retention","independent"}:
        raise ValueError("four distinct panels required")
    seen = set()
    for name, rows in panels.items():
        if not isinstance(rows,list) or not rows:
            raise ValueError("empty panel: "+name)
        for row in rows:
            if not isinstance(row,list) or len(row)<2 or any(type(x) is not int or x<0 for x in row):
                raise ValueError("invalid token sequence")
            key = tuple(row)
            if key in seen:
                raise ValueError("duplicate sequence across panels")
            seen.add(key)
    return panels

def native_trial(checkpoint, expected_manifest_sha, panels, config, cpu_threads=1):
    """Actual paired native training trial; no disk weight writes, no promotion."""
    validate_config(config)
    import torch
    from vincent.neural_fusion.vincent_native.architecture import load_vincent_checkpoint
    manifest = Path(checkpoint)/"provenance_manifest.json"
    if file_digest(manifest) != expected_manifest_sha:
        raise ValueError("checkpoint manifest mismatch")
    t0=time.perf_counter()
    torch.set_num_threads(max(1, min(int(cpu_threads), __import__("os").cpu_count() or 1)))
    torch.manual_seed(config["seed"])
    model, _, _ = load_vincent_checkpoint(Path(checkpoint))
    model.cpu()
    for rows in panels.values():
        if any(len(x)>model.max_seq_len or max(x)>=model.vocab_size for x in rows):
            raise ValueError("panel token or sequence out of range")
    def evaluate(rows):
        model.eval()
        loss=0.; correct=[]
        with torch.inference_mode():
            for row in rows:
                x=torch.tensor([row],dtype=torch.long)
                logits=model(x)["logits"][:,:-1,:]
                target=x[:,1:]
                loss += float(torch.nn.functional.cross_entropy(logits.reshape(-1,model.vocab_size),target.reshape(-1),reduction="sum"))
                correct.extend((logits.argmax(-1)==target).flatten().tolist())
        if not math.isfinite(loss):
            raise ValueError("nonfinite evaluation")
        return loss/len(correct),correct
    old_dev, old_bits=evaluate(panels["development"])
    old_ret, old_ret_bits=evaluate(panels["retention"])
    params=[p for n,p in model.named_parameters() if p.requires_grad and (config["scope"]=="all_trainable" or n.startswith("lm_head."))]
    if not params: raise ValueError("no trainable native parameters")
    selected={id(p) for p in params}
    for p in model.parameters():
        if id(p) not in selected: p.requires_grad_(False)
    opt=torch.optim.AdamW(params,lr=config["lr"])
    rng=__import__("random").Random(config["seed"])
    model.train()
    updates=0
    for _ in range(config["steps"]):
        model.zero_grad(set_to_none=True)
        row=panels["train"][rng.randrange(len(panels["train"]))]
        x=torch.tensor([row],dtype=torch.long)
        loss=model(x,labels=x)["loss"]
        if not torch.isfinite(loss): raise ValueError("nonfinite training loss")
        loss.backward()
        if not any(p.grad is not None and bool(torch.any(p.grad!=0)) for p in params):
            raise ValueError("no nonzero native gradients")
        if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in params):
            raise ValueError("nonfinite gradient")
        opt.step()
        updates+=1
    new_dev,new_bits=evaluate(panels["development"])
    new_ret,new_ret_bits=evaluate(panels["retention"])
    forgetting=sum(a and not b for a,b in zip(old_ret_bits,new_ret_bits))
    delta=(sum(new_bits)-sum(old_bits))/len(old_bits)
    status="PASS" if delta>0 and forgetting==0 and new_dev<old_dev and new_ret<=old_ret else "REJECTED"
    if file_digest(manifest)!=expected_manifest_sha: raise ValueError("original manifest changed")
    return dict(status=status,actual_model=True,completed_updates=updates,dev_accuracy_delta=delta,
                dev_ce_before=old_dev,dev_ce_after=new_dev,retention_ce_before=old_ret,retention_ce_after=new_ret,
                forgetting_count=forgetting,elapsed_seconds=time.perf_counter()-t0,
                independent_validation="NOT_OPENED",promotion_allowed=False)

def cycle(queue, checkpoint, manifest_sha, panels, *, seconds, cpu_threads=1):
    """Bound admission by measured wall clock; a started trial may finish later.
    No paid service or network calls. Missing prerequisites fail closed.
    """
    if seconds<=0: raise ValueError("positive authorized wall-clock window required")
    start=time.monotonic()
    done=0
    while time.monotonic()-start<seconds:
        item=queue.claim()
        if item is None: break
        key,config=item
        try:
            receipt=native_trial(checkpoint,manifest_sha,panels,config,cpu_threads)
        except Exception as exc:
            queue.finish(key,dict(status="HOLD",error=type(exc).__name__,actual_model=False,promotion_allowed=False))
            break
        queue.finish(key,receipt)
        done+=1
    return dict(completed=done,summary=queue.summary(),promotion_allowed=False)

"""Managed Unity Catalog checkpoint storage, independent of POSIX mode/rename/flock.

Requires an externally admitted private volume and pre-created Serializable
Delta registry. Never creates grants, registry rows, leases or compute itself.
Only committed roots are recoverable. Uncommitted objects remain for audit.
"""
import hashlib
import json
import re
import uuid
from pathlib import Path

from .remote_candidate_journal import canonical, require, sha

HEX = re.compile(r"[0-9a-f]{64}\Z")
NAME = re.compile(r"[a-zA-Z0-9_-]{1,128}\Z")
FILE = re.compile(r"[0-9a-f]{32}\.snapshot\Z")
VOLUME = Path("/Volumes/workspace/default/vincent_research_state")
TABLE = "workspace.default.vincent_candidate_root_registry"


def digest(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None


class DeltaRootRegistry:
    """A single administrator-seeded row; all updates conditional on provider fence.

    The provider/administrator, not this worker, must admit the campaign, seed
    verified free capacity and install the active run/fence/expiry. Never retry
    uncertain mutations: reconcile the row and provider execution first.
    """
    def __init__(self, spark, *, campaign, run_id, fence, verify_admission):
        require(digest(campaign) and isinstance(run_id, str) and NAME.fullmatch(run_id)
                and type(fence) is int and fence > 0 and callable(verify_admission),
                "INVALID_REGISTRY_CONFIGURATION")
        self.spark, self.campaign, self.run_id, self.fence = spark, campaign, run_id, fence
        self.verify_admission = verify_admission
        self.ticket = None

    def _query(self, sql, args=None):
        return [r.asDict() for r in self.spark.sql(sql, args=args or {}).collect()]

    def _guard(self):
        require(self.verify_admission() is True, "EXTERNAL_PRIVATE_FREE_CUSTODY_REQUIRED")

    def _row(self):
        self._guard()
        # The scoped live CPU readback verified DESCRIBE DETAIL against this
        # registry. Require its authoritative format and isolation together.
        details = self._query(f"DESCRIBE DETAIL {TABLE}")
        require(len(details) == 1 and str(details[0].get("format", "")).lower() == "delta",
                "REGISTRY_REQUIRES_DELTA")
        props = details[0].get("properties")
        require(isinstance(props, dict) and props.get("delta.isolationLevel") == "Serializable",
                "REGISTRY_REQUIRES_SERIALIZABLE")
        rows = self._query(f"""SELECT campaign, root_sha, fence, owner_run, revision,
            remaining_bytes, pending_ticket, expires_at > current_timestamp() AS active
            FROM {TABLE} WHERE campaign = :campaign""", {"campaign": self.campaign})
        require(len(rows) == 1, "REGISTRY_ROW_NOT_UNIQUE")
        row = rows[0]
        require(row["owner_run"] == self.run_id and row["fence"] == self.fence
                and row["active"] is True and type(row["revision"]) is int
                and type(row["remaining_bytes"]) is int and row["remaining_bytes"] >= 0
                and (row["root_sha"] is None or digest(row["root_sha"])), "STALE_PROVIDER_FENCE")
        return row

    def assert_lease(self):
        self._row()
        return True

    def get_root(self):
        return self._row()["root_sha"]

    def _update(self, row, clause, extra):
        condition = """campaign = :campaign AND owner_run = :owner AND fence = :fence
            AND revision = :revision AND expires_at > current_timestamp()
            AND root_sha <=> CAST(:old AS STRING)
            AND pending_ticket <=> CAST(:pending AS STRING)"""
        args = {"campaign":self.campaign, "owner":self.run_id, "fence":self.fence,
                "revision":row["revision"], "old":row["root_sha"], "pending":row["pending_ticket"], **extra}
        result = self._query(f"UPDATE {TABLE} SET {clause}, revision = revision + 1 WHERE {condition}", args)
        # Refuse ambiguous DML responses even if an update might have committed.
        require(len(result) == 1 and type(result[0].get("num_affected_rows")) is int,
                "REGISTRY_DML_OUTCOME_UNKNOWN")
        return result[0]["num_affected_rows"] == 1

    def begin_ticket(self, expected_root):
        row = self._row()
        require(self.ticket is None and row["pending_ticket"] is None
                and row["root_sha"] == expected_root, "UNRESOLVED_TICKET_OR_ROOT")
        token = uuid.uuid4().hex
        require(self._update(row, "pending_ticket = :token", {"token":token}),
                "TICKET_RESERVATION_REJECTED")
        current = self._row()
        require(current["pending_ticket"] == token and current["revision"] == row["revision"] + 1,
                "TICKET_RESERVATION_UNKNOWN")
        self.ticket = token
        return token

    def _ticket_guard(self,row):
        require(self.ticket is not None and row["pending_ticket"] == self.ticket,
                "NO_ACTIVE_DURABLE_TICKET")

    def reserve(self, size):
        require(type(size) is int and size > 0, "INVALID_CAPACITY_CHARGE")
        row = self._row()
        self._ticket_guard(row)
        require(size <= row["remaining_bytes"], "VERIFIED_FREE_CAPACITY_EXHAUSTED")
        require(self._update(row, "remaining_bytes = remaining_bytes - :size", {"size":size}),
                "CAPACITY_CAS_REJECTED")
        current = self._row()
        require(current["revision"] == row["revision"] + 1
                and current["remaining_bytes"] == row["remaining_bytes"] - size,
                "CAPACITY_READBACK_MISMATCH")
        return True

    def compare_and_swap(self, expected, new):
        require((expected is None or digest(expected)) and digest(new) and expected != new,
                "INVALID_ROOT_CAS")
        row = self._row()
        self._ticket_guard(row)
        if row["root_sha"] != expected:
            return False
        if not self._update(row, "root_sha = :new, pending_ticket = NULL", {"new":new}):
            return False
        current = self._row()
        require(current["root_sha"] == new and current["pending_ticket"] is None and current["revision"] == row["revision"] + 1,
                "REGISTRY_ROOT_READBACK_MISMATCH")
        self.ticket = None
        return True


class ManagedVolumeCAS:
    """Content-addressed logical objects, unique physical files per attempted write.

    No shared mutable files or filesystem lock. A failed/partial write remains
    an unreferenced object. Only byte-verified objects become reachable through
    the fenced registry. Fresh unique directories prevent reused write paths.
    """
    def __init__(self, registry, campaign):
        require(digest(campaign) and registry.campaign == campaign, "CAMPAIGN_MISMATCH")
        self.registry = registry
        self.namespace = "vincent-candidates-v1/" + campaign
        self.base = VOLUME / self.namespace

    def _candidates(self, key):
        require(digest(key), "INVALID_DIGEST")
        folder = self.base / key
        if not folder.exists():
            return []
        require(folder.is_dir() and not folder.is_symlink(), "INVALID_OBJECT_DIRECTORY")
        return sorted(folder.glob("*/object.bin"))

    def _find(self, key):
        for path in self._candidates(key):
            require(re.fullmatch(r"[0-9a-f]{32}", path.parent.name) and not path.is_symlink()
                    and not path.parent.is_symlink() and path.is_file(), "INVALID_OBJECT_PATH")
            data = path.read_bytes()
            if sha(data) == key:
                return data
        return None

    def get(self, key):
        self.registry.assert_lease()
        data = self._find(key)
        require(data is not None, "REMOTE_OBJECT_MISSING_OR_CORRUPT")
        return data

    def put(self, data):
        self.registry.assert_lease()
        require(type(data) is bytes and data, "INVALID_CHECKPOINT_BYTES")
        key = sha(data)
        existing = self._find(key)
        if existing is not None:
            require(existing == data, "REMOTE_DIGEST_COLLISION")
            return key
        self.registry.reserve(len(data))
        self.registry.assert_lease()
        folder = self.base / key / uuid.uuid4().hex
        folder.mkdir(parents=True, exist_ok=False)
        target = folder / "object.bin"
        require(not target.exists(), "REMOTE_OBJECT_NAME_COLLISION")
        with target.open("wb") as handle:
            require(handle.write(data) == len(data), "REMOTE_SHORT_WRITE")
        self.registry.assert_lease()
        require(target.read_bytes() == data, "REMOTE_OBJECT_READBACK_MISMATCH")
        return key


class CampaignBundle:
    """Preserve journal, config, research memory and all scoped snapshots.

    Restores verified bytes into caller-owned, empty job-private scratch only.
    Final checkpoint promotion is not supported.
    """
    def __init__(self, cas, registry, *, parent, plan):
        require(digest(parent) and digest(plan) and registry.campaign == plan,
                "INVALID_CAMPAIGN_IDENTITY")
        self.cas, self.registry, self.parent, self.plan = cas, registry, parent, plan

    def _validate(self, files):
        required = {"config.json", "journal.json", "research-memory.json"}
        require(required <= set(files) and all(
            n in required or n == "worker-latest.json" or FILE.fullmatch(n)
            for n in files), "INVALID_CAMPAIGN_FILE_SET")
        require(all(type(v) is bytes and v for v in files.values()), "INVALID_CAMPAIGN_BYTES")
        config = json.loads(files["config.json"])
        journal = json.loads(files["journal.json"])
        memory = json.loads(files["research-memory.json"])
        require(isinstance(memory,dict) and memory.get("schema") == "native-research-memory-v1"
                and isinstance(memory.get("records"),dict), "RESEARCH_MEMORY_INVALID")
        require(sha(canonical(config["plan"])) == self.plan
                and config["plan"]["parent"] == self.parent
                and journal["plan"] == self.plan
                and type(journal["ticks"]) is int and journal["ticks"] > 0, "PLAN_OR_CURSOR_MISMATCH")
        candidates = journal.get("completed", []) + ([journal["current"]] if journal.get("current") else [])
        for item in candidates:
            z = item.get("checkpoint")
            if z is None:
                require(item.get("step") == 0, "MISSING_SCOPED_SNAPSHOT")
                continue
            n = z["file"]
            require(FILE.fullmatch(n) and n in files and sha(files[n]) == z["sha256"]
                    and len(files[n]) == z["bytes"]
                    and z["cursor"] == z["steps"] == item["step"], "SCOPED_SNAPSHOT_MISMATCH")
        return journal["ticks"]

    def restore(self, root):
        self.registry.assert_lease()
        require(digest(root), "INVALID_BUNDLE_ROOT")
        raw = self.cas.get(root)
        doc = json.loads(raw)
        require(canonical(doc) == raw and sha(raw) == root and set(doc) ==
                {"schema","parent","plan","previous","ticks","files"}
                and doc["schema"] == "vincent-uc-campaign-bundle-v1"
                and doc["parent"] == self.parent and doc["plan"] == self.plan
                and (doc["previous"] is None or digest(doc["previous"])), "BUNDLE_MANIFEST_MISMATCH")
        files = {n:self.cas.get(key) for n,key in doc["files"].items()}
        require(self._validate(files) == doc["ticks"], "BUNDLE_CURSOR_MISMATCH")
        return doc, files

    def publish(self, files, expected_root):
        self.registry.assert_lease()
        require(self.registry.get_root() == expected_root, "STALE_ROOT")
        ticks = self._validate(files)
        if expected_root is not None:
            old, old_files = self.restore(expected_root)
            old_j = json.loads(old_files["journal.json"])
            new_j = json.loads(files["journal.json"])
            terminal_only = (ticks == old["ticks"] and old_j["status"] == "RUNNING"
                and new_j["status"] in ("COMPLETE","BUDGET_STOP","INTEGRITY_STOP")
                and {k:v for k,v in old_j.items() if k != "status"} ==
                    {k:v for k,v in new_j.items() if k != "status"})
            require(ticks > old["ticks"] or terminal_only, "NON_ADVANCING_TICKET")
            require(all(files.get(n) == data for n,data in old_files.items() if FILE.fullmatch(n)),
                    "HISTORICAL_SNAPSHOT_NOT_PRESERVED")
        objects = {n:self.cas.put(data) for n,data in sorted(files.items())}
        root = self.cas.put(canonical({"schema":"vincent-uc-campaign-bundle-v1",
            "parent":self.parent,"plan":self.plan,"previous":expected_root,
            "ticks":ticks,"files":objects}))
        self.restore(root)
        require(self.registry.compare_and_swap(expected_root,root), "ROOT_CAS_REJECTED")
        return root

    def restore_scratch(self, root, campaign_dir, memory_dir):
        """Local POSIX checks remain intact; no restoration directly onto UC."""
        import os
        _, files = self.restore(root)
        for folder in (campaign_dir, memory_dir):
            folder = Path(folder)
            require(folder.is_dir() and not folder.is_symlink() and folder.resolve() == folder
                    and folder.stat().st_uid == os.geteuid()
                    and not folder.stat().st_mode & 0o077 and not list(folder.iterdir()),
                    "PRIVATE_EMPTY_SCRATCH_REQUIRED")
        for n,data in files.items():
            target = Path(memory_dir if n == "research-memory.json" else campaign_dir) / n
            fd = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd,"wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            require(target.read_bytes() == data, "SCRATCH_RESTORE_MISMATCH")
        return True

def run_durable_ticket(bundle, campaign_dir, memory_dir, worker):
    """Bridge one existing native worker ticket. No automatic unresolved retry."""
    import os
    c,m=Path(campaign_dir),Path(memory_dir)
    for folder in (c,m):
        require(folder.is_dir() and not folder.is_symlink() and folder.resolve()==folder
                and folder.stat().st_uid==os.geteuid() and not folder.stat().st_mode&0o077,
                "PRIVATE_SCRATCH_REQUIRED")
    def read_file(path):
        require(path.is_file() and not path.is_symlink() and path.stat().st_uid==os.geteuid()
                and not path.stat().st_mode&0o077, "PRIVATE_CAMPAIGN_FILE_REQUIRED")
        return path.read_bytes()
    def capture():
        data={n:read_file(c/n) for n in ("config.json","journal.json")}
        mem=m/"research-memory.json"
        data["research-memory.json"]=(read_file(mem) if mem.exists() else
                canonical({"schema":"native-research-memory-v1","records":{}}))
        for path in c.glob("*.snapshot"):
            data[path.name]=read_file(path)
        if (c/"worker-latest.json").exists():
            data["worker-latest.json"]=read_file(c/"worker-latest.json")
        return data
    root=bundle.registry.get_root()
    if root is not None:
        _, remote=bundle.restore(root)
        require(capture()==remote,"SCRATCH_NOT_RESTORED_FROM_CURRENT_ROOT")
        require(json.loads(remote["journal.json"])["status"]=="RUNNING",
                "CAMPAIGN_ALREADY_TERMINAL")
    else:
        require(not (c/"journal.json").exists() and not list(c.glob("*.snapshot"))
                and not (m/"research-memory.json").exists(), "NEW_CAMPAIGN_NOT_EMPTY")
        cfg=json.loads(read_file(c/"config.json"))
        require(sha(canonical(cfg["plan"]))==bundle.plan and cfg["plan"]["parent"]==bundle.parent,
                "INITIAL_PLAN_MISMATCH")
    bundle.registry.begin_ticket(root)
    result=worker(c,1)
    require(isinstance(result,dict) and result.get("actual_model") is True
            and result.get("parent_inventory_unchanged") is True
            and result.get("status") in ("RUNNING","COMPLETE","BUDGET_STOP","INTEGRITY_STOP"),
            "WORKER_OUTCOME_REQUIRES_RECONCILIATION")
    new_root=bundle.publish(capture(),root)
    return {"root":new_root,"status":result["status"],"promotion_allowed":False}

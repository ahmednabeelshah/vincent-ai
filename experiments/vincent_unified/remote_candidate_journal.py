"""Provider-neutral durable scoped candidate publication. No credentials or ACL bypass.

The caller must supply a protected RemoteCASAdapter, externally verified
private/free admission, a provider-fenced lease, and authoritative root CAS.
No Databricks permission-mode emulation and no production promotion.
"""
import hashlib
import json
import re

HEX = re.compile(r"[0-9a-f]{64}\Z")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(doc):
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


class RemoteCandidateJournal:
    def __init__(self, cas, admission, *, verify_admission, assert_lease, get_root, compare_and_swap):
        require(all(callable(f) for f in (verify_admission, assert_lease, get_root, compare_and_swap)),
                "EXTERNAL_CUSTODY_REQUIRED")
        self.cas = cas
        self.admission = dict(admission)
        self.verify_admission = verify_admission
        self.assert_lease = assert_lease
        self.get_root = get_root
        self.compare_and_swap = compare_and_swap
        require(set(admission) == {"namespace","parent","plan","remaining_bytes"},
                "CUSTODY_ADMISSION_SCHEMA")
        require(isinstance(admission["namespace"],str) and admission["namespace"] == cas.namespace
                and HEX.fullmatch(admission["parent"]) and HEX.fullmatch(admission["plan"])
                and type(admission["remaining_bytes"]) is int and admission["remaining_bytes"] > 0,
                "INVALID_CUSTODY_ADMISSION")
        self.remaining = admission["remaining_bytes"]
        self._guard()

    def _guard(self):
        require(self.verify_admission(self.admission) is True, "PRIVATE_FREE_ACL_ADMISSION_REQUIRED")
        require(self.assert_lease() is True, "PROVIDER_FENCE_REQUIRED")

    def _validate(self, snapshot, journal, *, arm):
        require(type(snapshot) is bytes and snapshot, "INVALID_SNAPSHOT")
        require(journal.get("plan") == self.admission["plan"]
                and type(journal.get("ticks")) is int and journal["ticks"] > 0, "PLAN_OR_CURSOR_MISMATCH")
        candidates = journal.get("completed", []) + ([journal["current"]] if journal.get("current") else [])
        items = [c for c in candidates if c.get("arm") == arm]
        require(len(items) == 1, "ARM_NOT_UNIQUE")
        item = items[0]
        z = item.get("checkpoint")
        require(isinstance(z,dict) and z.get("sha256") == sha(snapshot) and z.get("bytes") == len(snapshot)
                and type(item.get("step")) is int and item["step"] > 0
                and z.get("cursor") == z.get("steps") == item["step"], "CHECKPOINT_BINDING")
        return item["step"]

    def restore(self, root):
        self._guard()
        require(isinstance(root,str) and HEX.fullmatch(root), "INVALID_ROOT")
        raw = self.cas.get(root)
        doc = json.loads(raw)
        require(sha(raw) == root and canonical(doc) == raw and set(doc) == {
            "schema","parent_checkpoint","plan","previous_root","snapshot","journal","arm","step","ticks"},
            "INVALID_REMOTE_MANIFEST")
        require(doc["schema"] == "vincent-remote-scoped-candidate-v1"
                and doc["parent_checkpoint"] == self.admission["parent"]
                and doc["plan"] == self.admission["plan"]
                and (doc["previous_root"] is None or HEX.fullmatch(doc["previous_root"])), "REMOTE_LINEAGE")
        snap = self.cas.get(doc["snapshot"])
        journal_raw = self.cas.get(doc["journal"])
        journal = json.loads(journal_raw)
        require(sha(snap) == doc["snapshot"] and sha(journal_raw) == doc["journal"]
                and canonical(journal) == journal_raw, "REMOTE_OBJECT_DIGEST")
        require(self._validate(snap,journal,arm=doc["arm"]) == doc["step"]
                and journal["ticks"] == doc["ticks"], "REMOTE_CURSOR")
        return doc, snap, journal

    def publish(self, snapshot, journal, *, arm, expected_root):
        self._guard()
        require(self.get_root() == expected_root, "STALE_ROOT")
        step = self._validate(snapshot,journal,arm=arm)
        if expected_root is not None:
            previous, _, _ = self.restore(expected_root)
            require(journal["ticks"] > previous["ticks"], "NON_ADVANCING_JOURNAL")
            if arm == previous["arm"]:
                require(step > previous["step"], "NON_ADVANCING_CURSOR")
        journal_raw = canonical(journal)
        doc = {"schema":"vincent-remote-scoped-candidate-v1",
               "parent_checkpoint":self.admission["parent"],"plan":self.admission["plan"],
               "previous_root":expected_root,"snapshot":sha(snapshot),"journal":sha(journal_raw),
               "arm":arm,"step":step,"ticks":journal["ticks"]}
        raw = canonical(doc)
        charge = len(snapshot)+len(journal_raw)+len(raw)
        require(charge <= self.remaining, "CUSTODY_CAPACITY")
        # Charge before first write; partial immutable objects still occupy space.
        self.remaining -= charge
        for data in (snapshot,journal_raw,raw):
            self._guard()
            require(self.cas.put(data) == sha(data), "REMOTE_PUT_READBACK")
        root = sha(raw)
        self.restore(root)
        self._guard()
        require(self.compare_and_swap(expected_root,root) is True, "ROOT_CAS_REJECTED")
        require(self.get_root() == root, "ROOT_READBACK_MISMATCH")
        return {"root":root,"snapshot_bytes":len(snapshot),"committed_step":step,
                "journal_ticks":journal["ticks"],"promotion_allowed":False}

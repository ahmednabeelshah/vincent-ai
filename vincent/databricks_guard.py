"""Databricks principal guard + configurable volume paths (fail-safe).

Authorizes both owner workspaces. Parent/checkpoint paths resolve in order:
1. explicit env/widget override, 2. shared volume, 3. legacy workspace volume.
Raises a clear error if none exists; never creates/writes parent data.
"""
import os

AUTHORIZED_PRINCIPALS = frozenset({
    "dipsarlife@gmail.com",
    "shahnabeel9210@gmail.com",
    "Vincent-GPU-Runner",
})

SHARED_PARENT = "/Volumes/vincent_shared/default/vincent_checkpoints/parent_readonly/native_sampled_recovery_v9b"
SHARED_CANDIDATE = "/Volumes/vincent_shared/default/vincent_checkpoints/candidate-four-source-pr146-cbecca1"
LEGACY_PARENT = "/Volumes/workspace/default/vincent_parent_readonly/native_sampled_recovery_v9b"
LEGACY_CANDIDATE = "/Volumes/workspace/default/vincent_checkpoint_sync/candidate-four-source-pr146-cbecca1"


def authorize(principal):
    p = (principal or "").strip()
    if p not in AUTHORIZED_PRINCIPALS:
        raise PermissionError(f"unauthorized principal: {p!r}")
    return p


def _resolve(override, shared, legacy, label, exists=os.path.exists):
    for path in (override, shared, legacy):
        if path and exists(path):
            return path
    raise FileNotFoundError(
        f"{label} not found. Tried override={override!r}, shared={shared!r}, "
        f"legacy={legacy!r}. Copy/share the volume into this workspace or set "
        f"the VINCENT_{label.upper()}_PATH env/widget override. Refusing to "
        "start with missing parent data (fail-safe).")


def resolve_paths(parent_override=None, candidate_override=None, exists=os.path.exists):
    parent = _resolve(parent_override or os.environ.get("VINCENT_PARENT_PATH"),
                      SHARED_PARENT, LEGACY_PARENT, "parent", exists)
    candidate = _resolve(candidate_override or os.environ.get("VINCENT_CANDIDATE_PATH"),
                         SHARED_CANDIDATE, LEGACY_CANDIDATE, "candidate", exists)
    return {"parent": parent, "candidate": candidate,
            "shared": parent.startswith("/Volumes/vincent_shared/")}


def guard_and_resolve(principal, **kw):
    authorize(principal)
    return resolve_paths(**kw)

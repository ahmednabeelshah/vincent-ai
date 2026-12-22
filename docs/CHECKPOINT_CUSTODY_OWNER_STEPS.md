# Checkpoint custody: steps only the owner can do

Verified state on 2026-12-22 (free CPU probe, run 793543231804680):

| Item | State |
| --- | --- |
| Training identity (CPU research and A10G jobs) | service principal `25bdd244-46f5-4d44-a661-d040d7624235`, not a workspace admin |
| `workspace.default.vincent_checkpoints` (parent) | that identity holds `READ VOLUME` and `WRITE VOLUME`, granted on the volume; it does not own it |
| `workspace.default.vincent_candidates` | created by the probe, owned by the training identity, mounted |

**Step 1 is done and verified** (run 260360581324006): the training identity holds `READ VOLUME` only on `workspace.default.vincent_parent_readonly`, a test write was refused, and the 16 copied files match the originals. Steps 2 and 3 remain optional.

## 1. Done: create the read only parent copy

1. Sign in to the Databricks workspace as yourself.
2. Import `notebooks/owner/parent_vault_owner_setup.py` from branch `research/native-learning-control-20261221` (Workspace, Import, File).
3. Attach **Serverless** compute and choose **Run all**.

It creates `workspace.default.vincent_parent_readonly`, copies the 16 pinned parent files (about 0.84 GB), checks every SHA-256, and grants the training identity `READ VOLUME` only. The last line must read `OK: the training identity can read the parent copy and has no write grant on it`. Running it again is safe.

To check later, in the SQL editor:

```sql
SHOW GRANTS `25bdd244-46f5-4d44-a661-d040d7624235` ON VOLUME workspace.default.vincent_parent_readonly;
```

Expected: `READ VOLUME` and nothing else. The jobs also test this themselves: they try to create a new file in the copy and refuse to treat it as enforced if that succeeds.

What this does and does not do: training reads a parent that Unity Catalog will not let it change. The original files in `vincent_checkpoints` stay writable by the same identity, because other workloads write to that volume.

**Do not revoke `WRITE VOLUME` on `vincent_checkpoints` from that identity.** The coordinator's A10G outputs, checkpoint custody and checkpoint export write there and would fail.

## 2. Optional: take ownership of the candidate volume

The training identity owns it now, so it could delete or regrant it. Replace the email with your Databricks login:

```sql
ALTER VOLUME workspace.default.vincent_candidates OWNER TO `you@example.com`;
GRANT READ VOLUME, WRITE VOLUME ON VOLUME workspace.default.vincent_candidates TO `25bdd244-46f5-4d44-a661-d040d7624235`;
```

Run both. I have not verified that your account is allowed to transfer it; if Databricks refuses, leave it as it is.

## 3. Optional, needs the coordinator: protect the original files too

This needs a second service principal used only for training:

1. Settings, Identity and access, Service principals, Add: `vincent-trainer`.
2. Grant it `USE CATALOG` on `workspace`, `USE SCHEMA` on `workspace.default`, `READ VOLUME` on `vincent_checkpoints` and `vincent_parent_readonly`, and `READ VOLUME, WRITE VOLUME` on `vincent_candidates`.
3. The coordinator changes the `run_as` identity of training jobs in the live controller.

Step 3 changes live infrastructure, so I have not done it and will not.

## Probe data you may delete

Not needed for any result, never counted as trained models:

* `vincent_checkpoints/native_progressive_candidates_v1/custody_probe_v1` (about 294 MB)
* `vincent_candidates/native-progressive-a10g-v1/continuity_probe_v1` (two states, about 883 MB for the larger one; deleting it is required before the continuity jobs can be run again)

Keep `CUSTODY_AUTHORIZED.json`.

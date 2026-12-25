# Cloudflare checkpoint reader deployment preparation — 2026-12-25

Status: prepared and source-verified; NOT deployed.

## Current production baseline

- Worker: `vincent-general-mcp`
- Active deployment ID: `284ba279-afce-4649-a58c-5a80b51e4d3d`
- Main module: `general-worker.mjs`
- Main module size: 34,602 bytes
- Main module SHA-256: `5b11a62cbdad60cd5fb1deaa9afefc15e06c73df3bb94a9061cf75f034f80e27`
- Current module count: 41
- Current binding count: 57 (names/types inspected only; secret values were not read)
- Compatibility date: `2026-12-11`
- Usage model: `standard`

## Prepared patch

The byte-pinned patch helper is `cloudflare/worker-patches/prepare-general-worker.mjs`. It verifies the exact deployed main-module digest and requires three unique insertion anchors. It adds:
- import of `checkpoint-read-only.mjs`;
- `checkpointReadDefinition` to MCP tool discovery;
- `checkpointReadTool` dispatch through the existing signed-scope authenticator.

Live-source dry application verified all three anchors exactly once:
- Patched main-module SHA-256: `379395975bfd0657b92dee1c4056f865069f8b55bee416aef3ac022edcfb3253`
- Expected module count after packaging: 42
- Existing Worker settings and all 57 bindings must remain unchanged.

The read-only module is 9,841 bytes with SHA-256 `1068578c76a00a491b99ffe4adcc913341efb4fdd154bfd05880510872c33c5b`. It uses the existing dedicated export-client ID/secret bindings, requests Databricks `files:read`, and requires only the signed `vincent:checkpoint:read` scope. It does not require `vincent:execute`, does not request broad `all-apis`, and exposes only bounded directory/manifest metadata and digests. No secret values are embedded in this patch.

## Volume scope and custody limitation

The reader allows exactly three named roots:
- `checkpoint_sync`: `/Volumes/workspace/default/vincent_checkpoint_sync`
- `checkpoints`: `/Volumes/workspace/default/vincent_checkpoints`
- `parent_readonly`: `/Volumes/workspace/default/vincent_parent_readonly`

It does not allow `vincent_candidates` or arbitrary paths. The Databricks service principal's ACLs on the two Batch 3 roots are not verified; the tool only attempts GET/list/manifest reads and makes no ACL changes. A successful source review or CPU PREPARE is not proof that those volume reads will succeed.

## Deployment boundary

No Worker upload, version creation, deployment, route change, binding change or secret rotation was performed. Production deployment requires explicit owner approval. Before deployment, re-fetch the active source, re-check the pinned digest, package the existing modules plus `checkpoint-read-only.mjs`, preserve `main_module`, compatibility date and all bindings, then deploy as a new version and verify the deployed version and read-only tool discovery. Stop if the source digest or settings have drifted.

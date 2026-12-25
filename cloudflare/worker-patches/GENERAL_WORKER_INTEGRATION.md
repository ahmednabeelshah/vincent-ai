# General MCP Worker integration patch

Target: Cloudflare Worker `vincent-general-mcp`, current production version 138.

This recipe is isolated from the deployed Worker. It is not a production deployment. Do not deploy until the owner approves the production Worker change and the zero-cost boundary is confirmed.

## Add module import

Add to the imports in `general-worker.mjs`:

```js
import {
  CHECKPOINT_READ_TOOL,
  checkpointReadDefinition,
  checkpointReadTool
} from './checkpoint-read-only.mjs';
```

Bundle `checkpoint-read-only.mjs` as an additional module. Preserve all existing bindings, routes and Durable Object migrations.

## Advertise the read-only tool

In the `tools/list` response, add `checkpointReadDefinition` alongside `checkpointConsentDefinition`:

```js
tools: [...defs, checkpointConsentDefinition, checkpointReadDefinition, ...]
```

The tool declares only `vincent:checkpoint:read`; it does not require or imply `vincent:execute`.

## Dispatch the tool

Immediately after the existing `CHECKPOINT_CONSENT_TOOL` handler, add:

```js
if (n === CHECKPOINT_READ_TOOL) {
  return result(rid, await checkpointReadTool(
    req.headers.get('Authorization'), cfg, authenticate, env, a
  ));
}
```

The helper validates exact argument shapes and calls the existing Worker authenticator for the signed dedicated scope before creating the reader. The adapter uses the existing `VINCENT_CHECKPOINT_EXPORT_CLIENT_ID` and secret bindings and requests Databricks `files:read`; it performs GET only. It allowlists only `checkpoint_sync` (`/Volumes/workspace/default/vincent_checkpoint_sync`), `checkpoints` (`/Volumes/workspace/default/vincent_checkpoints`) and `parent_readonly` (`/Volumes/workspace/default/vincent_parent_readonly`); `vincent_candidates` and arbitrary paths are excluded. ACL access to the two Batch 3 roots remains unverified until a separately approved deployed metadata probe.

## Pre-deployment gates

- Verify the export OAuth secret is permitted to mint `files:read`. Do not broaden it to `all-apis`. If unavailable, stop and use a separately approved least-privilege secret rotation.
- Confirm Files API metadata transfer costs INR 0 for this Databricks edition/account. Databricks documentation warns that Files API data transfer charges may apply.
- Preserve the current Worker secrets, all bindings, routes, Durable Objects, OAuth allowlists and execution checks.
- Run both Node test files and validate the Worker bundle.
- Production deployment requires explicit owner approval. Do not invoke the new tool before deployment and a fresh authorization check.
- First live operation: bounded directory listing, then one small JSON manifest read. No tensor shard download, writes, promotion or synchronization.
- Compare manifest digests and parent hashes against immutable base/custody receipts. Unknown manifest format or parent identity fails closed.

## Not yet proven

Offline tests do not prove the deployed Worker route, live OAuth service-principal token issuance, effective Volume ACL, checkpoint presence, immutable parent custody, full payload integrity or restoration. Those require a separately approved live read and independent hash verification.

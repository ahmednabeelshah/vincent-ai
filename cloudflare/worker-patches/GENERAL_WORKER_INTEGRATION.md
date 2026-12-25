# General MCP Worker integration patch

Target: Cloudflare Worker `vincent-general-mcp`, current production version 138.

This patch is deliberately separate from the deployed Worker. It is a reviewed integration recipe for the new read-only adapter; it must not be deployed until the owner approves the production Worker change and the zero-cost boundary is confirmed.

## 1. Add module import

Add to the imports in `general-worker.mjs`:

```js
import {
  CHECKPOINT_READ_TOOL,
  checkpointReadDefinition,
  checkpointReadTool
} from './checkpoint-read-only.mjs';
```

Bundle `checkpoint-read-only.mjs` as an additional module. Do not alter existing bindings or Durable Object migrations.

## 2. Advertise the read-only tool

In the `tools/list` response, add `checkpointReadDefinition` alongside `checkpointConsentDefinition`:

```js
tools: [...defs, checkpointConsentDefinition, checkpointReadDefinition, ...]
```

Its declared OAuth scope is only `vincent:checkpoint:read`. It does not require or imply `vincent:execute`.

## 3. Dispatch the tool

Immediately after the existing `CHECKPOINT_CONSENT_TOOL` handler, add:

```js
if (n === CHECKPOINT_READ_TOOL) {
  return result(rid, await checkpointReadTool(
    req.headers.get('Authorization'), cfg, authenticate, env, a
  ));
}
```

The helper independently validates exact argument shapes and calls the existing Worker authenticator for the dedicated signed scope before constructing the reader. The adapter itself uses the separate `vincent-checkpoint-sync` service principal's existing export bindings and requests Databricks `files:read`; it performs GET only.

## 4. Required pre-deployment gates

- Verify the existing export OAuth secret is permitted to mint `files:read`. Do not broaden it to `all-apis`; if it lacks the scope, stop and use a separately approved least-privilege secret rotation.
- Confirm Files API metadata transfer is INR 0 in the actual Databricks edition/account. Databricks documentation warns Files API may incur data-transfer charges.
- Preserve all current Worker secrets, 52 bindings, routes, Durable Objects, OAuth allowlists and existing execution checks.
- Run the two Node test files and Worker bundle validation.
- Deploy only after explicit owner approval. Do not invoke the new MCP tool until deployment and a fresh OAuth authorization are verified.
- First live operation must be a bounded directory listing, followed by a small JSON manifest read. No tensor shard/payload download, writes, promotions or synchronization.
- Compare manifest digests and parent hashes against the immutable release/custody receipts. If the manifest format or parent identity does not match, fail closed.

## 5. What this patch does not claim

The isolated module tests do not prove the deployed Worker route, OAuth service-principal token issuance, Volume ACL, checkpoint presence, immutable parent custody, full payload integrity or restoration. Those require a separately approved live read and independent hash verification.

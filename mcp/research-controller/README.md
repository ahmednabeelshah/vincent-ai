# Vincent Research Controller

New endpoint: https://vincent-research-controller.shahnabeel9210.workers.dev/mcp

This Worker is a bounded façade over the existing Vincent General MCP, using a service binding to the original Worker. It does not copy Databricks secrets, create a separate run registry or authorize GPU/paid compute. The original service validates the bearer, owner, client, audience and execute scope. The façade exposes seven consolidated research tools and five read-only legacy tools. It never automatically promotes a model or publishes checkpoint bytes.

## Gemini setup

Add a **new** remote MCP configuration. Use the endpoint above; the OAuth provider and canonical token audience are the existing Vincent General MCP resource (https://vincent-general-mcp.shahnabeel9210.workers.dev/mcp). The gateway forwards the original protected-resource metadata so it can continue using the existing authority. Some clients insist the resource identifier exactly matches the new endpoint URL; if that occurs, a separately authorized new resource and upstream token delegation are required. Do not disable audience validation or substitute an arbitrary token.

Keep the existing GitHub MCP connected. For integrated atomic commits, configure a separate fine-grained GitHub PAT on the new Cloudflare Worker as encrypted secret RESEARCH_GITHUB_TOKEN (only vincent-ai; content read/write, Actions read; Workflows write only if needed; short expiry). Never put this token in a chat or repo. Until configured, all controller writes fail closed and Gemini should continue using its existing GitHub MCP for writes.

## Research flow

1. research_recover_project: current branch heads, pinned handoffs and AGENTS, CI and registered IDs.
2. research_read_files: retrieve immutable file contents by commit.
3. research_apply_package: atomic expected-head commit; use the reviewed source trailer for CPU notebook submissions. GitHub server-side CAS rejects stale heads.
4. research_validate_package: pinned push CI outcomes and selected job status.
5. research_execute_experiment: exact notebook review, prepare, optionally submit; only research-cpu-v1 and zero-timeout existing route. No retry or override of holds.
6. research_collect_results: registered runs only; no automatic publication.
7. research_save_handoff: expected-head atomic save. Record exact results and distinguish synthetic engineering from actual intelligence evidence.

Do not repeat completed run 468794554374217. The canonical branch, immutable 617,426,443-parameter parent, 27 banks and 56 blocks remain protected by the research process. The new controller does not establish scientific qualification.

Deployment: Cloudflare Worker vincent-research-controller, compatibility date 2026-12-11, service binding VINCENT -> vincent-general-mcp production. No new Durable Object, GPU or paid compute is provisioned. Cloudflare deployment ID 31a63b7085554394ae2655246be34411.
Local mock checks cover unauthenticated rejection, CPU-only discovery, hold prevention, prepare/submit sequence, missing write secret, GPU denial and health. They do not establish live Gemini OAuth or real execution qualification.

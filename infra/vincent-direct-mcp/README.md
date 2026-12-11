# Vincent direct connectivity probe

Source for the already-created secondary-workspace Databricks App `vincent-direct-mcp`.
No credentials, Databricks API client, job access, execution, cancellation, notebook writes, or access to previously denied runs.
The only MCP tool is `vincent_direct_health`. Native Databricks Apps ingress and ACLs enforce authentication; the forwarded identity check is supplementary. Do not expose this server through a separate unauthenticated listener.

## Deploy (owner only)
1. Verify the secondary workspace, Free Edition entitlement, and private app permissions. Keep all additional resources and user API scopes empty.
2. In Workspace, create a Git folder from the existing Vincent GitHub repository using the reviewed branch `dev/vincent-native-mcp-probe`. Pin the reviewed commit where supported. Do not modify an existing training checkout.
3. In Apps > vincent-direct-mcp > Deploy, select the Git folder's `infra/vincent-direct-mcp` subdirectory. The source root contains app.yaml and server.py.
4. Confirm the deployment is healthy; use the actual app URL followed by /mcp. Test the platform-authenticated tool list and health call. Verify that unauthenticated requests are rejected at the ingress. Do not enable public access.
5. Configure ChatGPT connection using supported Databricks OAuth, if compatible with the user's account and client. Native Databricks app service-principal credentials are internal to the app and are not external MCP client credentials. Do not paste secrets into chat. If client authentication is unsupported, stop and retain Cloudflare.
6. Do not add GPU management permissions until independently reviewed and authorized. The probe does not replace the existing MCP or alter any standing grant. Free Edition app uptime is limited; this is not an always-on service.

References: https://docs.databricks.com/aws/en/agents/mcp-tools/custom-mcp ; https://docs.databricks.com/aws/en/dev-tools/databricks-apps/auth ; https://docs.databricks.com/aws/en/generative-ai/mcp/connect-clients

## Offline tests
`python -m unittest discover -s infra/vincent-direct-mcp -p test_server.py -v`
Mocks simulate forwarded identity. These tests do not establish real OAuth compatibility or validate the Databricks ingress.

## OAuth transport diagnosis (0.1.1)
The observed app ingress logged POST /mcp -> 302 and protected-resource metadata GET -> 200. The signed-in browser received the root service response. These facts do not prove an OAuth token exchange succeeded. The previous deployment compared the entire root request target including query parameters, causing browser links with tracking parameters to return 404.

The probe now also exposes /api/mcp with exactly the same identity and origin checks and the same single health tool. Databricks documents /api/ routes for bearer-token API apps (https://docs.databricks.com/aws/en/dev-tools/databricks-apps/connect-local). This is an interoperability diagnostic, not a permission workaround, and the documented /mcp route remains available. Verify platform OAuth metadata and authenticated behavior for the exact endpoint before connecting. No ACL or user authorization scope changes are required. Never switch to unauthenticated access.

Application logs now report fixed method, route, status and identity-presence fields only. If the ingress reports 302 but no corresponding vincent_probe_http event appears, the request did not reach the app handler; investigate the provider OAuth handshake, not the application tool implementation. Do not log token values, OAuth codes, user identifiers, raw headers or query strings. No access to GPU or workspace APIs is exposed by either endpoint.

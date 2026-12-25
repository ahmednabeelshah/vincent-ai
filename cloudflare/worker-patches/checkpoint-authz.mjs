// Pure authorization-claim projection for the Vincent General MCP Worker patch.
// The JWT scope is authoritative only after makeAuthenticator verifies its signature,
// issuer, subject, audience, client, lifetime and requested scope. Never infer access
// from an unverified payload or from the optional Auth0 RBAC permissions array.
export const CHECKPOINT_SCOPE = 'vincent:checkpoint:read';

export function checkpointAuthorizationStatus(payload, verifiedCheckpointScope) {
  const scopeList = typeof payload?.scope === 'string'
    ? payload.scope.split(/\\s+/).filter(Boolean)
    : [];
  const scopeClaimPresent = scopeList.includes(CHECKPOINT_SCOPE);
  const permissionsClaimPresent = Array.isArray(payload?.permissions)
    && payload.permissions.includes(CHECKPOINT_SCOPE);

  return Object.freeze({
    checkpoint_scope_in_token: scopeClaimPresent,
    checkpoint_permission_in_token: permissionsClaimPresent,
    checkpoint_permission_authorized: scopeClaimPresent && verifiedCheckpointScope === true,
    checkpoint_permission_source: permissionsClaimPresent
      ? 'auth0_rbac_permissions'
      : scopeClaimPresent ? 'oauth_scope' : 'none'
  });
}

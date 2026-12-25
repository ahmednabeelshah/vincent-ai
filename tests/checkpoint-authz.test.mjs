import test from 'node:test';
import assert from 'node:assert/strict';
import { checkpointAuthorizationStatus, CHECKPOINT_SCOPE } from '../cloudflare/worker-patches/checkpoint-authz.mjs';

test('verified dedicated OAuth scope authorizes checkpoint permission without inventing a permissions claim', () => {
  const status = checkpointAuthorizationStatus({ scope: `vincent:read ${CHECKPOINT_SCOPE} vincent:execute` }, true);
  assert.equal(status.checkpoint_scope_in_token, true);
  assert.equal(status.checkpoint_permission_in_token, false);
  assert.equal(status.checkpoint_permission_authorized, true);
  assert.equal(status.checkpoint_permission_source, 'oauth_scope');
});

test('an unverified scope never authorizes checkpoint access', () => {
  const status = checkpointAuthorizationStatus({ scope: CHECKPOINT_SCOPE }, false);
  assert.equal(status.checkpoint_scope_in_token, true);
  assert.equal(status.checkpoint_permission_authorized, false);
});

test('a permissions array cannot bypass the dedicated signed scope check', () => {
  const status = checkpointAuthorizationStatus({ permissions: [CHECKPOINT_SCOPE] }, true);
  assert.equal(status.checkpoint_permission_in_token, true);
  assert.equal(status.checkpoint_scope_in_token, false);
  assert.equal(status.checkpoint_permission_authorized, false);
});

test('Auth0 RBAC permission and signed scope are both reported when present', () => {
  const status = checkpointAuthorizationStatus({ scope: CHECKPOINT_SCOPE, permissions: [CHECKPOINT_SCOPE] }, true);
  assert.equal(status.checkpoint_permission_in_token, true);
  assert.equal(status.checkpoint_permission_authorized, true);
  assert.equal(status.checkpoint_permission_source, 'auth0_rbac_permissions');
});

test('malformed claim types fail closed', () => {
  const status = checkpointAuthorizationStatus({ scope: [CHECKPOINT_SCOPE], permissions: CHECKPOINT_SCOPE }, true);
  assert.deepEqual(status, {
    checkpoint_scope_in_token: false,
    checkpoint_permission_in_token: false,
    checkpoint_permission_authorized: false,
    checkpoint_permission_source: 'none'
  });
});

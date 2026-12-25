import test from 'node:test';
import assert from 'node:assert/strict';
import {createCheckpointReadOnly} from './checkpoint-read-only.mjs';

test('rejects whitespace in checkpoint credentials before network access', async () => {
  for (const secret of ['secret with space', 'secret\twith-tab', 'secret\nwith-newline']) {
    let calls = 0;
    const reader = createCheckpointReadOnly({
      VINCENT_CHECKPOINT_EXPORT_CLIENT_ID: '25bdd244-46f5-4d44-a661-d040d7624235',
      VINCENT_CHECKPOINT_EXPORT_CLIENT_SECRET: secret,
    }, {fetcher: async () => { calls++; throw new Error('network must not be called'); }});
    await assert.rejects(reader.listRoot(), /CHECKPOINT_EXPORT_CREDENTIALS_UNAVAILABLE/);
    assert.equal(calls, 0);
  }
});

test('accepts a valid opaque credential and rejects whitespace in a returned token', async () => {
  let calls = 0;
  const reader = createCheckpointReadOnly({
    VINCENT_CHECKPOINT_EXPORT_CLIENT_ID: '25bdd244-46f5-4d44-a661-d040d7624235',
    VINCENT_CHECKPOINT_EXPORT_CLIENT_SECRET: 'valid-secret-value',
  }, {fetcher: async () => {
    calls++;
    return new Response(JSON.stringify({
      access_token: 'token with whitespace',
      token_type: 'Bearer',
      expires_in: 3600,
      scope: 'files:read',
    }), {status: 200, headers: {'content-type': 'application/json'}});
  }});
  await assert.rejects(reader.listRoot(), /CHECKPOINT_EXPORT_AUTH_FAILED/);
  assert.equal(calls, 1);
});

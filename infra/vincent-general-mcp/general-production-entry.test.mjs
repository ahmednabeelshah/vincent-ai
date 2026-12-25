import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';

const source = await readFile(new URL('./general-production-entry.mjs', import.meta.url), 'utf8');

test('preserves the active autonomous scheduled tick', async () => {
  const match = source.match(/async scheduled\(_event,env,ctx\)\{[^}]+\}/);
  assert.ok(match, 'scheduled handler must remain in the production entry');
  const fnSource = match[0].replace('async scheduled', 'async function scheduled');
  const handler = new Function('sharedJournal', 'return (' + fnSource + ')')(env => env.VINCENT_GPU_JOURNAL.getByName('vincent-secondary-gpu'));

  let tickCount = 0;
  let waited = null;
  const env = {
    VINCENT_GPU_JOURNAL: {
      getByName(name) {
        assert.equal(name, 'vincent-secondary-gpu');
        return {tickAutonomous: async () => { tickCount++; return 'tick-ok'; }};
      },
    },
  };
  const ctx = {waitUntil(promise) { waited = promise; }};

  handler({}, env, ctx);
  assert.equal(tickCount, 1);
  assert.equal(await waited, 'tick-ok');
});

test('preserves the existing public autonomous feedback route', () => {
  assert.match(source, /\/v1\/autonomous-feedback/);
  assert.match(source, /nativeAutonomousPublicFeedback/);
});

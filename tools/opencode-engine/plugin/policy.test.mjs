import assert from 'node:assert/strict';
import { mock, test } from 'node:test';
import plugin from './policy.mjs';

test('interactive HTTP 429 waits, then resolves another free model; hard quota holds', async () => {
  const first = 'deepseek-v4.1-flash-free', second = 'mimo-v2.6-flash-free';
  const providerID = 'opencode';
  const hooks = {};
  let now = 1000;
  mock.method(Date, 'now', () => now);
  try {
    const cost = [{ input: 0, output: 0, cache: { read: 0, write: 0 } }];
    await plugin.setup({
      options: { models: [first, second].map(id => providerID + '/' + id) },
      model: { transform: fn => fn({
        list: () => [first, second].map(id => ({providerID, id, cost})),
        remove: () => assert.fail('free fixture unexpectedly removed'),
      }) },
      permission: { hook: async () => {} },
      tool: { hook: async () => {} },
      session: { hook: (name, fn) => { hooks[name] = fn; } },
    });
    const event = { model: { providerID, id: first }, attempt: 1,
      error: { status: 429, message: 'Limited', retryAfterMs: 180_000 } };
    hooks.retry(event);
    assert.deepEqual(event.decision, {retry: true, delay: 180_000});
    assert.throws(() => hooks['experimental.model.resolve'](event), /provider cooldown/);
    now += 180_000;
    hooks['experimental.model.resolve'](event);
    assert.equal(event.model.id, second);
    event.error.response = {body: '{"type":"FreeLimitGoActiveError"}'};
    hooks.retry(event);
    assert.deepEqual(event.decision, {retry: false});
    assert.throws(() => hooks['experimental.model.resolve'](event), /provider cooldown/);
  } finally {
    mock.restoreAll();
  }
});

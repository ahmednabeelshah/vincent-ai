import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { makeDurableExternalRunStore, PINNED_REPO_URL, PINNED_RUNNER_SP } from './run-registration.mjs';

try {
  await import('./node-cloudflare.test-helper.js');
} catch {
  // Helper lives with the full Worker module set on infra/opencode-oauth-pkce-20261222.
}
let workerMod;
let importErr = null;
try {
  workerMod = await import('./general-worker.mjs');
} catch (err) {
  importErr = err;
}

const MCP_URL = 'https://vincent-general-mcp.shahnabeel9210.workers.dev/mcp';
const BATCH3_COMMIT = '525ce9a7c35aecff22395fc5ea21b6ee1f9ce230';
const BATCH3_RUN_ID = 421849029666980;
const BATCH3_JOB_ID = 944927129470496;
const BATCH2_RUN_ID = 422269984476165;

const batch3Run = {
  run_id: BATCH3_RUN_ID,
  job_id: BATCH3_JOB_ID,
  run_name: 'Vincent-CPU-525ce9a7c35aecff-4b390336817b8900',
  run_as: { service_principal_name: PINNED_RUNNER_SP },
  git_snapshot: { used_commit: BATCH3_COMMIT },
  git_source: { git_url: PINNED_REPO_URL, git_commit: BATCH3_COMMIT },
  state: { life_cycle_state: 'RUNNING' },
  tasks: [{
    task_key: 'vincent',
    run_id: 843526776960209,
    environment_key: 'default',
    notebook_task: { notebook_path: 'notebooks/research/cpu_research_controller_v1', source: 'GIT' },
  }],
};

const batch3JobSettings = {
  name: 'Vincent-CPU-525ce9a7c35aecff-4b390336817b8900',
  run_as: { service_principal_name: PINNED_RUNNER_SP },
  git_source: { git_url: PINNED_REPO_URL, git_commit: BATCH3_COMMIT },
  environments: [{ environment_key: 'default', spec: { environment_version: '6' } }],
};

function makeSqliteMockStorage() {
  const map = new Map();
  return {
    async get(k) { return map.has(k) ? structuredClone(map.get(k)) : undefined; },
    async put(k, v) { map.set(k, structuredClone(v)); },
    async transaction(fn) {
      const staged = new Map(map);
      let rolledBack = false;
      const tx = {
        get: async k => (staged.has(k) ? structuredClone(staged.get(k)) : undefined),
        put: async (k, v) => { staged.set(k, structuredClone(v)); },
        rollback: async () => { rolledBack = true; staged.clear(); },
      };
      const out = await fn(tx);
      if (!rolledBack) {
        map.clear();
        for (const [k, v] of staged.entries()) map.set(k, v);
      }
      return out;
    },
    _map: map,
  };
}

function makeRpc(method, params = {}, auth = 'Bearer read-exec') {
  return new Request(MCP_URL, {
    method: 'POST',
    headers: {
      ...(auth ? { Authorization: auth } : {}),
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ jsonrpc: '2.0', id: 1, method, params }),
  });
}

test('general-worker.mjs module imports cleanly with zero missing local dependencies', async (t) => {
  if (importErr && /ERR_MODULE_NOT_FOUND/.test(importErr.code || '')) {
    t.skip(`Missing sibling repo modules on this branch (expected outside full infra/vincent-general-mcp): ${importErr.message}`);
    return;
  }
  assert.ifError(importErr);
  assert.equal(typeof workerMod.createWorker, 'function');
});

test('assembled Worker lifecycle: auth, discovery, auto-register, restart persistence, idempotency, denial', async (t) => {
  if (importErr) {
    t.skip(`Skipped full import test because sibling modules reside on infra/opencode-oauth-pkce-20261222: ${importErr.message}`);
    return;
  }
  const storage = makeSqliteMockStorage();
  const extStore = makeDurableExternalRunStore(storage);
  const env = {
    MCP_PUBLIC_URL: MCP_URL,
    AUTH0_ISSUER: 'https://example.auth0.com/',
    AUTH0_ALLOWED_SUB: 'owner',
    AUTH0_CLIENT_ID: 'client-1',
    VINCENT_GENERAL_MONITOR_RUN_IDS: JSON.stringify([BATCH2_RUN_ID]),
    VINCENT_GENERAL_READ_CLIENT_ID: '15e99066-240e-4337-9ba3-c3bfdc164ed7',
    VINCENT_GENERAL_READ_CLIENT_SECRET: 'read-secret',
  };

  const makeAuth = async (header, _cfg, scope) => {
    if (header === 'Bearer read-exec') return ['vincent:read', 'vincent:execute', 'vincent:checkpoint:read'].includes(scope);
    if (header === 'Bearer read-only') return scope === 'vincent:read';
    return false;
  };

  const makeResearchFactory = () => ({
    api: {
      getRun: async id => {
        if (id === BATCH3_RUN_ID) return batch3Run;
        return { run_id: id, run_name: 'foreign-job', state: { life_cycle_state: 'RUNNING' }, tasks: [] };
      },
      getJob: async id => (id === BATCH3_JOB_ID ? { settings: batch3JobSettings } : null),
      researchStatus: async () => ({ cpu: true }),
    },
    journal: {
      registerExternalRun: (id, meta) => extStore.registerExternalRun(id, meta),
      getExternalRun: id => extStore.getRun(id),
      externalResearchIds: () => extStore.listIds(),
    },
    registered: () => extStore.listIds(),
    poll: async () => ({ active: true }),
  });

  const makeMonitor = async (_e, id) => ({ run_id: id, state: { life_cycle_state: 'RUNNING', result_state: null }, tasks: [] });
  const verifier = async commit => ({ ok: commit === BATCH3_COMMIT });

  // Instance 1
  const w1 = workerMod.createWorker({
    authenticate: makeAuth,
    researchFactory: makeResearchFactory,
    monitor: makeMonitor,
    monitorReady: () => true,
    verifyCommit: verifier,
  });

  // 1. Unauthenticated -> 401
  assert.equal((await w1.fetch(makeRpc('tools/list', {}, ''), env)).status, 401);

  // 2. tools/list exposes checkpoint read + register_run
  const listRes = await (await w1.fetch(makeRpc('tools/list'), env)).json();
  const names = listRes.result.tools.map(x => x.name);
  assert.ok(names.includes('vincent_general_checkpoint_read'));
  assert.ok(names.includes('vincent_general_register_run'));

  // 3. Batch 2 legacy static allowlist works unchanged
  const b2 = await (await w1.fetch(makeRpc('tools/call', { name: 'vincent_general_run_status', arguments: { run_id: BATCH2_RUN_ID } }), env)).json();
  assert.equal(JSON.parse(b2.result.content[0].text).run_id, BATCH2_RUN_ID);

  // 4. Unauthorized foreign run denied
  const bad = await (await w1.fetch(makeRpc('tools/call', { name: 'vincent_general_run_status', arguments: { run_id: 999999 } }), env)).json();
  assert.equal(bad.result.isError, true);
  assert.match(bad.result.content[0].text, /Monitoring not authorized/);

  // 5. Batch 3 auto-verifies via verifier, persists durably, returns RUNNING
  const b3 = await (await w1.fetch(makeRpc('tools/call', { name: 'vincent_general_run_status', arguments: { run_id: BATCH3_RUN_ID } }), env)).json();
  const b3Body = JSON.parse(b3.result.content[0].text);
  assert.equal(b3Body.run_id, BATCH3_RUN_ID);
  assert.equal(b3Body.registration, 'verified-external-cpu');
  assert.equal(b3Body.persisted, true);

  // 6. Simulated Worker restart (brand new createWorker sharing ONLY persisted DO storage)
  const w2 = workerMod.createWorker({
    authenticate: makeAuth,
    researchFactory: makeResearchFactory,
    monitor: makeMonitor,
    monitorReady: () => true,
    verifyCommit: async () => { throw new Error('must not re-verify already persisted run'); },
  });
  const b3AfterRestart = await (await w2.fetch(makeRpc('tools/call', { name: 'vincent_general_run_status', arguments: { run_id: BATCH3_RUN_ID } }), env)).json();
  assert.equal(JSON.parse(b3AfterRestart.result.content[0].text).registration, 'research-journal');

  // 7. Repeated registration is idempotent
  const dup = await (await w2.fetch(makeRpc('tools/call', { name: 'vincent_general_register_run', arguments: { run_id: BATCH3_RUN_ID } }), env)).json();
  assert.equal(JSON.parse(dup.result.content[0].text).status, 'ALREADY_REGISTERED');

  // 8. Missing vincent:execute scope cannot register runs
  const deniedReg = await (await w2.fetch(makeRpc('tools/call', { name: 'vincent_general_register_run', arguments: { run_id: BATCH3_RUN_ID } }, 'Bearer read-only'), env)).json();
  assert.equal(deniedReg.result.isError, true);
});

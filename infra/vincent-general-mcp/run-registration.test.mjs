import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import {
  PINNED_REPO_URL,
  PINNED_REVIEW_OWNER,
  PINNED_RUNNER_SP,
  authorizeRunForMonitoring,
  isAuthorizedExternalCPURun,
  makeDurableExternalRunStore,
  makeGitHubReviewedCommitVerifier,
  registerAuthorizedRun,
} from './run-registration.mjs';

const BATCH3_COMMIT = '525ce9a7c35aecff22395fc5ea21b6ee1f9ce230';
const AUTH_COMMITS = new Set([BATCH3_COMMIT]);
const cpuEnv = [{ environment_key: 'default', spec: { environment_version: '6' } }];

const batch3Run = {
  run_id: 421849029666980,
  job_id: 944927129470496,
  run_name: 'Vincent-CPU-525ce9a7c35aecff-4b390336817b8900',
  run_as: { service_principal_name: PINNED_RUNNER_SP },
  creator_user_name: 'untrusted-creator@example.com',
  git_snapshot: { used_commit: BATCH3_COMMIT },
  git_source: { git_url: PINNED_REPO_URL, git_commit: BATCH3_COMMIT },
  state: { life_cycle_state: 'RUNNING' },
  tasks: [
    {
      task_key: 'vincent',
      run_id: 843526776960209,
      environment_key: 'default',
      notebook_task: { notebook_path: 'notebooks/research/cpu_research_controller_v1', source: 'GIT' },
    },
  ],
};

const batch3JobSettings = {
  name: 'Vincent-CPU-525ce9a7c35aecff-4b390336817b8900',
  run_as: { service_principal_name: PINNED_RUNNER_SP },
  git_source: { git_url: PINNED_REPO_URL, git_commit: BATCH3_COMMIT },
  environments: cpuEnv,
};

function makeMockStorage({ corruptReadback = false } = {}) {
  const map = new Map();
  let rolledBack = false;
  return {
    async get(k) { return map.has(k) ? structuredClone(map.get(k)) : undefined; },
    async put(k, v) { map.set(k, structuredClone(v)); },
    async transaction(fn) {
      const staged = new Map(map);
      const tx = {
        get: async k => (corruptReadback && k.startsWith('external-run-v1:') && staged.has(k)
          ? { ...staged.get(k), git_commit: 'deadbeef'.repeat(5) }
          : (staged.has(k) ? structuredClone(staged.get(k)) : undefined)),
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
    get rolledBack() { return rolledBack; },
    _map: map,
  };
}

test('execution identity never falls back to creator_user_name', () => {
  const creatorOnly = { ...batch3Run, run_as: undefined, creator_user_name: PINNED_RUNNER_SP };
  const jobNoRunAs = { ...batch3JobSettings, run_as: undefined };
  assert.equal(isAuthorizedExternalCPURun(creatorOnly, jobNoRunAs, { authorizedCommits: AUTH_COMMITS }).reason, 'UNTRUSTED_EXECUTION_IDENTITY');

  const ok = isAuthorizedExternalCPURun(batch3Run, batch3JobSettings, { authorizedCommits: AUTH_COMMITS });
  assert.equal(ok.ok, true);
  assert.equal(ok.metadata.runner_sp, PINNED_RUNNER_SP);
});

test('empty or ambiguous compute metadata fails closed', () => {
  const emptyCompute = { ...batch3Run, tasks: [{ ...batch3Run.tasks[0], environment_key: undefined, compute: {} }] };
  assert.equal(isAuthorizedExternalCPURun(emptyCompute, batch3JobSettings, { authorizedCommits: AUTH_COMMITS }).reason, 'AMBIGUOUS_COMPUTE_CONFIGURATION');

  const missingEnv = { ...batch3Run, tasks: [{ ...batch3Run.tasks[0], environment_key: 'nonexistent' }] };
  assert.equal(isAuthorizedExternalCPURun(missingEnv, batch3JobSettings, { authorizedCommits: AUTH_COMMITS }).reason, 'UNKNOWN_ENVIRONMENT_KEY');

  const gpuCluster = { ...batch3Run, tasks: [{ ...batch3Run.tasks[0], cluster_instance: { cluster_id: 'c1' } }] };
  assert.equal(isAuthorizedExternalCPURun(gpuCluster, batch3JobSettings, { authorizedCommits: AUTH_COMMITS }).reason, 'AMBIGUOUS_OR_GPU_CLUSTER_INSTANCE');
});

test('GitHub verifier binds exact owner, notebook path, SHA-256 digest, and pinned workflow name', async () => {
  const content = Buffer.from('# cpu notebook\nprint("ok")\n', 'utf8');
  const digest = createHash('sha256').update(content).digest('hex');

  const makeMock = ({ owner = PINNED_REVIEW_OWNER, checkName = 'Vincent reviewed research', trailerPath = 'notebooks/research/cpu_research_controller_v1.py', trailerDigest = digest } = {}) => async url => {
    if (url.includes('/contents/')) {
      return { ok: true, json: async () => ({ encoding: 'base64', content: content.toString('base64') }) };
    }
    if (url.endsWith('/check-runs')) {
      return { ok: true, json: async () => ({ check_runs: [{ name: checkName, conclusion: 'success' }] }) };
    }
    return {
      ok: true,
      json: async () => ({
        author: { login: owner },
        commit: { message: `batch 3\n\nVincent-Review: ${trailerPath} ${trailerDigest}` },
      }),
    };
  };

  const good = makeGitHubReviewedCommitVerifier({ fetcher: makeMock() });
  assert.equal((await good(BATCH3_COMMIT, ['notebooks/research/cpu_research_controller_v1'])).ok, true);

  assert.equal((await makeGitHubReviewedCommitVerifier({ fetcher: makeMock({ owner: 'attacker' }) })(BATCH3_COMMIT, ['notebooks/research/cpu_research_controller_v1'])).reason, 'UNAUTHORIZED_COMMIT_OWNER');
  assert.equal((await makeGitHubReviewedCommitVerifier({ fetcher: makeMock({ checkName: 'arbitrary review check' }) })(BATCH3_COMMIT, ['notebooks/research/cpu_research_controller_v1'])).reason, 'PINNED_REVIEW_CI_NOT_GREEN');
  assert.equal((await makeGitHubReviewedCommitVerifier({ fetcher: makeMock({ trailerDigest: '0'.repeat(64) }) })(BATCH3_COMMIT, ['notebooks/research/cpu_research_controller_v1'])).reason, 'NOTEBOOK_DIGEST_MISMATCH');
  assert.equal((await makeGitHubReviewedCommitVerifier({ fetcher: makeMock({ trailerPath: 'notebooks/research/cpu_other.py' }) })(BATCH3_COMMIT, ['notebooks/research/cpu_research_controller_v1'])).reason, 'NOTEBOOK_TRAILER_PATH_MISMATCH');
});

test('durable DO store rejects conflicting records and rolls back on readback failure', async () => {
  const storage = makeMockStorage();
  const store = makeDurableExternalRunStore(storage);
  const first = await store.registerExternalRun(421849029666980, {
    job_id: 944927129470496, git_commit: BATCH3_COMMIT, runner_sp: PINNED_RUNNER_SP, cpu_only_verified: true,
  });
  assert.equal(first.status, 'REGISTERED');

  // Exact duplicate is idempotent.
  const dup = await store.registerExternalRun(421849029666980, {
    job_id: 944927129470496, git_commit: BATCH3_COMMIT, runner_sp: PINNED_RUNNER_SP, cpu_only_verified: true,
  });
  assert.equal(dup.ok, true);
  assert.equal(dup.status, 'ALREADY_REGISTERED');

  // Conflicting existing record fails closed.
  const conflict = await store.registerExternalRun(421849029666980, {
    job_id: 944927129470496, git_commit: 'f'.repeat(40), runner_sp: PINNED_RUNNER_SP, cpu_only_verified: true,
  });
  assert.equal(conflict.ok, false);
  assert.equal(conflict.reason, 'CONFLICTING_EXISTING_RECORD');

  // Failed readback triggers rollback and commits zero data.
  const badStorage = makeMockStorage({ corruptReadback: true });
  const badStore = makeDurableExternalRunStore(badStorage);
  const failed = await badStore.registerExternalRun(421849029666980, {
    job_id: 944927129470496, git_commit: BATCH3_COMMIT, runner_sp: PINNED_RUNNER_SP, cpu_only_verified: true,
  });
  assert.equal(failed.ok, false);
  assert.equal(failed.reason, 'READBACK_VERIFICATION_FAILED');
  assert.equal(badStorage.rolledBack, true);
  assert.equal(badStorage._map.size, 0);
});

test('registerAuthorizedRun end-to-end with verified DO persistence', async () => {
  const storage = makeMockStorage();
  const store = makeDurableExternalRunStore(storage);
  const res = await registerAuthorizedRun({
    args: { run_id: 421849029666980 },
    authHeader: 'Bearer ok',
    authenticate: async () => true,
    cfg: {},
    getRun: async () => batch3Run,
    getJob: async () => ({ settings: batch3JobSettings }),
    authorizedCommits: AUTH_COMMITS,
    persist: (id, meta) => store.registerExternalRun(id, meta),
  });
  const body = JSON.parse(res.content[0].text);
  assert.equal(body.status, 'REGISTERED');
  assert.equal(body.persisted, true);
  assert.deepEqual(await store.listIds(), [421849029666980]);
  const authz = await authorizeRunForMonitoring(421849029666980, { journalIds: await store.listIds() });
  assert.equal(authz.source, 'research-journal');
});
